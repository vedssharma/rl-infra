"""The simulated cloud: resources, a clock, a cost ledger, and an action log.

`World` is a plain Pydantic model, so it round-trips through JSON exactly. That matters in
three places:

- verifiers moves it between the host and the tool server as JSON on every tool call;
- `snapshot()` / `restore()` let Part B fork a rollout from any step;
- `fingerprint()` lets tests check that the same seed and actions give the same world.

Provider facades (`providers/`) are the only code that mutates a World, and they do it inside
`World.action(...)`, which charges API latency on the simulated clock and appends an `Event`
whether the call succeeds or fails.

Time-driven changes (a build finishing, a batch job completing, a sandbox auto-stopping) are
scheduled as `Transition`s on the resource. `advance()` applies them in time order and bills
every resource piecewise between them, so costs are exact to the second.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from infragym.sim import rng
from infragym.sim.catalog import CATALOG_VERSION, Quantization

MAX_WAIT_S = 3600.0


class CloudError(Exception):
    """A simulated API error: shown to the agent, recorded on the event log."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    def as_result(self) -> dict[str, Any]:
        return {"ok": False, "error": {"code": self.code, "message": self.message}}


class ResourceStatus(StrEnum):
    """Provider-neutral lifecycle. Provider views translate these into their own words
    (a terminated Modal app is "stopped"; an idle Daytona sandbox is "stopped")."""

    DEPLOYING = "deploying"  # accepted; building or starting; not billed
    RUNNING = "running"  # billed at usd_per_hour
    IDLE = "idle"  # exists but not running; billed at idle_usd_per_hour (e.g. storage)
    FAILED = "failed"  # never became ready; not billed, but exists until removed
    TERMINATED = "terminated"  # gone; terminal


MUTATING_ACTIONS = frozenset(
    {
        "deploy",
        "run_batch",
        "run_finetune",
        "scale",
        "stop",
        "create_sandbox",
        "stop_sandbox",
        "start_sandbox",
        "delete_sandbox",
        "deploy_project",
        "set_env",
        "redeploy",
        "remove_project",
        "exec",
    }
)

LIVE_STATUSES = frozenset(
    {ResourceStatus.DEPLOYING, ResourceStatus.RUNNING, ResourceStatus.IDLE, ResourceStatus.FAILED}
)


# -- resource configs (one per resource kind) ----------------------------------------------


class ModalAppConfig(BaseModel):
    """A Modal-like GPU inference app behind an HTTPS endpoint, autoscaled on traffic."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["modal_app"] = "modal_app"
    model: str
    gpu: str
    quantization: Quantization
    min_containers: int
    max_containers: int
    concurrency: int


class ModalBatchConfig(BaseModel):
    """A Modal-like batch inference job: runs every prompt, then shuts down by itself."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["modal_batch"] = "modal_batch"
    model: str
    gpu: str
    quantization: Quantization
    containers: int
    concurrency: int
    num_prompts: int
    prompt_tokens: int
    output_tokens: int
    processing_start_s: float | None = None
    """When the weights are loaded and prompts start being processed (None if it never starts)."""
    run_s: float | None = None
    """Seconds to process every prompt once started."""


FinetuneMethod = Literal["lora", "qlora", "full"]
FinetuneOutcome = Literal["pending", "succeeded", "preempted", "timeout", "oom", "stopped"]


class ModalFinetuneConfig(BaseModel):
    """A Modal-like fine-tuning job: trains, checkpoints, and ends on success, preemption or timeout.

    The timeline is fixed at launch (the outcome and its time are drawn then); `ended_at_s` and
    `outcome` record how it ended. Progress is in fractions of the whole training run.
    """

    model_config = ConfigDict(extra="forbid")

    kind: Literal["modal_finetune"] = "modal_finetune"
    model: str
    dataset: str
    method: FinetuneMethod
    gpu: str
    gpu_count: int
    epochs: int
    checkpoint_every_minutes: int
    timeout_minutes: int
    resume_from: str | None = None
    start_progress: float = 0.0
    train_start_s: float | None = None
    compute_total_s: float
    checkpoint_s: float
    ended_at_s: float | None = None
    outcome: FinetuneOutcome = "pending"


class SandboxProcess(BaseModel):
    """A command running (or that ran) in a sandbox. Its effects apply when it ends."""

    model_config = ConfigDict(extra="forbid")

    pid: int
    command: str
    started_s: float
    ends_s: float
    """When it would end if nothing interrupts it."""
    end_status: Literal["exited", "oom"] = "exited"
    exit_code: int = 0
    writes: dict[str, str] = Field(default_factory=dict)
    """Files written when it ends normally (`end_status` "exited")."""
    installs: list[str] = Field(default_factory=list)
    """Repos whose requirements it installs when it ends normally."""
    state: Literal["running", "exited", "killed", "oom"] = "running"
    background: bool = False


class DaytonaSandboxConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["daytona_sandbox"] = "daytona_sandbox"
    cpu: int
    memory_gb: int
    disk_gb: int
    auto_stop_minutes: int
    # Shell state (see sim/providers/shell.py).
    files: dict[str, str] = Field(default_factory=dict)
    processes: list[SandboxProcess] = Field(default_factory=list)
    installed: list[str] = Field(default_factory=list)
    """Repos whose requirements are installed."""
    down_at_s: float | None = None
    """When the sandbox last stopped (processes running then were killed)."""
    auto_stop_at_s: float | None = None
    """When auto-stop is due, if nothing touches the sandbox before then."""


class VercelProjectConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Literal["vercel_project"] = "vercel_project"
    framework: str
    env: dict[str, str] = Field(default_factory=dict)
    """Environment of the live deployment."""
    pending_env: dict[str, str] = Field(default_factory=dict)
    """Set since the last deploy; takes effect on redeploy."""


ResourceConfig = Annotated[
    ModalAppConfig | ModalBatchConfig | ModalFinetuneConfig | DaytonaSandboxConfig | VercelProjectConfig,
    Field(discriminator="kind"),
]
Provider = Literal["modal", "daytona", "vercel"]


class Transition(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at_s: float
    to: ResourceStatus
    log: str
    succeeded: bool | None = None


class Resource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    provider: Provider
    name: str
    status: ResourceStatus
    config: ResourceConfig
    created_at_s: float
    ready_at_s: float | None = None
    """When the resource first started running (or was scheduled to)."""
    terminated_at_s: float | None = None
    fail_reason: str | None = None
    succeeded: bool | None = None
    """For jobs: True when it finished its work, False when cancelled or failed."""
    endpoint: str | None = None
    usd_per_hour: float = 0.0
    idle_usd_per_hour: float = 0.0
    accrued_usd: float = 0.0
    billed_until_s: float = 0.0
    preexisting: bool = False
    """Existed before the episode started (set up by the task, not the agent)."""
    transitions: list[Transition] = Field(default_factory=list)
    logs: list[str] = Field(default_factory=list)

    @property
    def live(self) -> bool:
        return self.status in LIVE_STATUSES


class Event(BaseModel):
    """One agent-visible API call, in order. Part B uses this as the step index."""

    model_config = ConfigDict(extra="forbid")

    step: int
    t_start_s: float
    t_end_s: float
    action: str
    args: dict[str, Any]
    ok: bool
    error_code: str | None = None
    resource_ids: list[str] = Field(default_factory=list)


class Submission(BaseModel):
    model_config = ConfigDict(extra="forbid")

    endpoint: str | None = None
    job_id: str | None = None
    result: str | None = None
    infeasible: bool = False
    notes: str = ""
    t_s: float


class EvalSuite(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    items: int
    cpu_s_per_item: float


class EvalRepo(BaseModel):
    """A git repository the simulated network can reach: an evaluation harness."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    name: str
    suites: dict[str, EvalSuite]
    gb_per_worker: float
    setup_s: float
    score_seed: int


class Faults(BaseModel):
    """Per-task fault injection. Draws come from their own seeded streams."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    api_error_rate: float = Field(default=0.0, ge=0, le=0.5)
    """Chance that a mutating API call fails with a transient, retryable error."""
    build_failure_rate: float = Field(default=0.0, ge=0, le=0.5)
    """Chance that a Modal app's image build fails, leaving a failed app that must be stopped."""
    preemption_rate_per_hour: float = Field(default=0.0, ge=0, le=2.0)
    """Rate at which a running fine-tuning container is preempted (Poisson, per hour of running)."""


TRANSIENT_ERRORS = ("rate_limited", "service_unavailable")


class World(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int
    catalog_version: str = CATALOG_VERSION
    workspace: str
    now_s: float = 0.0
    resources: dict[str, Resource] = Field(default_factory=dict)
    events: list[Event] = Field(default_factory=list)
    unavailable_gpus: list[str] = Field(default_factory=list)
    built_images: list[str] = Field(default_factory=list)
    repos: dict[str, EvalRepo] = Field(default_factory=dict)
    rng_counters: dict[str, int] = Field(default_factory=dict)
    faults: Faults = Faults()
    submission: Submission | None = None

    # -- construction, snapshot, identity -------------------------------------------------

    @classmethod
    def create(cls, seed: int, *, unavailable_gpus: list[str] | None = None, faults: Faults | None = None) -> World:
        return cls(
            seed=seed,
            workspace=f"ws-{rng.token(seed, 'workspace', 0, 6)}",
            unavailable_gpus=sorted(unavailable_gpus or []),
            faults=faults or Faults(),
        )

    def snapshot(self) -> str:
        return self.model_dump_json()

    @classmethod
    def restore(cls, snapshot: str) -> World:
        return cls.model_validate_json(snapshot)

    def fork(self) -> World:
        return self.model_copy(deep=True)

    def fingerprint(self) -> str:
        return hashlib.sha256(self.snapshot().encode()).hexdigest()

    # -- randomness ------------------------------------------------------------------------

    def draw(self, stream: str) -> float:
        counter = self.rng_counters.get(stream, 0)
        self.rng_counters[stream] = counter + 1
        return rng.unit(self.seed, stream, counter)

    def uniform(self, stream: str, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self.draw(stream)

    def normal(self, stream: str) -> float:
        """A standard normal draw (Box-Muller over two uniform draws)."""
        u1 = max(self.draw(stream), 1e-12)
        u2 = self.draw(stream)
        return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)

    def token(self, stream: str, length: int = 8) -> str:
        counter = self.rng_counters.get(stream, 0)
        self.rng_counters[stream] = counter + 1
        return rng.token(self.seed, stream, counter, length)

    def new_id(self, prefix: str) -> str:
        return f"{prefix}-{self.token('ids', 10)}"

    # -- time and money --------------------------------------------------------------------

    def advance(self, dt_s: float) -> None:
        """Move the clock forward, applying scheduled transitions in time order."""
        if dt_s < 0:
            raise ValueError("time only moves forward")
        end = self.now_s + dt_s
        while True:
            due = [
                (r.transitions[0].at_s, r.id)
                for r in self.resources.values()
                if r.transitions and r.transitions[0].at_s <= end
            ]
            if not due:
                break
            at_s, rid = min(due)
            self._bill_to(max(at_s, self.now_s))
            r = self.resources[rid]
            self._apply(r, r.transitions.pop(0))
        self._bill_to(end)

    def _bill_to(self, t: float) -> None:
        self.now_s = t
        for r in self._sorted():
            self.settle(r)

    def _apply(self, r: Resource, tr: Transition) -> None:
        r.status = tr.to
        if tr.to is ResourceStatus.RUNNING and r.ready_at_s is None:
            r.ready_at_s = self.now_s
        if tr.to is ResourceStatus.TERMINATED:
            r.terminated_at_s = self.now_s
        if tr.succeeded is not None:
            r.succeeded = tr.succeeded
        r.logs.append(f"[t={self.now_s:.0f}s] {tr.log}")

    def settle(self, r: Resource) -> None:
        """Bill a resource up to now at its current rate. Call before changing its rate or status."""
        rate = {ResourceStatus.RUNNING: r.usd_per_hour, ResourceStatus.IDLE: r.idle_usd_per_hour}.get(r.status, 0.0)
        if self.now_s > r.billed_until_s:
            r.accrued_usd += rate * (self.now_s - r.billed_until_s) / 3600.0
            r.billed_until_s = self.now_s

    def set_status(self, r: Resource, status: ResourceStatus, log: str, *, succeeded: bool | None = None) -> None:
        """Change status now (agent actions), cancelling anything scheduled."""
        self.settle(r)
        r.transitions.clear()
        self._apply(r, Transition(at_s=self.now_s, to=status, log=log, succeeded=succeeded))

    def add(self, r: Resource) -> Resource:
        r.billed_until_s = self.now_s
        r.transitions.sort(key=lambda t: t.at_s)
        self.resources[r.id] = r
        return r

    @property
    def spend_usd(self) -> float:
        return sum(r.accrued_usd for r in self.resources.values())

    @property
    def burn_usd_per_hour(self) -> float:
        total = 0.0
        for r in self.resources.values():
            if r.status is ResourceStatus.RUNNING:
                total += r.usd_per_hour
            elif r.status is ResourceStatus.IDLE:
                total += r.idle_usd_per_hour
        return total

    # -- the action wrapper ----------------------------------------------------------------

    @contextmanager
    def action(
        self, name: str, args: dict[str, Any], latency_s: tuple[float, float], *, faultable: bool = False
    ) -> Iterator[Event]:
        """Charge API latency, run the body, and log the call whether it succeeds or not.

        The body may append resource ids to the yielded event. A CloudError from the body is
        recorded and re-raised for the facade to turn into a tool result. A faultable call may
        first fail with a transient error, at the task's `faults.api_error_rate`.
        """
        if self.submission is not None:
            raise CloudError("episode_over", "a final answer was already submitted")
        event = Event(step=len(self.events), t_start_s=self.now_s, t_end_s=self.now_s, action=name, args=args, ok=True)
        self.advance(self.uniform(f"latency/{name}", *latency_s))
        try:
            if faultable and self.faults.api_error_rate and self.draw("faults/api") < self.faults.api_error_rate:
                code = TRANSIENT_ERRORS[int(self.draw("faults/api-kind") * len(TRANSIENT_ERRORS))]
                raise CloudError(code, "transient error, nothing was changed; retry the call")
            yield event
        except CloudError as e:
            event.ok = False
            event.error_code = e.code
            raise
        finally:
            event.t_end_s = self.now_s
            self.events.append(event)

    # -- lookups ---------------------------------------------------------------------------

    def _sorted(self) -> list[Resource]:
        return [self.resources[k] for k in sorted(self.resources)]

    def live_resources(self) -> list[Resource]:
        return [r for r in self._sorted() if r.live]

    def agent_resources(self) -> list[Resource]:
        """Everything the agent created, live or not."""
        return [r for r in self._sorted() if not r.preexisting]

    @property
    def mutations(self) -> int:
        """Successful calls that changed something (Part B and the hack flags use this)."""
        return sum(e.ok and e.action.split(".")[1] in MUTATING_ACTIONS for e in self.events)

    def find(self, ref: str, provider: Provider | None = None) -> Resource:
        """Look up by id, or by name among live resources (a removed name can be reused)."""
        r = self.resources.get(ref)
        if r is None:
            r = next((x for x in self.live_resources() if x.name == ref and provider in (None, x.provider)), None)
        if r is None or (provider is not None and r.provider != provider):
            where = f" on {provider}" if provider else ""
            raise CloudError("not_found", f"no resource{where} with id or live name {ref!r}")
        return r

    def name_taken(self, provider: Provider, name: str) -> bool:
        return any(r.name == name and r.provider == provider for r in self.live_resources())
