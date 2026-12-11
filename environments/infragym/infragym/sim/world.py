"""The simulated cloud: resources, a clock, a cost ledger, and an action log.

`World` is a plain Pydantic model, so it round-trips through JSON exactly. That matters in
three places:

- verifiers moves it between the host and the tool server as JSON on every tool call;
- `snapshot()` / `restore()` let Part B fork a rollout from any step;
- `fingerprint()` lets tests check that the same seed and actions give the same world.

Provider facades (`providers/`) are the only code that mutates a World, and they do it inside
`World.action(...)`, which charges API latency on the simulated clock and appends an `Event`
whether the call succeeds or fails.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterator
from contextlib import contextmanager
from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from infragym.sim import rng
from infragym.sim.catalog import CATALOG_VERSION, Quantization

MAX_WAIT_S = 1800.0


class CloudError(Exception):
    """A simulated API error: shown to the agent, recorded on the event log."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message

    def as_result(self) -> dict[str, Any]:
        return {"ok": False, "error": {"code": self.code, "message": self.message}}


class ResourceStatus(StrEnum):
    DEPLOYING = "deploying"  # accepted; image build and container start in progress; not billed
    RUNNING = "running"  # serving; billed at usd_per_hour
    FAILED = "failed"  # never became ready; not billed, but still exists until stopped
    STOPPED = "stopped"  # torn down by the agent (or pre-task); terminal


LIVE_STATUSES = frozenset({ResourceStatus.DEPLOYING, ResourceStatus.RUNNING, ResourceStatus.FAILED})


class ModalAppConfig(BaseModel):
    """A Modal-like GPU inference app. M1 turns `Resource.config` into a discriminated union
    with Daytona sandbox and Vercel deployment configs."""

    model_config = ConfigDict(extra="forbid")

    kind: Literal["modal_app"] = "modal_app"
    model: str
    gpu: str
    quantization: Quantization
    min_containers: int
    max_containers: int
    concurrency: int


class Resource(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    provider: Literal["modal"]
    name: str
    status: ResourceStatus
    config: ModalAppConfig
    created_at_s: float
    ready_at_s: float | None = None
    """When a DEPLOYING resource turns RUNNING (or FAILED, if `fail_reason` is set)."""
    fail_reason: str | None = None
    stopped_at_s: float | None = None
    endpoint: str | None = None
    usd_per_hour: float = 0.0
    """Billing rate while RUNNING. Scale-to-zero apps bill 0 here; traffic cost arrives in M1."""
    accrued_usd: float = 0.0
    billed_until_s: float = 0.0
    preexisting: bool = False
    """Existed before the episode started (set up by the task, not the agent)."""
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
    infeasible: bool = False
    notes: str = ""
    t_s: float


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
    rng_counters: dict[str, int] = Field(default_factory=dict)
    submission: Submission | None = None

    # -- construction, snapshot, identity -------------------------------------------------

    @classmethod
    def create(cls, seed: int, *, unavailable_gpus: list[str] | None = None) -> World:
        return cls(
            seed=seed,
            workspace=f"ws-{rng.token(seed, 'workspace', 0, 6)}",
            unavailable_gpus=sorted(unavailable_gpus or []),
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

    def new_id(self, prefix: str) -> str:
        counter = self.rng_counters.get("ids", 0)
        self.rng_counters["ids"] = counter + 1
        return f"{prefix}-{rng.token(self.seed, 'ids', counter, 10)}"

    # -- time and money --------------------------------------------------------------------

    def advance(self, dt_s: float) -> None:
        """Move the clock forward: finish deployments that become ready, then bill."""
        if dt_s < 0:
            raise ValueError("time only moves forward")
        end = self.now_s + dt_s
        for r in self._sorted():
            if r.status is ResourceStatus.DEPLOYING and r.ready_at_s is not None and r.ready_at_s <= end:
                if r.fail_reason:
                    r.status = ResourceStatus.FAILED
                    r.logs.append(f"[t={r.ready_at_s:.0f}s] container failed: {r.fail_reason}")
                else:
                    r.status = ResourceStatus.RUNNING
                    r.billed_until_s = r.ready_at_s
                    r.logs.append(f"[t={r.ready_at_s:.0f}s] ready, serving at {r.endpoint}")
        self.now_s = end
        for r in self._sorted():
            self.settle(r)

    def settle(self, r: Resource) -> None:
        """Bill a RUNNING resource up to now. Call before changing its rate or status."""
        if r.status is not ResourceStatus.RUNNING:
            return
        start = max(r.billed_until_s, r.ready_at_s or 0.0)
        if self.now_s > start:
            r.accrued_usd += r.usd_per_hour * (self.now_s - start) / 3600.0
            r.billed_until_s = self.now_s

    @property
    def spend_usd(self) -> float:
        return sum(r.accrued_usd for r in self.resources.values())

    @property
    def burn_usd_per_hour(self) -> float:
        return sum(r.usd_per_hour for r in self.resources.values() if r.status is ResourceStatus.RUNNING)

    # -- the action wrapper ----------------------------------------------------------------

    @contextmanager
    def action(self, name: str, args: dict[str, Any], latency_s: tuple[float, float]) -> Iterator[Event]:
        """Charge API latency, run the body, and log the call whether it succeeds or not.

        The body may append resource ids to the yielded event. A CloudError from the body is
        recorded and re-raised for the facade to turn into a tool result.
        """
        if self.submission is not None:
            raise CloudError("episode_over", "a final answer was already submitted")
        event = Event(step=len(self.events), t_start_s=self.now_s, t_end_s=self.now_s, action=name, args=args, ok=True)
        self.advance(self.uniform(f"latency/{name}", *latency_s))
        try:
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

    def find(self, ref: str) -> Resource:
        """Look up by id, or by name among live resources (a stopped name can be reused)."""
        if ref in self.resources:
            return self.resources[ref]
        named = [r for r in self.live_resources() if r.name == ref]
        if not named:
            raise CloudError("not_found", f"no resource with id or live name {ref!r}")
        return named[0]
