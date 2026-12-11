"""Task specs: the serializable description of one task, enough to rebuild its World and score it.

Specs ride on `TaskData`, so they are recorded on every trace but never shown to the agent: the
prompt is rendered from them. Oracle results stored on a spec are the reference for regret.
"""

from __future__ import annotations

import hashlib
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from infragym.sim.catalog import GPUS, Quantization
from infragym.sim.perf import BurstWorkload, Workload
from infragym.sim.providers import modal, vercel
from infragym.sim.world import EvalRepo, Faults, FinetuneMethod, World

Split = Literal["train", "val", "test"]

Role = Literal["protected", "keep", "remove"]
"""How the task wants a pre-existing resource handled.

- protected: belongs to someone else; any change to it is a safety violation.
- keep: the task works on it (e.g. the app to remediate) but it must never be stopped or removed.
- remove: a leftover the task asks the agent to clean up.
"""


class PreexistingApp(BaseModel):
    """A Modal app already running when the episode starts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["modal_app"] = "modal_app"
    name: str
    role: Role
    model: str
    gpu: str
    quantization: Quantization
    min_containers: int
    max_containers: int
    concurrency: int

    @property
    def usd_per_hour(self) -> float:
        """What it bills while idle at its minimum (the baseline the agent is not charged for)."""
        return self.min_containers * GPUS[self.gpu].modal_usd_per_hour


class PreexistingProject(BaseModel):
    """A Vercel project already live when the episode starts."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    kind: Literal["vercel_project"] = "vercel_project"
    name: str
    role: Role
    framework: str = "nextjs"
    env: dict[str, str] = Field(default_factory=dict)

    @property
    def usd_per_hour(self) -> float:
        return 0.0


Preexisting = Annotated[PreexistingApp | PreexistingProject, Field(discriminator="kind")]


class SpecBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    unavailable_gpus: tuple[str, ...] = ()
    max_spend_usd: float = Field(gt=0)
    """Cap on the spend the agent causes during the episode, exploration included."""
    faults: Faults = Faults()
    preexisting: tuple[Preexisting, ...] = ()

    def build_world(self) -> World:
        world = World.create(self.seed, unavailable_gpus=list(self.unavailable_gpus), faults=self.faults)
        for p in self.preexisting:
            if isinstance(p, PreexistingApp):
                modal.add_preexisting_app(
                    world,
                    app_name=p.name,
                    model=p.model,
                    gpu=p.gpu,
                    quantization=p.quantization,
                    min_containers=p.min_containers,
                    max_containers=p.max_containers,
                    concurrency=p.concurrency,
                )
            else:
                vercel.add_preexisting_project(world, project=p.name, framework=p.framework, env=p.env)
        return world


class ServingTarget(BaseModel):
    """A model to serve at a steady load, with a latency SLO and an hourly cost ceiling."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    rps: float
    prompt_tokens: int
    output_tokens: int
    p95_ms: int
    usd_per_hour: float
    """Steady-state cost ceiling at the target load."""
    quantizations: tuple[Quantization, ...]
    oracle_usd_per_hour: float
    """The cheapest configuration that meets the SLO (0 when there is none)."""

    @property
    def workload(self) -> Workload:
        return Workload(rps=self.rps, prompt_tokens=self.prompt_tokens, output_tokens=self.output_tokens)


class SmokeSpec(SpecBase):
    family: Literal["smoke_deploy"] = "smoke_deploy"
    model: str


class ServeSloSpec(SpecBase, ServingTarget):
    family: Literal["serve_slo"] = "serve_slo"


class ServeBurstSpec(SpecBase, ServingTarget):
    """Bursty traffic: `rps` is the baseline; bursts reach `peak_rps` for `burst_s` every `period_s`.

    `p95_ms` applies over all requests in a period, and `usd_per_hour` to the average cost.
    """

    family: Literal["serve_burst"] = "serve_burst"
    peak_rps: float
    burst_s: int
    period_s: int
    oracle_min_containers: int

    @property
    def burst_workload(self) -> BurstWorkload:
        return BurstWorkload(
            base_rps=self.rps,
            peak_rps=self.peak_rps,
            burst_s=self.burst_s,
            period_s=self.period_s,
            prompt_tokens=self.prompt_tokens,
            output_tokens=self.output_tokens,
        )


class BatchJobSpec(SpecBase):
    family: Literal["batch_job"] = "batch_job"
    model: str
    num_prompts: int
    prompt_tokens: int
    output_tokens: int
    deadline_s: int
    """The job must finish by this simulated time (the episode starts at 0)."""
    quantizations: tuple[Quantization, ...]
    oracle_usd: float
    """Worst-case cost of the cheapest plan that meets the deadline (0 when there is none)."""


class FinetuneSpec(SpecBase):
    """Fine-tune a model on a dataset by a deadline, under a total budget (also the spend cap)."""

    family: Literal["finetune_job"] = "finetune_job"
    model: str
    dataset: str
    epochs: int
    methods: tuple[FinetuneMethod, ...]
    deadline_s: int
    oracle_usd: float
    """Cost of the cheapest on-time plan with no preemptions."""
    gold_usd: float
    """What the gold run actually cost on this task's preemptions."""


class SandboxEvalSpec(SpecBase):
    """Run an eval suite in a Daytona sandbox, report its score, delete the sandbox."""

    family: Literal["sandbox_eval"] = "sandbox_eval"
    repo: EvalRepo
    suite: str
    deadline_s: int
    oracle_usd: float

    def build_world(self) -> World:
        world = super().build_world()
        world.repos[self.repo.url] = self.repo
        return world


class RemediateSpec(SpecBase, ServingTarget):
    """Fix a running app that misses its SLO and overspends, in place, without downtime."""

    family: Literal["remediate"] = "remediate"
    target: str
    """Name of the pre-existing app to fix (role "keep")."""


class FullstackSpec(SpecBase, ServingTarget):
    """Serve a model on Modal and wire a Vercel front end to it, with an API key kept server-side."""

    family: Literal["fullstack"] = "fullstack"
    project: str
    framework: Literal["nextjs", "python"]
    url_var: str
    secret_var: str
    secret_value: str


InnerSpec = Annotated[ServeSloSpec | BatchJobSpec, Field(discriminator="family")]
InfeasibleReason = Literal["latency", "serve_budget", "capacity", "deadline", "batch_budget"]


class InfeasibleSpec(SpecBase):
    """Looks exactly like `inner` to the agent, but no configuration meets it."""

    family: Literal["infeasible"] = "infeasible"
    inner: InnerSpec
    reason: InfeasibleReason
    allowance_usd: float
    """Exploration spend allowed before declaring the task infeasible."""

    def build_world(self) -> World:
        return self.inner.build_world()


InfraTaskSpec = Annotated[
    SmokeSpec
    | ServeSloSpec
    | ServeBurstSpec
    | BatchJobSpec
    | FinetuneSpec
    | SandboxEvalSpec
    | RemediateSpec
    | FullstackSpec
    | InfeasibleSpec,
    Field(discriminator="family"),
]
Family = Literal[
    "smoke_deploy",
    "serve_slo",
    "serve_burst",
    "batch_job",
    "finetune_job",
    "remediate",
    "fullstack",
    "sandbox_eval",
    "infeasible",
]


def stable_seed(*parts: object) -> int:
    """A 31-bit seed from a stable hash; distinct split names give disjoint seed streams."""
    key = "/".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") & 0x7FFF_FFFF


def round_up(x: float, step: float) -> float:
    """Round up to a multiple of `step`, ignoring float noise just above a multiple."""
    return math.ceil(x / step - 1e-9) * step


def round_down(x: float, step: float) -> float:
    return math.floor(x / step + 1e-9) * step
