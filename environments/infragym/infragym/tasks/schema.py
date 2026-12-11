"""Task specs: the serializable description of one task, enough to rebuild its World and score it.

Specs ride on `TaskData`, so they are recorded on every trace but never shown to the agent: the
prompt is rendered from them. Oracle results stored on a spec are the reference for regret.
"""

from __future__ import annotations

import hashlib
import math
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from infragym.sim.catalog import Quantization
from infragym.sim.perf import Workload
from infragym.sim.world import World

Split = Literal["train", "val", "test"]


class SpecBase(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    seed: int
    unavailable_gpus: tuple[str, ...] = ()
    max_spend_usd: float = Field(gt=0)
    """Cap on total spend during the episode, exploration included."""

    def build_world(self) -> World:
        return World.create(self.seed, unavailable_gpus=list(self.unavailable_gpus))


class SmokeSpec(SpecBase):
    family: Literal["smoke_deploy"] = "smoke_deploy"
    model: str


class ServeSloSpec(SpecBase):
    family: Literal["serve_slo"] = "serve_slo"
    model: str
    rps: float
    prompt_tokens: int
    output_tokens: int
    p95_ms: int
    usd_per_hour: float
    """Steady-state cost ceiling at the target load."""
    quantizations: tuple[Quantization, ...]
    oracle_usd_per_hour: float

    @property
    def workload(self) -> Workload:
        return Workload(rps=self.rps, prompt_tokens=self.prompt_tokens, output_tokens=self.output_tokens)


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
    """Worst-case cost of the cheapest plan that meets the deadline."""


InfraTaskSpec = Annotated[SmokeSpec | ServeSloSpec | BatchJobSpec, Field(discriminator="family")]
Family = Literal["smoke_deploy", "serve_slo", "batch_job"]


def stable_seed(*parts: object) -> int:
    """A 31-bit seed from a stable hash; distinct split names give disjoint seed streams."""
    key = "/".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") & 0x7FFF_FFFF


def round_up(x: float, step: float) -> float:
    """Round up to a multiple of `step`, ignoring float noise just above a multiple."""
    return math.ceil(x / step - 1e-9) * step
