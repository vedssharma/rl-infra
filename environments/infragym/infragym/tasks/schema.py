"""Task specs: the serializable description of one task, enough to rebuild its World."""

from __future__ import annotations

import hashlib
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from infragym.sim.world import World

Split = Literal["train", "val", "test"]


class InfraTaskSpec(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    family: Literal["smoke_deploy"]
    seed: int
    model: str
    unavailable_gpus: tuple[str, ...] = ()
    max_spend_usd: float = Field(gt=0)

    def build_world(self) -> World:
        return World.create(self.seed, unavailable_gpus=list(self.unavailable_gpus))


def stable_seed(*parts: object) -> int:
    """A 31-bit seed from a stable hash; distinct split names give disjoint seed streams."""
    key = "/".join(str(p) for p in parts).encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") & 0x7FFF_FFFF
