"""Task families. Each module has `generate(split, index)`, `prompt(spec)` and `gold(spec, world)`."""

from __future__ import annotations

from types import ModuleType

from infragym.sim.world import World
from infragym.tasks import (
    batch_job,
    finetune_job,
    fullstack,
    infeasible,
    remediate,
    sandbox_eval,
    serve_burst,
    serve_slo,
    smoke,
)
from infragym.tasks.schema import Family, InfraTaskSpec, Split

FAMILIES: dict[str, ModuleType] = {
    "smoke_deploy": smoke,
    "serve_slo": serve_slo,
    "serve_burst": serve_burst,
    "batch_job": batch_job,
    "finetune_job": finetune_job,
    "remediate": remediate,
    "fullstack": fullstack,
    "sandbox_eval": sandbox_eval,
    "infeasible": infeasible,
}


def generate(family: Family, split: Split, index: int) -> InfraTaskSpec:
    return FAMILIES[family].generate(split, index)


def prompt(spec: InfraTaskSpec) -> str:
    return FAMILIES[spec.family].prompt(spec)


def gold(spec: InfraTaskSpec, world: World) -> None:
    """Play the scripted reference solution on `world`."""
    FAMILIES[spec.family].gold(spec, world)
