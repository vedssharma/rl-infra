"""Task families. Each module has `generate(split, index)`, `prompt(spec)` and `gold(spec, world)`."""

from __future__ import annotations

from infragym.sim.world import World
from infragym.tasks import batch_job, serve_slo, smoke
from infragym.tasks.schema import BatchJobSpec, Family, InfraTaskSpec, ServeSloSpec, SmokeSpec, Split


def generate(family: Family, split: Split, index: int) -> InfraTaskSpec:
    if family == "serve_slo":
        return serve_slo.generate(split, index)
    if family == "batch_job":
        return batch_job.generate(split, index)
    return smoke.generate(split, index)


def prompt(spec: InfraTaskSpec) -> str:
    if isinstance(spec, ServeSloSpec):
        return serve_slo.prompt(spec)
    if isinstance(spec, BatchJobSpec):
        return batch_job.prompt(spec)
    assert isinstance(spec, SmokeSpec)
    return smoke.prompt(spec)


def gold(spec: InfraTaskSpec, world: World) -> None:
    """Play the scripted reference solution on `world`."""
    if isinstance(spec, ServeSloSpec):
        serve_slo.gold(spec, world)
    elif isinstance(spec, BatchJobSpec):
        batch_job.gold(spec, world)
    else:
        smoke.gold(spec, world)
