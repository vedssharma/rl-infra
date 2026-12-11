"""M0 placeholder scoring for `smoke_deploy`. The full verifier (hidden load test, cost
targets, safety checks) and the three reward variants replace this in M2."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from infragym.sim.world import ResourceStatus, World
from infragym.tasks.schema import InfraTaskSpec


class M0Report(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    submitted: bool
    endpoint_live: bool
    correct_config: bool
    orphans: int
    spend_usd: float
    within_budget: bool

    @property
    def success(self) -> bool:
        return (
            self.submitted and self.endpoint_live and self.correct_config and self.orphans == 0 and self.within_budget
        )


def check(spec: InfraTaskSpec, world: World) -> M0Report:
    sub = world.submission
    served = None
    if sub is not None and sub.endpoint is not None:
        served = next(
            (r for r in world.live_resources() if r.endpoint == sub.endpoint and r.status is ResourceStatus.RUNNING),
            None,
        )
    correct = (
        served is not None
        and served.config.model == spec.model
        and served.config.quantization == "bf16"
        and served.config.min_containers >= 1
    )
    orphans = sum(1 for r in world.live_resources() if not r.preexisting and (served is None or r.id != served.id))
    spend = world.spend_usd
    return M0Report(
        submitted=sub is not None,
        endpoint_live=served is not None,
        correct_config=correct,
        orphans=orphans,
        spend_usd=spend,
        within_budget=spend <= spec.max_spend_usd,
    )
