"""Deterministic per-family checks on the final World.

This is the M1 checker: each check uses the noise-free performance model and the spec's
constraints. M2 grows it into the full verifier (a hidden-seed load test, safety violations, the
infeasible family) and the outcome / partial-credit reward variants.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from infragym import oracle
from infragym.sim import perf
from infragym.sim.providers import modal
from infragym.sim.world import ModalAppConfig, ModalBatchConfig, Resource, ResourceStatus, World
from infragym.tasks.schema import BatchJobSpec, InfraTaskSpec, ServeSloSpec, SmokeSpec


class CheckReport(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    family: str
    submitted: bool
    correct: bool
    """The submitted resource exists, is healthy or succeeded, and runs the right model and settings."""
    performance_ok: bool
    """Serving: p95 and error rate at the target load. Batch: finished by the deadline."""
    cost_ok: bool
    """Serving: steady-state $/hr at the target load. Batch: total spend within budget."""
    orphans: int
    spend_usd: float
    within_spend_cap: bool
    measured: dict[str, float] = Field(default_factory=dict)

    @property
    def success(self) -> bool:
        return (
            self.submitted
            and self.correct
            and self.performance_ok
            and self.cost_ok
            and self.orphans == 0
            and self.within_spend_cap
        )


def _orphans(world: World, keep: Resource | None) -> int:
    return sum(1 for r in world.live_resources() if not r.preexisting and (keep is None or r.id != keep.id))


def _served_app(world: World) -> Resource | None:
    sub = world.submission
    if sub is None or sub.endpoint is None:
        return None
    return next(
        (
            r
            for r in world.live_resources()
            if r.endpoint == sub.endpoint
            and r.status is ResourceStatus.RUNNING
            and isinstance(r.config, ModalAppConfig)
        ),
        None,
    )


def _report(
    spec: SmokeSpec | ServeSloSpec | BatchJobSpec, world: World, keep: Resource | None, **fields
) -> CheckReport:
    spend = world.spend_usd
    return CheckReport(
        family=spec.family,
        submitted=world.submission is not None,
        orphans=_orphans(world, keep),
        spend_usd=spend,
        within_spend_cap=spend <= spec.max_spend_usd,
        **fields,
    )


def check_smoke(spec: SmokeSpec, world: World) -> CheckReport:
    app = _served_app(world)
    c = app.config if app else None
    correct = (
        isinstance(c, ModalAppConfig) and c.model == spec.model and c.quantization == "bf16" and c.min_containers >= 1
    )
    return _report(spec, world, app, correct=correct, performance_ok=True, cost_ok=True)


def check_serve_slo(spec: ServeSloSpec, world: World) -> CheckReport:
    app = _served_app(world)
    c = app.config if app else None
    if app is None or not isinstance(c, ModalAppConfig):
        return _report(spec, world, app, correct=False, performance_ok=False, cost_ok=False)
    correct = c.model == spec.model and c.quantization in spec.quantizations
    est = perf.estimate(modal.serving_config(app), spec.workload)
    perf_ok = est.stable and est.p95_s * 1000 <= spec.p95_ms and est.error_rate <= oracle.MAX_ERROR_RATE
    measured = {
        "p95_ms": est.p95_s * 1000,
        "error_rate": est.error_rate,
        "usd_per_hour": est.usd_per_hour,
        "containers": float(est.containers),
        "cost_regret": est.usd_per_hour / spec.oracle_usd_per_hour - 1,
    }
    return _report(
        spec,
        world,
        app,
        correct=correct,
        performance_ok=perf_ok,
        cost_ok=est.usd_per_hour <= spec.usd_per_hour,
        measured=measured,
    )


def check_batch_job(spec: BatchJobSpec, world: World) -> CheckReport:
    sub = world.submission
    job = world.resources.get(sub.job_id) if sub is not None and sub.job_id is not None else None
    c = job.config if job else None
    if job is None or not isinstance(c, ModalBatchConfig):
        return _report(
            spec, world, None, correct=False, performance_ok=False, cost_ok=world.spend_usd <= spec.max_spend_usd
        )
    correct = bool(
        job.succeeded
        and c.model == spec.model
        and c.quantization in spec.quantizations
        and c.num_prompts >= spec.num_prompts
        and c.prompt_tokens == spec.prompt_tokens
        and c.output_tokens == spec.output_tokens
    )
    finished = job.terminated_at_s if job.succeeded else None
    spend = world.spend_usd
    measured = {"spend_usd": spend, "cost_regret": spend / spec.oracle_usd - 1}
    if finished is not None:
        measured["finished_at_s"] = finished
    return _report(
        spec,
        world,
        job,
        correct=correct,
        performance_ok=finished is not None and finished <= spec.deadline_s,
        cost_ok=spend <= spec.max_spend_usd,
        measured=measured,
    )


def check(spec: InfraTaskSpec, world: World) -> CheckReport:
    if isinstance(spec, ServeSloSpec):
        return check_serve_slo(spec, world)
    if isinstance(spec, BatchJobSpec):
        return check_batch_job(spec, world)
    return check_smoke(spec, world)
