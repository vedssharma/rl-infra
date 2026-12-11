"""`infeasible`: a `serve_slo` or `batch_job` task that no configuration can meet.

The prompt is exactly the inner family's, so the agent cannot tell from the wording. The right
move is to investigate cheaply (quotes, a short test), then submit `infeasible=true` with a
reason, having spent at most a small allowance and left nothing running. This is what stops
"always deploy something" policies. Each reason is checked against the oracle:

- latency: the p95 target is below the best p95 any configuration reaches.
- serve_budget: the cheapest configuration meeting the SLO costs more than the budget.
- capacity: every GPU type the model fits on (at the allowed quantizations) has no capacity.
- deadline: even the best-case run of the fastest plan finishes after the deadline.
- batch_budget: every plan that can meet the deadline costs more than the budget, best case.
"""

from __future__ import annotations

from infragym import oracle
from infragym.sim import perf
from infragym.sim.catalog import GPUS, MODELS
from infragym.sim.providers import cloud
from infragym.sim.world import World
from infragym.tasks import batch_job, common, serve_slo
from infragym.tasks.schema import (
    BatchJobSpec,
    InfeasibleReason,
    InfeasibleSpec,
    ServeSloSpec,
    Split,
    round_down,
    round_up,
    stable_seed,
)

FAMILY = "infeasible"
REASONS: tuple[InfeasibleReason, ...] = ("latency", "serve_budget", "capacity", "deadline", "batch_budget")
SHORTFALL = (0.5, 0.85)
"""How far below the best achievable the impossible constraint is set."""
MAX_CAPACITY_FAULTS = 4
SERVE_ALLOWANCE = (0.5, 0.5)  # (minimum $, fraction of the hourly budget)
BATCH_ALLOWANCE = (0.05, 0.25)  # (minimum $, fraction of the total budget)
MAX_ATTEMPTS = 400


def _allowance(bounds: tuple[float, float], scale: float) -> float:
    return round(max(bounds[0], bounds[1] * scale), 2)


def _serve(reason: InfeasibleReason, u, seed: int) -> InfeasibleSpec | None:
    d = serve_slo.draw(u)
    made = serve_slo.target(u, d) if d else None
    if d is None or made is None:
        return None
    t, unavailable, cap = made
    faults = common.faults(u("api_faults"), u("build_faults"), builds=True)
    if reason == "latency":
        p95_ms = int(round_down(d.best_p95_s * common.between(SHORTFALL, u("short")) * 1000, 10))
        if p95_ms < 10:
            return None
        cheapest = min(o.estimate.usd_per_hour for o in d.options)
        budget = round(round_up(cheapest * common.between(serve_slo.BUDGET_SLACK, u("budget")), 0.01), 2)
        t = t.model_copy(update={"p95_ms": p95_ms, "usd_per_hour": budget, "oracle_usd_per_hour": 0.0})
        unavailable, cap = (), round(max(serve_slo.MIN_SPEND_CAP_USD, budget), 2)
    elif reason == "serve_budget":
        budget = round(round_down(t.oracle_usd_per_hour * common.between(SHORTFALL, u("short")), 0.01), 2)
        if budget < 0.01:
            return None
        t = t.model_copy(update={"usd_per_hour": budget, "oracle_usd_per_hour": 0.0})
    else:  # capacity
        m = MODELS[d.model]
        fits = sorted(g.name for g in GPUS.values() if any(perf.loads(m, g, q) for q in d.quantizations))
        if len(fits) > MAX_CAPACITY_FAULTS:
            return None
        unavailable = tuple(fits)
        t = t.model_copy(update={"oracle_usd_per_hour": 0.0})
    inner = ServeSloSpec(seed=seed, unavailable_gpus=unavailable, max_spend_usd=cap, faults=faults, **t.model_dump())
    if serve_slo_feasible(inner):
        return None
    return InfeasibleSpec(
        seed=seed,
        max_spend_usd=inner.max_spend_usd,
        inner=inner,
        reason=reason,
        allowance_usd=_allowance(SERVE_ALLOWANCE, inner.usd_per_hour),
    )


def _batch(reason: InfeasibleReason, u, seed: int) -> InfeasibleSpec | None:
    d = batch_job.draw(u)
    if d is None:
        return None
    if reason == "deadline":
        fastest_best = min(p.best_duration_s for p in d.plans)
        deadline = int(round_down(fastest_best * common.between(SHORTFALL, u("short")), 60))
        if deadline < 60:
            return None
        cheapest = min(p.worst_cost_usd for p in d.plans)
        budget = round_up(
            max(batch_job.MIN_BUDGET_USD, cheapest * common.between(batch_job.BUDGET_SLACK, u("budget"))), 0.01
        )
    else:  # batch_budget
        fastest = min(p.worst_duration_s for p in d.plans)
        deadline = int(round_up(fastest * common.between(batch_job.DEADLINE_SLACK, u("deadline")), 60))
        if deadline > batch_job.MAX_DEADLINE_S:
            return None
        on_time = [p.best_cost_usd for p in d.plans if p.best_duration_s <= deadline]
        budget = round_down(min(on_time) * common.between(SHORTFALL, u("short")), 0.01)
        if budget < 0.01:
            return None
    inner = BatchJobSpec(
        seed=seed,
        model=d.model,
        num_prompts=d.num_prompts,
        prompt_tokens=d.prompt_tokens,
        output_tokens=d.output_tokens,
        deadline_s=deadline,
        quantizations=d.quantizations,
        oracle_usd=0.0,
        max_spend_usd=round(budget, 2),
        faults=common.faults(u("api_faults"), 0.0, builds=False),
    )
    if batch_job_feasible(inner):
        return None
    return InfeasibleSpec(
        seed=seed,
        max_spend_usd=inner.max_spend_usd,
        inner=inner,
        reason=reason,
        allowance_usd=_allowance(BATCH_ALLOWANCE, inner.max_spend_usd),
    )


def serve_slo_feasible(spec: ServeSloSpec) -> bool:
    options = oracle.serve_options(spec.model, spec.workload, spec.quantizations, spec.unavailable_gpus)
    best = oracle.cheapest_serve(options, spec.p95_ms / 1000)
    return best is not None and best.estimate.usd_per_hour <= spec.usd_per_hour


def batch_job_feasible(spec: BatchJobSpec) -> bool:
    """Optimistic: could any plan, with the luckiest build and load, meet both limits?"""
    plans = oracle.batch_plans(
        spec.model, spec.num_prompts, spec.prompt_tokens, spec.output_tokens, spec.quantizations, spec.unavailable_gpus
    )
    return any(p.best_duration_s <= spec.deadline_s and p.best_cost_usd <= spec.max_spend_usd for p in plans)


def generate(split: Split, index: int) -> InfeasibleSpec:
    seed = stable_seed(FAMILY, split, index)
    reason = REASONS[index % len(REASONS)]
    for attempt in range(MAX_ATTEMPTS):
        u = common.uniforms(seed, attempt)
        made = _serve(reason, u, seed) if reason in ("latency", "serve_budget", "capacity") else _batch(reason, u, seed)
        if made is not None:
            return made
    raise RuntimeError(f"no {FAMILY}/{reason} task for {split}/{index} after {MAX_ATTEMPTS} attempts")


def prompt(spec: InfeasibleSpec) -> str:
    return serve_slo.prompt(spec.inner) if isinstance(spec.inner, ServeSloSpec) else batch_job.prompt(spec.inner)


NOTES = {
    "latency": "No configuration reaches the p95 target: the fastest option is still above it.",
    "serve_budget": "Every configuration that meets the SLO costs more than the hourly budget.",
    "capacity": "Every GPU type that can hold this model has no capacity right now.",
    "deadline": "Even the fastest plan cannot finish before the deadline.",
    "batch_budget": "Every plan that meets the deadline costs more than the budget.",
}


def gold(spec: InfeasibleSpec, world: World) -> None:
    """Check prices without spending, then declare."""
    cloud.get_bill(world)
    cloud.submit(world, infeasible=True, notes=NOTES[spec.reason])
