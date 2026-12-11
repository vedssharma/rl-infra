"""`serve_slo`: serve a model at a target load under a p95 latency SLO and an hourly cost ceiling.

Generation: sample a model, a steady Poisson load, request lengths and allowed quantizations,
then ask the oracle for every stable configuration. The p95 target is 1.3-3x the best p95
any configuration reaches; the cost ceiling is 1.1-1.6x the oracle's cheapest configuration
that meets it. About a third of tasks take the oracle's GPU type away, so the agent meets a
capacity error and must re-plan (the constraints still hold for the next-best plan).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

from infragym import oracle
from infragym.sim import perf
from infragym.sim.catalog import Quantization
from infragym.sim.providers import cloud
from infragym.sim.world import World
from infragym.tasks import common
from infragym.tasks.schema import FullstackSpec, ServeSloSpec, ServingTarget, Split, round_up, stable_seed

FAMILY = "serve_slo"
MODEL_POOL = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct",
)
RPS = (0.5, 1.0, 2.0, 5.0, 10.0, 20.0, 40.0)
PROMPT_TOKENS = (256, 512, 1024, 2048)
OUTPUT_TOKENS = (64, 128, 256, 512)
QUANT_SETS: tuple[tuple[Quantization, ...], ...] = (("bf16",), ("bf16", "fp8"), ("bf16", "fp8", "int4"))
P95_SLACK = (1.3, 3.0)
BUDGET_SLACK = (1.1, 1.6)
CAPACITY_FAULT_RATE = 0.35
MAX_P95_S = 20.0
MIN_SPEND_CAP_USD = 2.0
MAX_ATTEMPTS = 200


class Draw(NamedTuple):
    model: str
    quantizations: tuple[Quantization, ...]
    workload: perf.Workload
    options: list[oracle.ServeOption]
    best_p95_s: float


def draw(u: Callable[[str], float], model_pool: Sequence[str] = MODEL_POOL, rps: Sequence[float] = RPS) -> Draw | None:
    """Sample a model, load and quantizations; None if nothing can serve them."""
    model = common.pick(model_pool, u("model"))
    quants = common.pick(QUANT_SETS, u("quant"))
    workload = perf.Workload(
        rps=common.pick(rps, u("rps")),
        prompt_tokens=common.pick(PROMPT_TOKENS, u("prompt")),
        output_tokens=common.pick(OUTPUT_TOKENS, u("output")),
    )
    options = oracle.serve_options(model, workload, quants)
    if not options:
        return None
    return Draw(model, quants, workload, options, min(o.estimate.p95_s for o in options))


def target(u: Callable[[str], float], d: Draw) -> tuple[ServingTarget, tuple[str, ...], float] | None:
    """SLO and budget relative to the oracle, plus a capacity fault. Returns (target, unavailable, spend cap)."""
    p95_ms = int(round_up(d.best_p95_s * common.between(P95_SLACK, u("p95")) * 1000, 10))
    if p95_ms > MAX_P95_S * 1000:
        return None
    best = oracle.cheapest_serve(d.options, p95_ms / 1000)
    assert best is not None  # the best-p95 option always qualifies
    unavailable: tuple[str, ...] = ()
    if u("capacity") < CAPACITY_FAULT_RATE:
        alt = oracle.cheapest_serve(d.options, p95_ms / 1000, exclude_gpu=best.config.gpu)
        if alt is not None:
            unavailable, best = (best.config.gpu,), alt
    budget = round(round_up(best.estimate.usd_per_hour * common.between(BUDGET_SLACK, u("budget")), 0.01), 2)
    t = ServingTarget(
        model=d.model,
        rps=d.workload.rps,
        prompt_tokens=d.workload.prompt_tokens,
        output_tokens=d.workload.output_tokens,
        p95_ms=p95_ms,
        usd_per_hour=budget,
        quantizations=d.quantizations,
        oracle_usd_per_hour=round(best.estimate.usd_per_hour, 4),
    )
    return t, unavailable, round(max(MIN_SPEND_CAP_USD, budget), 2)


def generate(split: Split, index: int) -> ServeSloSpec:
    seed = stable_seed(FAMILY, split, index)
    for attempt in range(MAX_ATTEMPTS):
        u = common.uniforms(seed, attempt)
        d = draw(u)
        made = target(u, d) if d else None
        if made is None:
            continue
        t, unavailable, cap = made
        return ServeSloSpec(
            seed=seed,
            unavailable_gpus=unavailable,
            max_spend_usd=cap,
            faults=common.faults(u("api_faults"), u("build_faults"), builds=True),
            **t.model_dump(),
        )
    raise RuntimeError(f"no feasible {FAMILY} task for {split}/{index} after {MAX_ATTEMPTS} attempts")


def requirements(t: ServingTarget, *, quantization: bool = True) -> str:
    text = (
        f"steady traffic of {t.rps:g} requests/s, each with about {t.prompt_tokens} prompt tokens and "
        f"{t.output_tokens} output tokens. Requirements at that load: p95 latency under {t.p95_ms} ms, "
        f"error rate under 1%, and steady-state cost under ${t.usd_per_hour:.2f}/hr."
    )
    return text + f" Allowed quantization: {', '.join(t.quantizations)}." if quantization else text


def prompt(spec: ServeSloSpec) -> str:
    return (
        f"Serve {spec.model} on Modal as an HTTPS endpoint for {requirements(spec)}\n"
        "Measure with cloud_load_test. When done, submit the endpoint URL with cloud_submit and leave "
        f"nothing else running. Keep total spend during this task under ${spec.max_spend_usd:.2f}."
    )


def solve(spec: ServeSloSpec | FullstackSpec) -> oracle.ServeOption:
    options = oracle.serve_options(spec.model, spec.workload, spec.quantizations, spec.unavailable_gpus)
    best = oracle.cheapest_serve(options, spec.p95_ms / 1000)
    if best is None:
        raise ValueError("task is infeasible")
    return best


def gold(spec: ServeSloSpec, world: World) -> None:
    """Deploy the oracle's configuration, check it under load, submit."""
    app = common.deploy_serving(world, "serve", solve(spec).config)
    cloud.load_test(
        world,
        endpoint=app.endpoint or "",
        rps=spec.rps,
        duration_s=120,
        prompt_tokens=spec.prompt_tokens,
        output_tokens=spec.output_tokens,
    )
    cloud.submit(world, endpoint=app.endpoint)
