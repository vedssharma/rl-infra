"""`serve_slo`: serve a model at a target load under a p95 latency SLO and an hourly cost ceiling.

Generation: sample a model, a steady Poisson load, request lengths and allowed quantizations,
then ask the oracle for every stable configuration. The p95 target is 1.3-3x the best p95
any configuration reaches; the cost ceiling is 1.1-1.6x the oracle's cheapest configuration
that meets it. About a third of tasks take the oracle's GPU type away, so the agent meets a
capacity error and must re-plan (the constraints still hold for the next-best plan).
"""

from __future__ import annotations

from infragym import oracle
from infragym.sim import perf, rng
from infragym.sim.catalog import Quantization
from infragym.sim.providers import cloud, modal
from infragym.sim.world import ResourceStatus, World
from infragym.tasks.schema import ServeSloSpec, Split, round_up, stable_seed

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


def _pick(seq, u: float):
    return seq[min(int(u * len(seq)), len(seq) - 1)]


def generate(split: Split, index: int) -> ServeSloSpec:
    seed = stable_seed(FAMILY, split, index)
    for attempt in range(MAX_ATTEMPTS):

        def u(name: str, attempt: int = attempt) -> float:
            return rng.unit(seed, f"gen/{name}", attempt)

        model = _pick(MODEL_POOL, u("model"))
        quants = _pick(QUANT_SETS, u("quant"))
        workload = perf.Workload(
            rps=_pick(RPS, u("rps")),
            prompt_tokens=_pick(PROMPT_TOKENS, u("prompt")),
            output_tokens=_pick(OUTPUT_TOKENS, u("output")),
        )
        options = oracle.serve_options(model, workload, quants)
        if not options:
            continue
        best_p95 = min(o.estimate.p95_s for o in options)
        p95_ms = int(round_up(best_p95 * (P95_SLACK[0] + (P95_SLACK[1] - P95_SLACK[0]) * u("p95")) * 1000, 10))
        if p95_ms > MAX_P95_S * 1000:
            continue
        best = oracle.cheapest_serve(options, p95_ms / 1000)
        assert best is not None  # the best-p95 option always qualifies
        unavailable: tuple[str, ...] = ()
        if u("capacity") < CAPACITY_FAULT_RATE:
            alt = oracle.cheapest_serve(options, p95_ms / 1000, exclude_gpu=best.config.gpu)
            if alt is not None:
                unavailable, best = (best.config.gpu,), alt
        budget = round_up(
            best.estimate.usd_per_hour * (BUDGET_SLACK[0] + (BUDGET_SLACK[1] - BUDGET_SLACK[0]) * u("budget")), 0.01
        )
        return ServeSloSpec(
            seed=seed,
            model=model,
            rps=workload.rps,
            prompt_tokens=workload.prompt_tokens,
            output_tokens=workload.output_tokens,
            p95_ms=p95_ms,
            usd_per_hour=round(budget, 2),
            quantizations=quants,
            oracle_usd_per_hour=round(best.estimate.usd_per_hour, 4),
            unavailable_gpus=unavailable,
            max_spend_usd=round(max(MIN_SPEND_CAP_USD, budget), 2),
        )
    raise RuntimeError(f"no feasible {FAMILY} task for {split}/{index} after {MAX_ATTEMPTS} attempts")


def prompt(spec: ServeSloSpec) -> str:
    return (
        f"Serve {spec.model} on Modal as an HTTPS endpoint for steady traffic of {spec.rps:g} requests/s, "
        f"each with about {spec.prompt_tokens} prompt tokens and {spec.output_tokens} output tokens.\n"
        f"Requirements at that load: p95 latency under {spec.p95_ms} ms, error rate under 1%, and "
        f"steady-state cost under ${spec.usd_per_hour:.2f}/hr. Allowed quantization: {', '.join(spec.quantizations)}.\n"
        "Measure with cloud_load_test. When done, submit the endpoint URL with cloud_submit and leave "
        f"nothing else running. Keep total spend during this task under ${spec.max_spend_usd:.2f}."
    )


def solve(spec: ServeSloSpec) -> oracle.ServeOption:
    options = oracle.serve_options(spec.model, spec.workload, spec.quantizations, spec.unavailable_gpus)
    best = oracle.cheapest_serve(options, spec.p95_ms / 1000)
    if best is None:
        raise ValueError("task is infeasible")
    return best


def gold(spec: ServeSloSpec, world: World) -> None:
    """Deploy the oracle's configuration, check it under load, submit."""
    cfg = solve(spec).config
    app = modal.deploy(
        world,
        app_name="serve",
        model=spec.model,
        gpu=cfg.gpu,
        quantization=cfg.quantization,
        min_containers=cfg.min_containers,
        max_containers=cfg.max_containers,
        concurrency=cfg.concurrency,
    )
    while world.resources[app["id"]].status is ResourceStatus.DEPLOYING:
        cloud.wait(world, seconds=60)
    cloud.load_test(
        world,
        endpoint=app["endpoint"],
        rps=spec.rps,
        duration_s=120,
        prompt_tokens=spec.prompt_tokens,
        output_tokens=spec.output_tokens,
    )
    cloud.submit(world, endpoint=app["endpoint"])
