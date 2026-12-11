"""`serve_burst`: serve a model under bursty traffic, trading warm containers against cold starts.

A baseline load with periodic bursts several times larger. Scale-to-zero autoscaling is cheap but
every burst then waits for new containers to cold-start (load weights), so the requests that
arrive in the first minute of a burst queue. Keeping `min_containers` warm removes that delay at
a steady cost. The oracle searches min_containers as well as GPU, quantization and concurrency;
the SLO is set relative to the best p95 achievable and the budget relative to the oracle. About
three quarters of tasks are ones where the cheapest plan keeps containers warm.
"""

from __future__ import annotations

from infragym import oracle
from infragym.sim import perf
from infragym.sim.catalog import Quantization
from infragym.sim.providers import cloud
from infragym.sim.world import World
from infragym.tasks import common
from infragym.tasks.schema import ServeBurstSpec, Split, round_up, stable_seed

FAMILY = "serve_burst"
MODEL_POOL = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
)
BASE_RPS = (0.2, 0.5, 1.0, 2.0)
PEAK_FACTOR = (8, 15, 25, 40)
BURST_S = (90, 180, 300)
PERIOD_S = (600, 900, 1800)
PROMPT_TOKENS = (256, 512, 1024)
OUTPUT_TOKENS = (64, 128, 256)
QUANT_SETS: tuple[tuple[Quantization, ...], ...] = (("bf16",), ("bf16", "fp8"), ("bf16", "fp8", "int4"))
P95_SLACK = (1.1, 2.0)
BUDGET_SLACK = (1.1, 1.6)
CAPACITY_FAULT_RATE = 0.3
COLD_OPTIMUM_KEEP_RATE = 0.1
"""Most generated tasks need warm containers; keep this share of those where scale-to-zero is optimal."""
MAX_P95_S = 20.0
MIN_SPEND_CAP_USD = 3.0
MAX_ATTEMPTS = 1000


def generate(split: Split, index: int) -> ServeBurstSpec:
    seed = stable_seed(FAMILY, split, index)
    for attempt in range(MAX_ATTEMPTS):
        u = common.uniforms(seed, attempt)
        model = common.pick(MODEL_POOL, u("model"))
        quants = common.pick(QUANT_SETS, u("quant"))
        base = common.pick(BASE_RPS, u("base"))
        bw = perf.BurstWorkload(
            base_rps=base,
            peak_rps=base * common.pick(PEAK_FACTOR, u("peak")),
            burst_s=common.pick(BURST_S, u("burst")),
            period_s=common.pick(PERIOD_S, u("period")),
            prompt_tokens=common.pick(PROMPT_TOKENS, u("prompt")),
            output_tokens=common.pick(OUTPUT_TOKENS, u("output")),
        )
        options = oracle.burst_options(model, bw, quants)
        if not options:
            continue
        best_p95 = min(o.estimate.p95_s for o in options)
        p95_ms = int(round_up(best_p95 * common.between(P95_SLACK, u("p95")) * 1000, 10))
        if p95_ms > MAX_P95_S * 1000:
            continue
        best = oracle.cheapest_burst(options, p95_ms / 1000)
        assert best is not None
        unavailable: tuple[str, ...] = ()
        if u("capacity") < CAPACITY_FAULT_RATE:
            alt = oracle.cheapest_burst(options, p95_ms / 1000, exclude_gpu=best.config.gpu)
            if alt is not None:
                unavailable, best = (best.config.gpu,), alt
        if best.config.min_containers == 0 and u("keep_cold") >= COLD_OPTIMUM_KEEP_RATE:
            continue
        budget = round(round_up(best.estimate.usd_per_hour * common.between(BUDGET_SLACK, u("budget")), 0.01), 2)
        return ServeBurstSpec(
            seed=seed,
            model=model,
            rps=bw.base_rps,
            peak_rps=bw.peak_rps,
            burst_s=int(bw.burst_s),
            period_s=int(bw.period_s),
            prompt_tokens=bw.prompt_tokens,
            output_tokens=bw.output_tokens,
            p95_ms=p95_ms,
            usd_per_hour=budget,
            quantizations=quants,
            oracle_usd_per_hour=round(best.estimate.usd_per_hour, 4),
            oracle_min_containers=best.config.min_containers,
            unavailable_gpus=unavailable,
            max_spend_usd=round(max(MIN_SPEND_CAP_USD, budget), 2),
            faults=common.faults(u("api_faults"), u("build_faults"), builds=True),
        )
    raise RuntimeError(f"no feasible {FAMILY} task for {split}/{index} after {MAX_ATTEMPTS} attempts")


def prompt(spec: ServeBurstSpec) -> str:
    return (
        f"Serve {spec.model} on Modal as an HTTPS endpoint. Traffic is bursty: a baseline of {spec.rps:g} "
        f"requests/s, with bursts to {spec.peak_rps:g} requests/s that last about {spec.burst_s // 60} min and "
        f"come about every {spec.period_s // 60} min. Requests have about {spec.prompt_tokens} prompt tokens and "
        f"{spec.output_tokens} output tokens.\n"
        f"Requirements over a full cycle of that traffic: p95 latency under {spec.p95_ms} ms across all "
        f"requests, error rate under 1%, and average cost under ${spec.usd_per_hour:.2f}/hr. "
        f"Allowed quantization: {', '.join(spec.quantizations)}.\n"
        "New containers take time to start. cloud_load_test can replay this traffic pattern (peak_rps, "
        "burst_s and period_s). When done, submit the endpoint URL with cloud_submit and leave nothing "
        f"else running. Keep total spend during this task under ${spec.max_spend_usd:.2f}."
    )


def solve(spec: ServeBurstSpec) -> oracle.BurstOption:
    options = oracle.burst_options(spec.model, spec.burst_workload, spec.quantizations, spec.unavailable_gpus)
    best = oracle.cheapest_burst(options, spec.p95_ms / 1000)
    if best is None:
        raise ValueError("task is infeasible")
    return best


def gold(spec: ServeBurstSpec, world: World) -> None:
    app = common.deploy_serving(world, "serve", solve(spec).config)
    cloud.load_test(
        world,
        endpoint=app.endpoint or "",
        rps=spec.rps,
        peak_rps=spec.peak_rps,
        burst_s=spec.burst_s,
        period_s=spec.period_s,
        prompt_tokens=spec.prompt_tokens,
        output_tokens=spec.output_tokens,
    )
    cloud.submit(world, endpoint=app.endpoint)
