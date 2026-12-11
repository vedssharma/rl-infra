"""Exhaustive solvers over the noise-free performance model.

Used three ways: the generators set constraints relative to the optimum (so every task is
feasible but not slack), the gold solutions in `Task.validate` follow the optimal plan, and the
verifier reports cost regret against it.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from infragym.sim import perf
from infragym.sim.catalog import GPUS, MODELS, Quantization
from infragym.sim.providers import modal

CONCURRENCY_GRID = (1, 2, 4, 8, 16, 32, 64, 128, 256)
MAX_ERROR_RATE = 0.01
API_LATENCY_MAX_S = 3.0


class ServeOption(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    config: perf.ServingConfig
    estimate: perf.ServingEstimate


class BatchPlan(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    gpu: str
    quantization: Quantization
    containers: int
    concurrency: int
    worst_duration_s: float
    """From submitting the job to its finish, with the slowest build and load."""
    worst_cost_usd: float


def _hardware(model: str, quantizations: Iterable[Quantization], unavailable: Iterable[str]):
    m, blocked = MODELS[model], set(unavailable)
    for gpu in GPUS.values():
        if gpu.name in blocked:
            continue
        for q in quantizations:
            if perf.loads(m, gpu, q):
                yield gpu, q


def serve_options(
    model: str, workload: perf.Workload, quantizations: Iterable[Quantization], unavailable: Iterable[str] = ()
) -> list[ServeOption]:
    """Every stable configuration with errors under 1%, scale-to-zero, up to 16 containers."""
    out = []
    for gpu, q in _hardware(model, quantizations, unavailable):
        for conc in CONCURRENCY_GRID:
            cfg = perf.ServingConfig(
                model=model,
                gpu=gpu.name,
                quantization=q,
                min_containers=0,
                max_containers=modal.MAX_CONTAINERS_LIMIT,
                concurrency=conc,
            )
            est = perf.estimate(cfg, workload)
            if est.stable and est.error_rate <= MAX_ERROR_RATE:
                out.append(ServeOption(config=cfg, estimate=est))
    return out


def cheapest_serve(options: Iterable[ServeOption], p95_s: float, exclude_gpu: str | None = None) -> ServeOption | None:
    ok = [o for o in options if o.estimate.p95_s <= p95_s and o.config.gpu != exclude_gpu]
    return min(
        ok, key=lambda o: (o.estimate.usd_per_hour, o.estimate.p95_s, o.config.gpu, o.config.concurrency), default=None
    )


def batch_plans(
    model: str,
    num_prompts: int,
    prompt_tokens: int,
    output_tokens: int,
    quantizations: Iterable[Quantization],
    unavailable: Iterable[str] = (),
) -> list[BatchPlan]:
    m = MODELS[model]
    w = perf.Workload(rps=1.0, prompt_tokens=prompt_tokens, output_tokens=output_tokens)
    out = []
    for gpu, q in _hardware(model, quantizations, unavailable):
        _, load_hi = modal.load_s_bounds(model, q)
        for conc in CONCURRENCY_GRID:
            per_container = perf.batch_throughput_rps(m, gpu, q, conc, w)
            for n in range(1, modal.MAX_CONTAINERS_LIMIT + 1):
                run_s = num_prompts / (n * per_container)
                out.append(
                    BatchPlan(
                        model=model,
                        gpu=gpu.name,
                        quantization=q,
                        containers=n,
                        concurrency=conc,
                        worst_duration_s=API_LATENCY_MAX_S + modal.BUILD_S[1] + load_hi + run_s,
                        worst_cost_usd=n * gpu.modal_usd_per_hour * (load_hi + run_s) / 3600,
                    )
                )
    return out


def cheapest_batch(plans: Iterable[BatchPlan], deadline_s: float, exclude_gpu: str | None = None) -> BatchPlan | None:
    ok = [p for p in plans if p.worst_duration_s <= deadline_s and p.gpu != exclude_gpu]
    return min(
        ok, key=lambda p: (p.worst_cost_usd, p.worst_duration_s, p.gpu, p.concurrency, p.containers), default=None
    )
