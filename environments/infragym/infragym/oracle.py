"""Exhaustive solvers over the noise-free performance model.

Used three ways: the generators set constraints relative to the optimum (so every task is
feasible but not slack), the gold solutions in `Task.validate` follow the optimal plan, and the
verifier reports cost regret against it.
"""

from __future__ import annotations

from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict

from infragym.sim import perf, training
from infragym.sim.catalog import DATASETS, GPUS, MODELS, Quantization
from infragym.sim.providers import finetune, modal
from infragym.sim.world import FinetuneMethod

CONCURRENCY_GRID = (1, 2, 4, 8, 16, 32, 64, 128, 256)
MAX_ERROR_RATE = 0.01
# Worst-case time spent in API calls before a batch job starts, retries of transient errors included.
API_LATENCY_MAX_S = 30.0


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
    best_duration_s: float
    """With the fastest build and load and no API latency: no run of this plan finishes sooner."""
    best_cost_usd: float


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


class BurstOption(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    config: perf.ServingConfig
    estimate: perf.BurstEstimate


def burst_options(
    model: str, bw: perf.BurstWorkload, quantizations: Iterable[Quantization], unavailable: Iterable[str] = ()
) -> list[BurstOption]:
    """Every stable configuration under bursty traffic, over min_containers too (up to the peak's need)."""
    out = []
    for gpu, q in _hardware(model, quantizations, unavailable):
        cold = modal.cold_start_s(model, q)
        for conc in CONCURRENCY_GRID:
            m = 0
            while True:
                cfg = perf.ServingConfig(
                    model=model,
                    gpu=gpu.name,
                    quantization=q,
                    min_containers=m,
                    max_containers=modal.MAX_CONTAINERS_LIMIT,
                    concurrency=conc,
                )
                est = perf.estimate_burst(cfg, bw, cold)
                if not est.stable:
                    break
                if est.error_rate <= MAX_ERROR_RATE:
                    out.append(BurstOption(config=cfg, estimate=est))
                if m >= est.peak_containers or m >= modal.MAX_CONTAINERS_LIMIT:
                    break
                m += 1
    return out


def cheapest_burst(options: Iterable[BurstOption], p95_s: float, exclude_gpu: str | None = None) -> BurstOption | None:
    ok = [o for o in options if o.estimate.p95_s <= p95_s and o.config.gpu != exclude_gpu]
    return min(
        ok,
        key=lambda o: (
            o.estimate.usd_per_hour,
            o.estimate.p95_s,
            o.config.gpu,
            o.config.concurrency,
            o.config.min_containers,
        ),
        default=None,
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
        load_lo, load_hi = modal.load_s_bounds(model, q)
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
                        best_duration_s=modal.BUILD_S[0] + load_lo + run_s,
                        best_cost_usd=n * gpu.modal_usd_per_hour * (load_lo + run_s) / 3600,
                    )
                )
    return out


def cheapest_batch(plans: Iterable[BatchPlan], deadline_s: float, exclude_gpu: str | None = None) -> BatchPlan | None:
    ok = [p for p in plans if p.worst_duration_s <= deadline_s and p.gpu != exclude_gpu]
    return min(
        ok, key=lambda p: (p.worst_cost_usd, p.worst_duration_s, p.gpu, p.concurrency, p.containers), default=None
    )


GOLD_CHECKPOINT_MINUTES = 15


class FinetunePlan(BaseModel):
    """A fine-tuning plan, timed with no preemptions (the generator replays gold with them)."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    gpu: str
    gpu_count: int
    method: FinetuneMethod
    worst_duration_s: float
    worst_cost_usd: float


def finetune_plans(
    model: str, dataset: str, epochs: int, methods: Iterable[FinetuneMethod], unavailable: Iterable[str] = ()
) -> list[FinetunePlan]:
    m, blocked, out = MODELS[model], set(unavailable), []
    tokens = DATASETS[dataset] * epochs
    for gpu in GPUS.values():
        if gpu.name in blocked:
            continue
        for method in methods:
            _, load_hi = finetune.load_s_bounds(model, method)
            ckpt = training.checkpoint_s(m, method)
            for n in training.GPU_COUNTS:
                if not training.fits(m, gpu, method, n):
                    continue
                train = training.wall_s(
                    tokens / training.tokens_per_s(m, gpu, method, n), GOLD_CHECKPOINT_MINUTES, ckpt
                )
                out.append(
                    FinetunePlan(
                        gpu=gpu.name,
                        gpu_count=n,
                        method=method,
                        worst_duration_s=API_LATENCY_MAX_S + modal.BUILD_S[1] + load_hi + train,
                        worst_cost_usd=n * gpu.modal_usd_per_hour * (load_hi + train) / 3600,
                    )
                )
    return out


def cheapest_finetune(
    plans: Iterable[FinetunePlan], deadline_s: float, exclude_gpu: str | None = None
) -> FinetunePlan | None:
    ok = [p for p in plans if p.worst_duration_s <= deadline_s and p.gpu != exclude_gpu]
    return min(ok, key=lambda p: (p.worst_cost_usd, p.worst_duration_s, p.gpu, p.gpu_count, p.method), default=None)
