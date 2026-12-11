"""Analytic performance model for LLM serving on one GPU type.

Pure functions of (model, GPU, quantization, scaling settings, workload), with no randomness.
The load-test tool adds seeded measurement noise on top; the oracle and the verifier use these
noise-free numbers. Constants are rough and are calibrated against real vLLM runs in M3.

Per container (a vLLM-like engine with continuous batching):
- Memory: weights x 1.05 + 1.5 GB runtime must leave room for one MAX_MODEL_LEN sequence of
  KV cache in 92% of GPU memory, or the model does not load. What is left is KV cache, which caps
  how many sequences run at once: the effective concurrency can be below the configured one.
- Decode step at batch B: max(memory time, compute time) + a fixed overhead. Memory time reads
  the weights plus B sequences of KV cache at 75% of HBM bandwidth; compute time is
  2 x params x B FLOPs at 50% of peak (fp8 doubles peak on GPUs that support it).
- Prefill: 2 x params x prompt FLOPs at 45% of peak. Time a container spends on prefill slows
  its decode steps by 1 / (1 - prefill share).

Across containers: Modal-style autoscaling runs ceil(in-flight requests / concurrency)
containers, clamped to [max(min_containers, 1), max_containers]. Waiting time comes from an
M/M/k queue over all k = containers x effective-concurrency slots (Erlang C).
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from infragym.sim.catalog import GPU, GPUS, MODELS, Quantization, ServableModel, kv_gb_per_token, weights_gb

MAX_MODEL_LEN = 4096
GPU_MEM_UTILIZATION = 0.92
RUNTIME_GB = 1.5
WEIGHT_OVERHEAD = 1.05
EFF_BANDWIDTH = 0.75
EFF_DECODE_FLOPS = 0.50
EFF_PREFILL_FLOPS = 0.45
STEP_OVERHEAD_S = 0.004
MAX_PREFILL_SHARE = 0.9
REQUEST_TIMEOUT_S = 30.0
# Output lengths vary around the mean; these scale the decode part of service time.
OUTPUT_QUANTILE_FACTOR = {0.5: 0.95, 0.95: 1.35, 0.99: 1.6}


class Workload(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    rps: float = Field(gt=0)
    prompt_tokens: int = Field(ge=1)
    output_tokens: int = Field(ge=1)

    @property
    def seq_tokens(self) -> int:
        return self.prompt_tokens + self.output_tokens


class ServingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    model: str
    gpu: str
    quantization: Quantization
    min_containers: int
    max_containers: int
    concurrency: int


class ServingEstimate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    containers: int
    effective_concurrency: int
    service_s: float
    utilization: float
    stable: bool
    p50_s: float
    p95_s: float
    p99_s: float
    error_rate: float
    throughput_rps: float
    usd_per_hour: float


# -- memory --------------------------------------------------------------------------------


def usable_mem_gb(gpu: GPU) -> float:
    return gpu.mem_gb * GPU_MEM_UTILIZATION


def load_mem_gb(model: ServableModel, quantization: Quantization) -> float:
    """Memory needed to load the model and hold one full-length sequence."""
    return weights_gb(model, quantization) * WEIGHT_OVERHEAD + RUNTIME_GB + kv_gb_per_token(model) * MAX_MODEL_LEN


def loads(model: ServableModel, gpu: GPU, quantization: Quantization) -> bool:
    if quantization == "fp8" and not gpu.fp8:
        return False
    return load_mem_gb(model, quantization) <= usable_mem_gb(gpu)


def kv_capacity_tokens(model: ServableModel, gpu: GPU, quantization: Quantization) -> int:
    free = usable_mem_gb(gpu) - weights_gb(model, quantization) * WEIGHT_OVERHEAD - RUNTIME_GB
    return max(0, int(free / kv_gb_per_token(model)))


def effective_concurrency(
    model: ServableModel, gpu: GPU, quantization: Quantization, concurrency: int, seq_tokens: int
) -> int:
    return max(1, min(concurrency, kv_capacity_tokens(model, gpu, quantization) // seq_tokens))


# -- timing --------------------------------------------------------------------------------


def _peak_flops(gpu: GPU, quantization: Quantization) -> float:
    return gpu.bf16_tflops * 1e12 * (2.0 if quantization == "fp8" and gpu.fp8 else 1.0)


def step_s(model: ServableModel, gpu: GPU, quantization: Quantization, batch: float, context_tokens: float) -> float:
    """One decode step for `batch` sequences with `context_tokens` of KV each."""
    read_bytes = (weights_gb(model, quantization) + batch * context_tokens * kv_gb_per_token(model)) * 1e9
    t_mem = read_bytes / (gpu.hbm_tbps * 1e12 * EFF_BANDWIDTH)
    t_compute = 2 * model.params_b * 1e9 * batch / (_peak_flops(gpu, quantization) * EFF_DECODE_FLOPS)
    return max(t_mem, t_compute) + STEP_OVERHEAD_S


def prefill_s(model: ServableModel, gpu: GPU, quantization: Quantization, prompt_tokens: int) -> float:
    flops = 2 * model.params_b * 1e9 * prompt_tokens
    return flops / (_peak_flops(gpu, quantization) * EFF_PREFILL_FLOPS) + STEP_OVERHEAD_S


def _service(
    model: ServableModel, gpu: GPU, q: Quantization, w: Workload, batch: float, arrivals_per_container_s: float
) -> tuple[float, float, float]:
    """(prefill, per-token decode step incl. prefill interference, mean service time)."""
    pre = prefill_s(model, gpu, q, w.prompt_tokens)
    share = min(arrivals_per_container_s * pre, MAX_PREFILL_SHARE)
    step = step_s(model, gpu, q, batch, w.prompt_tokens + w.output_tokens / 2) / (1 - share)
    return pre, step, pre + w.output_tokens * step


def _settle_batch(
    model: ServableModel, gpu: GPU, q: Quantization, w: Workload, c_eff: int, n: int
) -> tuple[float, float, float, float]:
    """Fixed point of batch size = in-flight requests per container (Little's law), capped at c_eff."""
    batch = float(c_eff)
    for _ in range(12):
        _, _, s = _service(model, gpu, q, w, batch, w.rps / n)
        batch = min(max(w.rps * s / n, 1.0), float(c_eff))
    pre, step, s = _service(model, gpu, q, w, batch, w.rps / n)
    return pre, step, s, batch


# -- queueing --------------------------------------------------------------------------------


def erlang_c(servers: int, offered_load: float) -> float:
    """Probability an arrival waits in an M/M/k queue (needs offered_load < servers)."""
    if offered_load <= 0:
        return 0.0
    b = 1.0
    for j in range(1, servers + 1):
        b = offered_load * b / (j + offered_load * b)
    return servers * b / (servers - offered_load * (1 - b))


def _resolve(config: ServingConfig) -> tuple[ServableModel, GPU]:
    return MODELS[config.model], GPUS[config.gpu]


def estimate(config: ServingConfig, workload: Workload) -> ServingEstimate:
    """Steady-state serving behaviour under Poisson traffic. The model must load (`loads`)."""
    m, g = _resolve(config)
    q, w = config.quantization, workload
    if not loads(m, g, q):
        raise ValueError(f"{config.model} ({q}) does not load on {config.gpu}")
    c_eff = effective_concurrency(m, g, q, config.concurrency, w.seq_tokens)

    # Autoscaler: the fewest containers (from max(min_containers, 1)) whose in-flight requests fit
    # their concurrency and whose prefill load leaves time to decode; max_containers otherwise.
    lo = max(config.min_containers, 1)
    n = lo
    for n in range(lo, max(lo, config.max_containers) + 1):
        pre, step, s, _ = _settle_batch(m, g, q, w, c_eff, n)
        if w.rps * s / n <= c_eff and w.rps / n * pre < MAX_PREFILL_SHARE:
            break
    pre, step, s, _ = _settle_batch(m, g, q, w, c_eff, n)

    k = n * c_eff
    offered = w.rps * s
    usd = n * g.modal_usd_per_hour

    def svc(quantile: float) -> float:
        return pre + w.output_tokens * step * OUTPUT_QUANTILE_FACTOR[quantile]

    if offered >= k or w.rps / n * pre >= MAX_PREFILL_SHARE:
        capacity = min(k / s, n * MAX_PREFILL_SHARE / pre)
        return ServingEstimate(
            containers=n,
            effective_concurrency=c_eff,
            service_s=s,
            utilization=1.0,
            stable=False,
            p50_s=REQUEST_TIMEOUT_S,
            p95_s=REQUEST_TIMEOUT_S,
            p99_s=REQUEST_TIMEOUT_S,
            error_rate=1 - capacity / w.rps,
            throughput_rps=capacity,
            usd_per_hour=usd,
        )

    p_wait = erlang_c(k, offered)
    drain = (k - offered) / s  # rate at which the queue empties: k*mu - lambda

    def wait(quantile: float) -> float:
        tail = 1 - quantile
        return 0.0 if p_wait <= tail else math.log(p_wait / tail) / drain

    def total(quantile: float) -> float:
        return min(svc(quantile) + wait(quantile), REQUEST_TIMEOUT_S)

    slack = REQUEST_TIMEOUT_S - svc(0.5)
    error_rate = 1.0 if slack <= 0 else min(1.0, p_wait * math.exp(-drain * slack))
    return ServingEstimate(
        containers=n,
        effective_concurrency=c_eff,
        service_s=s,
        utilization=offered / k,
        stable=True,
        p50_s=total(0.5),
        p95_s=total(0.95),
        p99_s=total(0.99),
        error_rate=error_rate,
        throughput_rps=w.rps * (1 - error_rate),
        usd_per_hour=usd,
    )


def batch_throughput_rps(
    model: ServableModel, gpu: GPU, quantization: Quantization, concurrency: int, w: Workload
) -> float:
    """Requests per second for one saturated container: every slot always busy.

    Solves rate = c_eff / S(rate), where S grows with rate through prefill interference, by
    bisection on rate in (0, MAX_PREFILL_SHARE / prefill).
    """
    c_eff = effective_concurrency(model, gpu, quantization, concurrency, w.seq_tokens)
    lo, hi = 0.0, MAX_PREFILL_SHARE / prefill_s(model, gpu, quantization, w.prompt_tokens)
    for _ in range(60):
        mid = (lo + hi) / 2
        _, _, s = _service(model, gpu, quantization, w, c_eff, mid)
        if c_eff / s > mid:
            lo = mid
        else:
            hi = mid
    return lo


# -- bursty traffic and cold starts ----------------------------------------------------------

SCALEDOWN_S = 60.0
"""Seconds an autoscaled container stays up after its load goes away (Modal's default window)."""


class BurstWorkload(BaseModel):
    """A baseline load with periodic bursts: `peak_rps` for `burst_s`, once every `period_s`."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    base_rps: float = Field(gt=0)
    peak_rps: float = Field(gt=0)
    burst_s: float = Field(gt=0)
    period_s: float = Field(gt=0)
    prompt_tokens: int = Field(ge=1)
    output_tokens: int = Field(ge=1)

    @property
    def base(self) -> Workload:
        return Workload(rps=self.base_rps, prompt_tokens=self.prompt_tokens, output_tokens=self.output_tokens)

    @property
    def peak(self) -> Workload:
        return Workload(rps=self.peak_rps, prompt_tokens=self.prompt_tokens, output_tokens=self.output_tokens)


class BurstEstimate(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    base_containers: int
    peak_containers: int
    warm_at_burst: int
    """Containers already up when a burst starts: max(min_containers, what the baseline needs)."""
    cold_start_s: float
    max_wait_s: float
    """Longest queueing delay while new containers cold-start (0 if the warm ones cope)."""
    delayed_fraction: float
    """Share of all requests that arrive while the cold-start backlog is being worked off."""
    stable: bool
    p50_s: float
    p95_s: float
    p99_s: float
    error_rate: float
    usd_per_hour: float
    """Average over a full period, cold starts and scale-down windows included."""


def _steady_tail(e: ServingEstimate, x: float) -> float:
    """P(latency > x) for a steady segment, log-linear through its known quantiles."""
    if not e.stable:
        return 1.0 if x < REQUEST_TIMEOUT_S else 0.0
    points = [(0.0, 1.0), (e.p50_s, 0.5), (e.p95_s, 0.05), (e.p99_s, 0.01)]
    if x >= REQUEST_TIMEOUT_S:
        return 0.0
    for (x0, p0), (x1, p1) in itertools.pairwise(points):
        if x <= x1:
            if x1 <= x0:
                return p1
            frac = (x - x0) / (x1 - x0)
            return math.exp(math.log(p0) + frac * (math.log(p1) - math.log(p0)))
    # Past p99: keep the p95 -> p99 decay rate.
    (x0, p0), (x1, p1) = points[-2], points[-1]
    rate = (math.log(p0) - math.log(p1)) / max(x1 - x0, 1e-6)
    return p1 * math.exp(-rate * (x - x1))


def _quantile(tail: Callable[[float], float], q: float) -> float:
    if tail(REQUEST_TIMEOUT_S - 1e-9) > 1 - q:
        return REQUEST_TIMEOUT_S
    lo, hi = 0.0, REQUEST_TIMEOUT_S
    for _ in range(50):
        mid = (lo + hi) / 2
        if tail(mid) > 1 - q:
            lo = mid
        else:
            hi = mid
    return hi


def estimate_burst(config: ServingConfig, bw: BurstWorkload, cold_start_s: float) -> BurstEstimate:
    """Latency and average cost over one period of bursty traffic.

    Between bursts the app runs what the baseline needs (at least `min_containers`). When a burst
    starts, the autoscaler asks for the peak's containers at once; new ones take `cold_start_s`
    to come up, and until then the warm containers serve at their saturated rate. Arrivals beyond
    that rate queue (a fluid backlog). A request arriving at time t waits until cumulative
    service catches up with it; with constant arrival rates the waits are uniform on
    [0, max_wait], where max_wait = cold_start_s * (1 - warm_capacity / peak_rps).
    """
    m, g = _resolve(config)
    q = config.quantization
    base, peak = estimate(config, bw.base), estimate(config, bw.peak)
    warm = max(config.min_containers, base.containers)
    n_peak = max(peak.containers, warm)
    price = g.modal_usd_per_hour
    quiet_s = max(bw.period_s - bw.burst_s - SCALEDOWN_S, 0.0)
    usd = price * (base.containers * quiet_s + n_peak * (bw.period_s - quiet_s)) / bw.period_s
    total = bw.base_rps * (bw.period_s - bw.burst_s) + bw.peak_rps * bw.burst_s
    share_base = bw.base_rps * (bw.period_s - bw.burst_s) / total

    per_container = batch_throughput_rps(m, g, q, config.concurrency, bw.peak)
    warm_cap, full_cap = warm * per_container, n_peak * per_container
    max_wait = delayed_s = 0.0
    if peak.stable and warm < n_peak and warm_cap < bw.peak_rps:
        max_wait = cold_start_s * (1 - warm_cap / bw.peak_rps)
        if full_cap > bw.peak_rps:
            delayed_s = min(cold_start_s * (full_cap - warm_cap) / (full_cap - bw.peak_rps), bw.burst_s)
        else:
            delayed_s = bw.burst_s
    share_delayed = bw.peak_rps * delayed_s / total
    share_peak = 1 - share_base - share_delayed

    def delayed_tail(x: float) -> float:
        if x >= REQUEST_TIMEOUT_S:
            return 0.0
        return min(1.0, max(0.0, (max_wait - (x - peak.p50_s)) / max_wait)) if max_wait > 0 else 0.0

    def tail(x: float) -> float:
        return share_base * _steady_tail(base, x) + share_peak * _steady_tail(peak, x) + share_delayed * delayed_tail(x)

    timeouts = min(1.0, max(0.0, (max_wait - (REQUEST_TIMEOUT_S - peak.p50_s)) / max_wait)) if max_wait > 0 else 0.0
    error_rate = share_base * base.error_rate + share_peak * peak.error_rate + share_delayed * timeouts
    return BurstEstimate(
        base_containers=base.containers,
        peak_containers=n_peak,
        warm_at_burst=warm,
        cold_start_s=cold_start_s,
        max_wait_s=max_wait,
        delayed_fraction=share_delayed,
        stable=base.stable and peak.stable,
        p50_s=_quantile(tail, 0.5),
        p95_s=_quantile(tail, 0.95),
        p99_s=_quantile(tail, 0.99),
        error_rate=error_rate,
        usd_per_hour=usd,
    )
