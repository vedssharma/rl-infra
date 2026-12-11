"""Properties the serving performance model must keep, whatever its constants."""

from __future__ import annotations

import pytest

from infragym.sim import perf
from infragym.sim.catalog import GPUS, MODELS, Quantization

QWEN7 = "Qwen/Qwen2.5-7B-Instruct"


def cfg(gpu: str = "A10", q: Quantization = "bf16", conc: int = 32, lo: int = 0, hi: int = 4, model: str = QWEN7):
    return perf.ServingConfig(
        model=model, gpu=gpu, quantization=q, min_containers=lo, max_containers=hi, concurrency=conc
    )


def wl(rps: float, prompt: int = 512, out: int = 128) -> perf.Workload:
    return perf.Workload(rps=rps, prompt_tokens=prompt, output_tokens=out)


def test_memory_limits():
    big = MODELS["Qwen/Qwen2.5-72B-Instruct"]
    assert not perf.loads(big, GPUS["H100"], "bf16")
    assert perf.loads(big, GPUS["B200"], "bf16")
    assert perf.loads(big, GPUS["H100"], "int4")
    assert not perf.loads(MODELS[QWEN7], GPUS["A10"], "fp8"), "no fp8 on A10"


def test_kv_cache_caps_concurrency():
    m, g = MODELS["Qwen/Qwen2.5-32B-Instruct"], GPUS["A100-80GB"]
    assert perf.effective_concurrency(m, g, "bf16", 256, 4096) < 256
    assert perf.effective_concurrency(m, g, "int4", 256, 4096) > perf.effective_concurrency(m, g, "bf16", 256, 4096)


@pytest.mark.parametrize("config", [cfg(lo=4), cfg("H100", "fp8", 64, lo=2, hi=2), cfg("L4", "int4", 8, lo=8, hi=8)])
def test_latency_never_falls_as_load_rises_on_fixed_containers(config):
    p95 = [perf.estimate(config, wl(r)).p95_s for r in (0.25, 0.5, 1, 2, 4, 8, 16, 32, 64)]
    assert p95 == sorted(p95)


def test_autoscaling_adds_a_container_when_in_flight_exceeds_concurrency():
    """With autoscaling, p95 can dip when load rises enough to add a container (a real sawtooth)."""
    config = cfg("H100", "fp8", 64)
    at32, at48 = perf.estimate(config, wl(32)), perf.estimate(config, wl(48))
    assert (at32.containers, at48.containers) == (1, 2)
    assert at48.p95_s < at32.p95_s


def test_more_containers_help_under_overload():
    tight, roomy = perf.estimate(cfg(hi=1), wl(8)), perf.estimate(cfg(hi=8), wl(8))
    assert not tight.stable and roomy.stable
    assert roomy.p95_s < tight.p95_s and roomy.error_rate < tight.error_rate


def test_concurrency_one_is_a_trap_at_load():
    one, many = perf.estimate(cfg(conc=1, hi=16), wl(10)), perf.estimate(cfg(conc=64, hi=16), wl(10))
    assert one.usd_per_hour > many.usd_per_hour
    assert one.p95_s > many.p95_s


def test_faster_hardware_is_faster():
    a10, h100 = perf.estimate(cfg("A10"), wl(1)), perf.estimate(cfg("H100"), wl(1))
    assert h100.service_s < a10.service_s


def test_quantization_speeds_up_decode():
    bf16, int4 = perf.estimate(cfg("A10", "bf16"), wl(1)), perf.estimate(cfg("A10", "int4"), wl(1))
    assert int4.service_s < bf16.service_s


def test_min_containers_set_a_floor_on_cost():
    assert perf.estimate(cfg(lo=3, hi=4), wl(0.5)).containers == 3


def test_erlang_c_known_values():
    assert perf.erlang_c(1, 0.5) == pytest.approx(0.5)  # M/M/1: P(wait) = utilization
    assert perf.erlang_c(2, 1.0) == pytest.approx(1 / 3)


def test_batch_throughput_is_a_fixed_point():
    m, g, w = MODELS[QWEN7], GPUS["A10"], wl(1)
    rate = perf.batch_throughput_rps(m, g, "bf16", 64, w)
    c_eff = perf.effective_concurrency(m, g, "bf16", 64, w.seq_tokens)
    _, _, s = perf._service(m, g, "bf16", w, c_eff, rate)
    assert rate == pytest.approx(c_eff / s, rel=1e-6)
    assert perf.batch_throughput_rps(m, GPUS["H100"], "bf16", 64, w) > rate


def test_estimate_is_deterministic():
    assert perf.estimate(cfg(), wl(3)) == perf.estimate(cfg(), wl(3))


def test_unloadable_config_raises():
    with pytest.raises(ValueError):
        perf.estimate(cfg("T4", model="Qwen/Qwen2.5-32B-Instruct"), wl(1))
