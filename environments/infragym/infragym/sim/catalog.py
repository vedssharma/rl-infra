"""Static catalogs: GPUs, list prices, and servable models.

Frozen and versioned so results stay reproducible. Modal prices are copied from
`~/infra-agent/src/gpu_agent/pricing.py` (captured 2026-11-04). GPU performance numbers are
approximate dense spec-sheet values. They feed the performance model in M1, and calibration
against real runs (M3) may replace them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

CATALOG_VERSION = "2026-12-11.m0"

Quantization = Literal["bf16", "fp8", "int4"]
BYTES_PER_PARAM: dict[str, float] = {"bf16": 2.0, "fp8": 1.0, "int4": 0.5}


class GPU(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    mem_gb: float
    bf16_tflops: float
    hbm_tbps: float
    fp8: bool
    modal_usd_per_hour: float


GPUS: dict[str, GPU] = {
    g.name: g
    for g in (
        GPU(name="T4", mem_gb=16, bf16_tflops=65, hbm_tbps=0.32, fp8=False, modal_usd_per_hour=0.59),
        GPU(name="L4", mem_gb=24, bf16_tflops=121, hbm_tbps=0.30, fp8=True, modal_usd_per_hour=0.80),
        GPU(name="A10", mem_gb=24, bf16_tflops=125, hbm_tbps=0.60, fp8=False, modal_usd_per_hour=1.10),
        GPU(name="L40S", mem_gb=48, bf16_tflops=362, hbm_tbps=0.86, fp8=True, modal_usd_per_hour=1.95),
        GPU(name="A100-40GB", mem_gb=40, bf16_tflops=312, hbm_tbps=1.56, fp8=False, modal_usd_per_hour=2.10),
        GPU(name="A100-80GB", mem_gb=80, bf16_tflops=312, hbm_tbps=2.04, fp8=False, modal_usd_per_hour=2.50),
        GPU(name="H100", mem_gb=80, bf16_tflops=989, hbm_tbps=3.35, fp8=True, modal_usd_per_hour=3.95),
        GPU(name="H200", mem_gb=141, bf16_tflops=989, hbm_tbps=4.80, fp8=True, modal_usd_per_hour=4.54),
        GPU(name="B200", mem_gb=180, bf16_tflops=2250, hbm_tbps=8.00, fp8=True, modal_usd_per_hour=6.25),
    )
}

_GPU_ALIASES = {"A10G": "A10", "A100": "A100-40GB", "A100-40": "A100-40GB", "A100-80": "A100-80GB"}


def normalize_gpu(name: str) -> str | None:
    """The catalog key for a GPU name or alias, or None if unknown."""
    key = name.strip().upper()
    key = _GPU_ALIASES.get(key, key)
    return key if key in GPUS else None


class ServableModel(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    params_b: float


MODELS: dict[str, ServableModel] = {
    m.id: m
    for m in (
        ServableModel(id="Qwen/Qwen2.5-0.5B-Instruct", params_b=0.49),
        ServableModel(id="Qwen/Qwen2.5-1.5B-Instruct", params_b=1.54),
        ServableModel(id="Qwen/Qwen2.5-7B-Instruct", params_b=7.62),
        ServableModel(id="Qwen/Qwen2.5-14B-Instruct", params_b=14.7),
        ServableModel(id="Qwen/Qwen2.5-32B-Instruct", params_b=32.5),
        ServableModel(id="Qwen/Qwen2.5-72B-Instruct", params_b=72.7),
        ServableModel(id="meta-llama/Llama-3.1-8B-Instruct", params_b=8.03),
        ServableModel(id="meta-llama/Llama-3.1-70B-Instruct", params_b=70.6),
        ServableModel(id="mistralai/Mistral-7B-Instruct-v0.3", params_b=7.25),
    )
}

# Placeholder memory model until M1 adds KV-cache sizing: weights plus 15% activations and
# fragmentation, plus 2 GB of runtime overhead.
_ACTIVATION_OVERHEAD = 0.15
_RUNTIME_OVERHEAD_GB = 2.0


def weights_gb(model: ServableModel, quantization: Quantization) -> float:
    return model.params_b * BYTES_PER_PARAM[quantization]


def required_mem_gb(model: ServableModel, quantization: Quantization) -> float:
    return weights_gb(model, quantization) * (1 + _ACTIVATION_OVERHEAD) + _RUNTIME_OVERHEAD_GB


def fits(model: ServableModel, gpu: GPU, quantization: Quantization) -> bool:
    return required_mem_gb(model, quantization) <= gpu.mem_gb
