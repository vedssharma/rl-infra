"""Static catalogs: GPUs, list prices, and servable models.

Frozen and versioned so results stay reproducible. Modal prices are copied from
`~/infra-agent/src/gpu_agent/pricing.py` (captured 2026-11-04). GPU performance numbers are
approximate dense spec-sheet values. They feed the performance model in M1, and calibration
against real runs (M3) may replace them.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

CATALOG_VERSION = "2026-12-11.m1"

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
    """Enough architecture to size weights and the KV cache. Numbers from each model's config.json."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str
    params_b: float
    layers: int
    kv_heads: int
    head_dim: int


MODELS: dict[str, ServableModel] = {
    m.id: m
    for m in (
        ServableModel(id="Qwen/Qwen2.5-0.5B-Instruct", params_b=0.49, layers=24, kv_heads=2, head_dim=64),
        ServableModel(id="Qwen/Qwen2.5-1.5B-Instruct", params_b=1.54, layers=28, kv_heads=2, head_dim=128),
        ServableModel(id="Qwen/Qwen2.5-7B-Instruct", params_b=7.62, layers=28, kv_heads=4, head_dim=128),
        ServableModel(id="Qwen/Qwen2.5-14B-Instruct", params_b=14.7, layers=48, kv_heads=8, head_dim=128),
        ServableModel(id="Qwen/Qwen2.5-32B-Instruct", params_b=32.5, layers=64, kv_heads=8, head_dim=128),
        ServableModel(id="Qwen/Qwen2.5-72B-Instruct", params_b=72.7, layers=80, kv_heads=8, head_dim=128),
        ServableModel(id="meta-llama/Llama-3.1-8B-Instruct", params_b=8.03, layers=32, kv_heads=8, head_dim=128),
        ServableModel(id="meta-llama/Llama-3.1-70B-Instruct", params_b=70.6, layers=80, kv_heads=8, head_dim=128),
        ServableModel(id="mistralai/Mistral-7B-Instruct-v0.3", params_b=7.25, layers=32, kv_heads=8, head_dim=128),
    )
}


DATASETS: dict[str, int] = {
    # Simulated fine-tuning datasets: name -> training tokens per epoch.
    "support-tickets": 25_000_000,
    "medical-qa": 50_000_000,
    "code-review-comments": 100_000_000,
    "legal-clauses": 200_000_000,
    "multilingual-chat": 400_000_000,
}


def weights_gb(model: ServableModel, quantization: Quantization) -> float:
    return model.params_b * BYTES_PER_PARAM[quantization]


def kv_gb_per_token(model: ServableModel) -> float:
    """K and V, every layer, bf16. The KV cache stays bf16 whatever the weight quantization."""
    return 2 * model.layers * model.kv_heads * model.head_dim * 2 / 1e9


# Daytona-like sandbox list prices, per hour (approximate public per-second rates x 3600; M3
# checks them). A stopped sandbox keeps billing for its disk.
DAYTONA_USD_PER_VCPU_HOUR = 0.0504
DAYTONA_USD_PER_GIB_RAM_HOUR = 0.0162
DAYTONA_USD_PER_GIB_DISK_HOUR = 0.000108
