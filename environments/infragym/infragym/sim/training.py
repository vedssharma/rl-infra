"""An analytic model of fine-tuning jobs: memory per GPU, throughput, checkpoints and progress.

Throughput is model FLOPs utilization times peak bf16 FLOPs over FLOPs per token: 6N for full
fine-tuning, 4N for LoRA (forward plus activation gradients, no weight gradients for the base),
and 4N with a dequantization overhead for QLoRA. Multi-GPU jobs lose 10% per doubling. Memory:
full fine-tuning holds bf16 weights, fp32 master weights and Adam state (16 bytes/param), sharded
across GPUs; LoRA holds bf16 weights on every GPU; QLoRA 4-bit weights. Activations (with
gradient checkpointing) add a few GB.

Checkpoints pause training for `checkpoint_s` every `checkpoint_every_minutes` of training. An
interrupted job keeps the progress of its last completed checkpoint, which a new job can resume.
"""

from __future__ import annotations

import math

from infragym.sim.catalog import GPU, ServableModel
from infragym.sim.perf import usable_mem_gb
from infragym.sim.world import FinetuneMethod, ModalFinetuneConfig

METHODS: tuple[FinetuneMethod, ...] = ("lora", "qlora", "full")
GPU_COUNTS = (1, 2, 4, 8)
EFF_TRAIN_FLOPS = 0.35
QLORA_SLOWDOWN = 1.3
MULTI_GPU_EFF_PER_DOUBLING = 0.9
CHECKPOINT_WRITE_GB_PER_S = 1.0
LORA_STATE_FRACTION = 0.02
"""Adapter weights plus their optimizer state, relative to the base weights."""


def activation_gb(model: ServableModel) -> float:
    return 3.0 + 0.1 * model.params_b


def mem_per_gpu_gb(model: ServableModel, method: FinetuneMethod, gpu_count: int) -> float:
    if method == "full":
        return 16 * model.params_b / gpu_count + activation_gb(model)
    weights = model.params_b * (2.0 if method == "lora" else 0.55)
    return weights + 2 * model.params_b * LORA_STATE_FRACTION + activation_gb(model)


def fits(model: ServableModel, gpu: GPU, method: FinetuneMethod, gpu_count: int) -> bool:
    return mem_per_gpu_gb(model, method, gpu_count) <= usable_mem_gb(gpu)


def tokens_per_s(model: ServableModel, gpu: GPU, method: FinetuneMethod, gpu_count: int) -> float:
    flops_per_token = (6 if method == "full" else 4) * model.params_b * 1e9
    if method == "qlora":
        flops_per_token *= QLORA_SLOWDOWN
    scaling = gpu_count * MULTI_GPU_EFF_PER_DOUBLING ** math.log2(gpu_count)
    return EFF_TRAIN_FLOPS * gpu.bf16_tflops * 1e12 * scaling / flops_per_token


def checkpoint_s(model: ServableModel, method: FinetuneMethod) -> float:
    state_gb = 14 * model.params_b if method == "full" else 2 * model.params_b * LORA_STATE_FRACTION
    return 5.0 + state_gb / CHECKPOINT_WRITE_GB_PER_S


def wall_s(compute_s: float, every_minutes: int, ckpt_s: float) -> float:
    """Wall time to do `compute_s` of training, checkpointing every `every_minutes` (none after the end)."""
    if every_minutes <= 0 or compute_s <= 0:
        return max(compute_s, 0.0)
    chunk = every_minutes * 60
    return compute_s + (math.ceil(compute_s / chunk) - 1) * ckpt_s


def _done(c: ModalFinetuneConfig, at_s: float) -> tuple[float, int]:
    """(training seconds done, checkpoints completed) at `at_s` in this job."""
    if c.train_start_s is None or at_s <= c.train_start_s:
        return 0.0, 0
    wall = at_s - c.train_start_s
    if c.checkpoint_every_minutes <= 0:
        return wall, 0
    chunk = c.checkpoint_every_minutes * 60
    cycle = chunk + c.checkpoint_s
    saved = int(wall // cycle)
    return saved * chunk + min(wall - saved * cycle, chunk), saved


def progress(c: ModalFinetuneConfig, at_s: float) -> float:
    done, _ = _done(c, at_s)
    return min(1.0, c.start_progress + done / c.compute_total_s)


def saved_progress(c: ModalFinetuneConfig, at_s: float) -> float:
    """Progress of the last completed checkpoint (what a resumed job starts from)."""
    if c.outcome == "succeeded":
        return 1.0
    _, saved = _done(c, at_s)
    return min(1.0, c.start_progress + saved * c.checkpoint_every_minutes * 60 / c.compute_total_s)
