"""Fine-tuning jobs on the Modal-like provider (`modal_run_finetune`).

A job builds its training image (cached afterwards), starts `gpu_count` GPUs, loads the base
model, then trains. It ends at the first of: training done (succeeded), the job's timeout
(counted from container start, default 60 minutes, at most 24 hours), or a preemption (seeded,
at the task's `faults.preemption_rate_per_hour`). An interrupted job keeps its last completed
checkpoint; `resume_from` starts a new job from it. Without checkpoints there is nothing to keep.
"""

from __future__ import annotations

import math
from typing import Any

from infragym.sim import training
from infragym.sim.catalog import DATASETS, GPUS, MODELS
from infragym.sim.providers import modal
from infragym.sim.world import (
    CloudError,
    FinetuneMethod,
    ModalFinetuneConfig,
    Resource,
    ResourceStatus,
    Transition,
    World,
)

DEFAULT_TIMEOUT_MINUTES = 60
MAX_TIMEOUT_MINUTES = 24 * 60
MAX_EPOCHS = 10
MAX_CHECKPOINT_MINUTES = 240
OOM_AFTER_LOAD_FRACTION = 0.5


def _base_quant(method: FinetuneMethod):
    return "int4" if method == "qlora" else "bf16"


def load_s_bounds(model: str, method: FinetuneMethod) -> tuple[float, float]:
    return modal.load_s_bounds(model, _base_quant(method))


def list_datasets(world: World) -> dict[str, Any]:
    with world.action("modal.list_datasets", {}, (0.2, 0.6)):
        return {
            "ok": True,
            "datasets": [{"name": k, "tokens_per_epoch": v} for k, v in DATASETS.items()],
        }


def _parent(world: World, ref: str, model: str, dataset: str, method: str, epochs: int) -> tuple[str, float]:
    p = world.find(ref, "modal")
    c = p.config
    if not isinstance(c, ModalFinetuneConfig):
        raise CloudError("invalid_argument", f"{ref} is not a fine-tuning job")
    if p.status is not ResourceStatus.TERMINATED or c.outcome == "succeeded":
        raise CloudError("failed_precondition", f"{ref} has not been interrupted; only stopped or failed jobs resume")
    if (c.model, c.dataset, c.method, c.epochs) != (model, dataset, method, epochs):
        raise CloudError("invalid_argument", "a resumed job needs the same model, dataset, method and epochs")
    saved = training.saved_progress(c, c.ended_at_s if c.ended_at_s is not None else world.now_s)
    if saved <= 0:
        raise CloudError("failed_precondition", f"{ref} saved no checkpoint; start a new job instead")
    return p.id, saved


def run_finetune(
    world: World,
    *,
    job_name: str,
    model: str,
    dataset: str,
    gpu: str,
    method: str = "lora",
    epochs: int = 1,
    gpu_count: int = 1,
    checkpoint_every_minutes: int = 0,
    timeout_minutes: int = DEFAULT_TIMEOUT_MINUTES,
    resume_from: str | None = None,
) -> dict[str, Any]:
    args = {
        "job_name": job_name,
        "model": model,
        "dataset": dataset,
        "gpu": gpu,
        "method": method,
        "epochs": epochs,
        "gpu_count": gpu_count,
        "checkpoint_every_minutes": checkpoint_every_minutes,
        "timeout_minutes": timeout_minutes,
        "resume_from": resume_from,
    }
    with world.action("modal.run_finetune", args, modal._API_LATENCY, faultable=True) as event:
        gpu_key, _ = modal._check_common(world, job_name, model, gpu, "bf16")
        if dataset not in DATASETS:
            raise CloudError("invalid_argument", f"unknown dataset {dataset!r}; see modal_list_datasets")
        if method not in training.METHODS:
            raise CloudError("invalid_argument", f"method must be one of {', '.join(training.METHODS)}")
        if gpu_count not in training.GPU_COUNTS:
            raise CloudError("invalid_argument", "gpu_count must be 1, 2, 4 or 8")
        if not 1 <= epochs <= MAX_EPOCHS:
            raise CloudError("invalid_argument", f"epochs must be 1..{MAX_EPOCHS}")
        if not 0 <= checkpoint_every_minutes <= MAX_CHECKPOINT_MINUTES:
            raise CloudError("invalid_argument", f"checkpoint_every_minutes must be 0..{MAX_CHECKPOINT_MINUTES}")
        if not 1 <= timeout_minutes <= MAX_TIMEOUT_MINUTES:
            raise CloudError("invalid_argument", f"timeout_minutes must be 1..{MAX_TIMEOUT_MINUTES}")
        meth: FinetuneMethod = method  # type: ignore[assignment]
        parent_id, start = _parent(world, resume_from, model, dataset, meth, epochs) if resume_from else (None, 0.0)

        m, g = MODELS[model], GPUS[gpu_key]
        image = f"finetune:{meth}"
        lines = []
        if image in world.built_images:
            build_s = 0.0
        else:
            build_s = world.uniform("modal/build", *modal.BUILD_S)
            world.built_images.append(image)
            lines.append(f"[t={world.now_s:.0f}s] building image {image}")
        container_s = world.now_s + build_s
        load_s = world.uniform("modal/finetune-load", *load_s_bounds(model, meth))
        compute_total = DATASETS[dataset] * epochs / training.tokens_per_s(m, g, meth, gpu_count)
        ckpt_s = training.checkpoint_s(m, meth)
        config = ModalFinetuneConfig(
            model=model,
            dataset=dataset,
            method=meth,
            gpu=gpu_key,
            gpu_count=gpu_count,
            epochs=epochs,
            checkpoint_every_minutes=checkpoint_every_minutes,
            timeout_minutes=timeout_minutes,
            resume_from=parent_id,
            start_progress=start,
            compute_total_s=compute_total,
            checkpoint_s=ckpt_s,
        )
        started = Transition(
            at_s=container_s,
            to=ResourceStatus.RUNNING,
            log=f"{gpu_count}x {gpu_key} started; loading {model}",
        )
        timeout_at = container_s + timeout_minutes * 60
        if not training.fits(m, g, meth, gpu_count):
            need = training.mem_per_gpu_gb(m, meth, gpu_count)
            end, outcome = container_s + load_s * OOM_AFTER_LOAD_FRACTION, "oom"
            log = f"CUDA out of memory: needs about {need:.0f} GB per GPU, {gpu_key} has {g.mem_gb:.0f} GB"
        else:
            train_start = container_s + load_s
            config.train_start_s = train_start
            finish = train_start + training.wall_s((1 - start) * compute_total, checkpoint_every_minutes, ckpt_s)
            rate = world.faults.preemption_rate_per_hour
            preempt = math.inf
            if rate > 0:
                preempt = container_s - math.log(1 - world.draw("faults/preempt")) / rate * 3600
            end = min(finish, timeout_at, preempt)
            if end == finish:
                outcome, log = "succeeded", "training finished; adapter and weights saved"
            elif end == timeout_at:
                outcome, log = "timeout", f"function timed out after {timeout_minutes} min; container killed"
            else:
                outcome, log = "preempted", "container preempted by the provider; job interrupted"
        config.ended_at_s, config.outcome = end, outcome  # type: ignore[assignment]
        done = Transition(at_s=end, to=ResourceStatus.TERMINATED, log=log, succeeded=outcome == "succeeded")
        r = world.add(
            Resource(
                id=world.new_id("ft"),
                provider="modal",
                name=job_name,
                status=ResourceStatus.DEPLOYING,
                config=config,
                created_at_s=world.now_s,
                usd_per_hour=gpu_count * g.modal_usd_per_hour,
                transitions=[started, done] if end > container_s else [done],
                logs=[
                    f"[t={world.now_s:.0f}s] fine-tuning job accepted"
                    + (f", resuming {parent_id} from {100 * start:.1f}%" if parent_id else ""),
                    *lines,
                ],
            )
        )
        event.resource_ids.append(r.id)
        return {"ok": True, **modal.view(r, world.now_s)}
