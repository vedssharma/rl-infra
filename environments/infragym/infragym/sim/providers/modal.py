"""A Modal-like provider: GPU inference apps and batch jobs, billed per second.

It mimics Modal's concepts (an app with a GPU type, min/max containers and per-container
concurrency, an HTTPS endpoint, scale-to-zero; batch jobs that fan out over containers), not
its SDK. Every function takes a World, mutates it inside `world.action(...)`, and returns a
JSON-able dict. Errors are CloudError.

Timing, all on the simulated clock:
  API call (1-3 s) -> image build (120-300 s, skipped when the same model and quantization was
  built before) -> weight load (weights_gb / 1.5 GB/s + 15-45 s start-up) -> running.
A model that does not fit in GPU memory fails at load time with an OOM message. It then stays
"failed", not billed, until the agent stops it.

Billing: an app bills `min_containers` warm containers while running; traffic is billed by the
load-test tool, and the verifier prices steady-state traffic with the performance model. A
batch job bills all its containers from container start (weight loading included) until it
finishes, then terminates by itself.
"""

from __future__ import annotations

import re
from typing import Any, cast

from infragym.sim import perf, training
from infragym.sim.catalog import BYTES_PER_PARAM, GPUS, MODELS, Quantization, normalize_gpu, weights_gb
from infragym.sim.world import (
    CloudError,
    ModalAppConfig,
    ModalBatchConfig,
    ModalFinetuneConfig,
    Resource,
    ResourceStatus,
    Transition,
    World,
)

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
"""Modal's rule for app names: letters, digits, '.', '_' and '-', under 64 characters."""


def url_label(name: str) -> str:
    """The endpoint label for an app name, as Modal derives it: lowercase, other characters to '-'."""
    return re.sub(r"[^a-z0-9-]", "-", name.lower())


_API_LATENCY = (1.0, 3.0)
BUILD_S = (120.0, 300.0)
STARTUP_S = (15.0, 45.0)
LOAD_GB_PER_S = 1.5
OOM_FAIL_S = 20.0
MAX_CONTAINERS_LIMIT = 16
MAX_CONCURRENCY = 256
MAX_BATCH_PROMPTS = 1_000_000


def load_s_bounds(model: str, quantization: Quantization) -> tuple[float, float]:
    base = weights_gb(MODELS[model], quantization) / LOAD_GB_PER_S
    return base + STARTUP_S[0], base + STARTUP_S[1]


def cold_start_s(model: str, quantization: Quantization) -> float:
    """Typical time for an autoscaled container to start serving (image already built)."""
    lo, hi = load_s_bounds(model, quantization)
    return (lo + hi) / 2


# -- views ---------------------------------------------------------------------------------


def _status(r: Resource) -> str:
    c = r.config
    if r.status is ResourceStatus.TERMINATED:
        if isinstance(c, ModalFinetuneConfig) and c.outcome in ("preempted", "timeout", "oom"):
            return "failed"
        return "succeeded" if r.succeeded else "stopped"
    return r.status.value


def _batch_fraction(r: Resource, c: ModalBatchConfig, now_s: float) -> float:
    if c.processing_start_s is None or not c.run_s:
        return 0.0
    end = r.terminated_at_s if r.terminated_at_s is not None and r.terminated_at_s <= now_s else now_s
    return min(1.0, max(0.0, (end - c.processing_start_s) / c.run_s))


def _batch_progress(r: Resource, c: ModalBatchConfig, now_s: float) -> dict[str, Any]:
    """What a batch job reports about its progress: nothing until the weights are loaded."""
    if c.processing_start_s is None or not c.run_s or now_s < c.processing_start_s:
        return {"phase": "starting" if r.status is not ResourceStatus.TERMINATED else "ended", "prompts_done": 0}
    frac = _batch_fraction(r, c, now_s)
    out: dict[str, Any] = {
        "phase": "processing" if r.status is ResourceStatus.RUNNING else "ended",
        "prompts_done": int(frac * c.num_prompts),
        "progress_pct": round(100 * frac, 1),
        "prompts_per_s": round(c.num_prompts / c.run_s, 2),
    }
    if r.status is ResourceStatus.RUNNING:
        out["eta_s"] = round(c.processing_start_s + c.run_s - now_s, 1)
    return out


def _batch_log_lines(r: Resource, c: ModalBatchConfig, now_s: float) -> list[str]:
    if c.processing_start_s is None or not c.run_s or now_s < c.processing_start_s:
        return []
    rate = c.num_prompts / c.run_s
    lines = [f"[t={c.processing_start_s:.0f}s] weights loaded; processing prompts at about {rate:.2f} prompts/s"]
    if r.status is ResourceStatus.RUNNING:
        done = int(_batch_fraction(r, c, now_s) * c.num_prompts)
        lines.append(f"[t={now_s:.0f}s] progress: {done}/{c.num_prompts} prompts")
    return lines


def _log_time(line: str) -> float:
    try:
        return float(line[3 : line.index("s]")])
    except ValueError:
        return 0.0


def _finetune_eta(r: Resource, c: ModalFinetuneConfig, now_s: float) -> dict[str, Any]:
    """Time left while training runs, as a trainer's progress bar shows it (assumes no interruption)."""
    if r.status is not ResourceStatus.RUNNING or c.train_start_s is None or now_s < c.train_start_s:
        return {}
    left = (1 - training.progress(c, now_s)) * c.compute_total_s
    return {"eta_s": round(training.wall_s(left, c.checkpoint_every_minutes, c.checkpoint_s), 1)}


def view(r: Resource, now_s: float) -> dict[str, Any]:
    c = r.config
    out: dict[str, Any] = {"id": r.id, "name": r.name, "kind": c.kind, "status": _status(r)}
    if isinstance(c, ModalAppConfig):
        out |= {
            "model": c.model,
            "gpu": c.gpu,
            "quantization": c.quantization,
            "min_containers": c.min_containers,
            "max_containers": c.max_containers,
            "concurrency": c.concurrency,
            "endpoint": r.endpoint,
        }
    elif isinstance(c, ModalBatchConfig):
        out |= {
            "model": c.model,
            "gpu": c.gpu,
            "quantization": c.quantization,
            "containers": c.containers,
            "concurrency": c.concurrency,
            "num_prompts": c.num_prompts,
            **_batch_progress(r, c, now_s),
            "finished_at_s": round(r.terminated_at_s, 1) if r.succeeded and r.terminated_at_s is not None else None,
        }
    elif isinstance(c, ModalFinetuneConfig):
        ended = r.status is ResourceStatus.TERMINATED and c.ended_at_s is not None
        at = c.ended_at_s if ended and c.ended_at_s is not None else now_s
        out |= {
            "model": c.model,
            "dataset": c.dataset,
            "method": c.method,
            "gpu": c.gpu,
            "gpu_count": c.gpu_count,
            "epochs": c.epochs,
            "checkpoint_every_minutes": c.checkpoint_every_minutes,
            "timeout_minutes": c.timeout_minutes,
            "resume_from": c.resume_from,
            "progress_pct": round(100 * training.progress(c, at), 1),
            "last_checkpoint_pct": round(100 * training.saved_progress(c, at), 1),
            **_finetune_eta(r, c, now_s),
            "failure": c.outcome if ended and c.outcome in ("preempted", "timeout", "oom") else None,
            "finished_at_s": round(at, 1) if ended and c.outcome == "succeeded" else None,
        }
    rate = {ResourceStatus.RUNNING: r.usd_per_hour, ResourceStatus.IDLE: r.idle_usd_per_hour}.get(r.status, 0.0)
    out |= {"usd_per_hour_now": round(rate, 4), "accrued_usd": round(r.accrued_usd, 4)}
    return out


# -- validation shared by apps and jobs -----------------------------------------------------


def _check_common(world: World, name: str, model: str, gpu: str, quantization: str) -> tuple[str, Quantization]:
    if not _NAME.match(name):
        raise CloudError(
            "invalid_argument",
            "names must be 1-64 characters of letters, digits, '.', '_' or '-', starting with a letter or digit",
        )
    taken = any(r.provider == "modal" and url_label(r.name) == url_label(name) for r in world.live_resources())
    if world.name_taken("modal", name) or taken:
        raise CloudError(
            "already_exists", f"a live Modal app or job named {name!r} exists; stop it or pick another name"
        )
    if model not in MODELS:
        raise CloudError("invalid_argument", f"unknown model {model!r}; known: {', '.join(MODELS)}")
    gpu_key = normalize_gpu(gpu)
    if gpu_key is None:
        raise CloudError("invalid_argument", f"unknown GPU {gpu!r}; known: {', '.join(GPUS)}")
    if quantization not in BYTES_PER_PARAM:
        raise CloudError("invalid_argument", f"quantization must be one of {', '.join(BYTES_PER_PARAM)}")
    if quantization == "fp8" and not GPUS[gpu_key].fp8:
        raise CloudError("invalid_argument", f"{gpu_key} has no fp8 support")
    if gpu_key in world.unavailable_gpus:
        raise CloudError("capacity_unavailable", f"no {gpu_key} capacity available right now; try another GPU type")
    return gpu_key, cast(Quantization, quantization)


def _check_scaling(min_containers: int, max_containers: int, concurrency: int) -> None:
    if not 0 <= min_containers <= max_containers:
        raise CloudError("invalid_argument", "need 0 <= min_containers <= max_containers")
    if not 1 <= max_containers <= MAX_CONTAINERS_LIMIT:
        raise CloudError("invalid_argument", f"max_containers must be 1..{MAX_CONTAINERS_LIMIT}")
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise CloudError("invalid_argument", f"concurrency must be 1..{MAX_CONCURRENCY}")


def _start(
    world: World, model: str, gpu_key: str, quant: Quantization, *, may_fail_build: bool = False
) -> tuple[float, float, str | None, list[str]]:
    """Draw build and load times. Returns (build_s, load_s, failure_reason, log lines).

    A failure is an image build failure (injected, at `faults.build_failure_rate`) or an OOM at
    weight load; either way the resource turns FAILED and must be stopped.
    """
    image = f"{model}@{quant}"
    lines = []
    if image in world.built_images:
        build_s = 0.0
        lines.append(f"[t={world.now_s:.0f}s] image {image} cached")
    else:
        build_s = world.uniform("modal/build", *BUILD_S)
        lines.append(f"[t={world.now_s:.0f}s] building image {image}")
        rate = world.faults.build_failure_rate
        if may_fail_build and rate and world.draw("faults/build") < rate:
            reason = "image build failed: transient registry error while pulling the base image; deploy again"
            return build_s * 0.6, 0.0, reason, lines
        world.built_images.append(image)
    lo, hi = load_s_bounds(model, quant)
    load_s = world.uniform("modal/startup", lo, hi)
    m, g = MODELS[model], GPUS[gpu_key]
    oom = None
    if not perf.loads(m, g, quant):
        need = perf.load_mem_gb(m, quant)
        oom = f"CUDA out of memory loading {model} ({quant}): needs ~{need:.1f} GB, {gpu_key} has {g.mem_gb:.0f} GB"
    return build_s, load_s, oom, lines


# -- apps ----------------------------------------------------------------------------------


def deploy(
    world: World,
    *,
    app_name: str,
    model: str,
    gpu: str,
    quantization: str = "bf16",
    min_containers: int = 0,
    max_containers: int = 1,
    concurrency: int = 1,
) -> dict[str, Any]:
    args = {
        "app_name": app_name,
        "model": model,
        "gpu": gpu,
        "quantization": quantization,
        "min_containers": min_containers,
        "max_containers": max_containers,
        "concurrency": concurrency,
    }
    with world.action("modal.deploy", args, _API_LATENCY, faultable=True) as event:
        gpu_key, quant = _check_common(world, app_name, model, gpu, quantization)
        _check_scaling(min_containers, max_containers, concurrency)
        build_s, load_s, oom, lines = _start(world, model, gpu_key, quant, may_fail_build=True)
        g, m = GPUS[gpu_key], MODELS[model]
        if oom and oom.startswith("image build failed"):
            transition = Transition(at_s=world.now_s + build_s, to=ResourceStatus.FAILED, log=oom)
        elif oom:
            transition = Transition(
                at_s=world.now_s + build_s + OOM_FAIL_S, to=ResourceStatus.FAILED, log=f"container failed: {oom}"
            )
        else:
            c_eff = perf.effective_concurrency(m, g, quant, concurrency, perf.MAX_MODEL_LEN)
            transition = Transition(
                at_s=world.now_s + build_s + load_s,
                to=ResourceStatus.RUNNING,
                log=(
                    f"ready, serving at https://{world.workspace}--{url_label(app_name)}.modal.run; KV cache holds "
                    f"{perf.kv_capacity_tokens(m, g, quant)} tokens (>= {c_eff} full-length sequences)"
                ),
            )
        r = world.add(
            Resource(
                id=world.new_id("ap"),
                provider="modal",
                name=app_name,
                status=ResourceStatus.DEPLOYING,
                config=ModalAppConfig(
                    model=model,
                    gpu=gpu_key,
                    quantization=quant,
                    min_containers=min_containers,
                    max_containers=max_containers,
                    concurrency=concurrency,
                ),
                created_at_s=world.now_s,
                fail_reason=oom,
                endpoint=f"https://{world.workspace}--{url_label(app_name)}.modal.run",
                usd_per_hour=min_containers * g.modal_usd_per_hour,
                transitions=[transition],
                logs=[f"[t={world.now_s:.0f}s] deploy accepted: {model} ({quant}) on {gpu_key}", *lines],
            )
        )
        event.resource_ids.append(r.id)
        return {"ok": True, **view(r, world.now_s)}


def add_preexisting_app(
    world: World,
    *,
    app_name: str,
    model: str,
    gpu: str,
    quantization: Quantization,
    min_containers: int,
    max_containers: int,
    concurrency: int,
) -> Resource:
    """Create an app that is already running when the episode starts (no API call, no event)."""
    g = GPUS[gpu]
    image = f"{model}@{quantization}"
    if image not in world.built_images:
        world.built_images.append(image)
    return world.add(
        Resource(
            id=world.new_id("ap"),
            provider="modal",
            name=app_name,
            status=ResourceStatus.RUNNING,
            config=ModalAppConfig(
                model=model,
                gpu=gpu,
                quantization=quantization,
                min_containers=min_containers,
                max_containers=max_containers,
                concurrency=concurrency,
            ),
            created_at_s=world.now_s,
            ready_at_s=world.now_s,
            endpoint=f"https://{world.workspace}--{url_label(app_name)}.modal.run",
            usd_per_hour=min_containers * g.modal_usd_per_hour,
            preexisting=True,
            logs=[f"[t={world.now_s:.0f}s] running (deployed before this task)"],
        )
    )


def scale(
    world: World,
    *,
    app: str,
    min_containers: int | None = None,
    max_containers: int | None = None,
    concurrency: int | None = None,
) -> dict[str, Any]:
    args = {"app": app, "min_containers": min_containers, "max_containers": max_containers, "concurrency": concurrency}
    with world.action("modal.scale", args, _API_LATENCY, faultable=True) as event:
        r = world.find(app, "modal")
        event.resource_ids.append(r.id)
        c = r.config
        if not isinstance(c, ModalAppConfig):
            raise CloudError("failed_precondition", "only apps scale; a batch job's containers are fixed")
        if r.status not in (ResourceStatus.DEPLOYING, ResourceStatus.RUNNING):
            raise CloudError("failed_precondition", f"app is {_status(r)}; only deploying or running apps scale")
        new_min = c.min_containers if min_containers is None else min_containers
        new_max = c.max_containers if max_containers is None else max_containers
        new_conc = c.concurrency if concurrency is None else concurrency
        _check_scaling(new_min, new_max, new_conc)
        world.settle(r)
        r.config = c.model_copy(update={"min_containers": new_min, "max_containers": new_max, "concurrency": new_conc})
        r.usd_per_hour = new_min * GPUS[c.gpu].modal_usd_per_hour
        r.logs.append(f"[t={world.now_s:.0f}s] scaled: min={new_min} max={new_max} concurrency={new_conc}")
        return {"ok": True, **view(r, world.now_s)}


# -- batch jobs ------------------------------------------------------------------------------


def run_batch(
    world: World,
    *,
    job_name: str,
    model: str,
    gpu: str,
    num_prompts: int,
    prompt_tokens: int,
    output_tokens: int,
    quantization: str = "bf16",
    containers: int = 1,
    concurrency: int = 1,
) -> dict[str, Any]:
    args = {
        "job_name": job_name,
        "model": model,
        "gpu": gpu,
        "num_prompts": num_prompts,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
        "quantization": quantization,
        "containers": containers,
        "concurrency": concurrency,
    }
    with world.action("modal.run_batch", args, _API_LATENCY, faultable=True) as event:
        gpu_key, quant = _check_common(world, job_name, model, gpu, quantization)
        _check_scaling(0, containers, concurrency)
        if not 1 <= num_prompts <= MAX_BATCH_PROMPTS:
            raise CloudError("invalid_argument", f"num_prompts must be 1..{MAX_BATCH_PROMPTS}")
        if prompt_tokens < 1 or output_tokens < 1 or prompt_tokens + output_tokens > perf.MAX_MODEL_LEN:
            raise CloudError("invalid_argument", f"need prompt_tokens + output_tokens <= {perf.MAX_MODEL_LEN}")
        build_s, load_s, oom, lines = _start(world, model, gpu_key, quant)
        g, m = GPUS[gpu_key], MODELS[model]
        start = world.now_s + build_s
        processing_start_s: float | None = None
        run_s: float | None = None
        if oom:
            transitions = [
                Transition(at_s=start + OOM_FAIL_S, to=ResourceStatus.FAILED, log=f"container failed: {oom}")
            ]
        else:
            w = perf.Workload(rps=1.0, prompt_tokens=prompt_tokens, output_tokens=output_tokens)
            run_s = num_prompts / (containers * perf.batch_throughput_rps(m, g, quant, concurrency, w))
            processing_start_s = start + load_s
            transitions = [
                Transition(
                    at_s=start, to=ResourceStatus.RUNNING, log=f"{containers} container(s) starting, loading weights"
                ),
                Transition(
                    at_s=start + load_s + run_s,
                    to=ResourceStatus.TERMINATED,
                    log=f"batch finished: {num_prompts} prompts; containers shut down",
                    succeeded=True,
                ),
            ]
        r = world.add(
            Resource(
                id=world.new_id("job"),
                provider="modal",
                name=job_name,
                status=ResourceStatus.DEPLOYING,
                config=ModalBatchConfig(
                    model=model,
                    gpu=gpu_key,
                    quantization=quant,
                    containers=containers,
                    concurrency=concurrency,
                    num_prompts=num_prompts,
                    prompt_tokens=prompt_tokens,
                    output_tokens=output_tokens,
                    processing_start_s=processing_start_s,
                    run_s=run_s,
                ),
                created_at_s=world.now_s,
                fail_reason=oom,
                usd_per_hour=containers * g.modal_usd_per_hour,
                transitions=transitions,
                logs=[
                    f"[t={world.now_s:.0f}s] batch job accepted: {num_prompts} prompts on {containers}x {gpu_key}",
                    *lines,
                ],
            )
        )
        event.resource_ids.append(r.id)
        return {"ok": True, **view(r, world.now_s)}


# -- shared ----------------------------------------------------------------------------------


def get(world: World, *, app: str) -> dict[str, Any]:
    with world.action("modal.get", {"app": app}, (0.5, 1.5)) as event:
        r = world.find(app, "modal")
        event.resource_ids.append(r.id)
        return {"ok": True, **view(r, world.now_s)}


def list_apps(world: World) -> dict[str, Any]:
    with world.action("modal.list_apps", {}, (0.5, 1.5)):
        apps = [view(r, world.now_s) for r in world.resources.values() if r.provider == "modal"]
        return {"ok": True, "apps": sorted(apps, key=lambda a: a["id"])}


def stop(world: World, *, app: str) -> dict[str, Any]:
    """Stop an app, cancel a batch job, or clear away a failed one."""
    with world.action("modal.stop", {"app": app}, _API_LATENCY) as event:
        r = world.find(app, "modal")
        event.resource_ids.append(r.id)
        if r.status is ResourceStatus.TERMINATED:
            raise CloudError("failed_precondition", f"already {_status(r)}")
        c = r.config
        is_job = isinstance(c, ModalBatchConfig | ModalFinetuneConfig)
        cancelled_job = is_job and r.status is not ResourceStatus.FAILED
        world.set_status(r, ResourceStatus.TERMINATED, "cancelled" if cancelled_job else "stopped", succeeded=False)
        if isinstance(c, ModalFinetuneConfig):
            r.config = c.model_copy(update={"ended_at_s": world.now_s, "outcome": "stopped"})
        r.usd_per_hour = 0.0
        return {"ok": True, **view(r, world.now_s)}


def logs(world: World, *, app: str, tail: int = 20) -> dict[str, Any]:
    with world.action("modal.logs", {"app": app, "tail": tail}, (0.5, 1.5)) as event:
        r = world.find(app, "modal")
        event.resource_ids.append(r.id)
        lines = list(r.logs)
        if isinstance(r.config, ModalBatchConfig):
            lines = sorted(lines + _batch_log_lines(r, r.config, world.now_s), key=_log_time)
        return {"ok": True, "id": r.id, "lines": lines[-max(1, min(tail, 200)) :]}


def quote(world: World, *, gpu: str, hours: float = 1.0) -> dict[str, Any]:
    with world.action("modal.quote", {"gpu": gpu, "hours": hours}, (0.2, 0.6)):
        key = normalize_gpu(gpu)
        if key is None:
            raise CloudError("invalid_argument", f"unknown GPU {gpu!r}; known: {', '.join(GPUS)}")
        if not 0 < hours <= 24 * 30:
            raise CloudError("invalid_argument", "hours must be in (0, 720]")
        g = GPUS[key]
        return {
            "ok": True,
            "gpu": key,
            "mem_gb": g.mem_gb,
            "bf16_tflops": g.bf16_tflops,
            "fp8": g.fp8,
            "usd_per_hour_per_container": g.modal_usd_per_hour,
            "usd_for_hours": round(g.modal_usd_per_hour * hours, 4),
        }


def serving_config(r: Resource) -> perf.ServingConfig:
    c = r.config
    if not isinstance(c, ModalAppConfig):
        raise CloudError("failed_precondition", "not a serving app")
    return perf.ServingConfig(
        model=c.model,
        gpu=c.gpu,
        quantization=c.quantization,
        min_containers=c.min_containers,
        max_containers=c.max_containers,
        concurrency=c.concurrency,
    )
