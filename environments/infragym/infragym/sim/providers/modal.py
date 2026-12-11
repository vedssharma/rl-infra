"""A Modal-like provider: GPU inference apps with per-second billing.

It mimics Modal's concepts (an app with a GPU type, min/max containers and per-container
concurrency, an HTTPS endpoint, scale-to-zero), not its SDK. Every function takes a World,
mutates it inside `world.action(...)`, and returns a JSON-able dict. Errors are CloudError.

Timing for a deploy, all on the simulated clock:
  API call (1-3 s) -> image build (120-300 s, skipped when the same model and quantization was
  built before) -> weight load (weights_gb / 1.5 GB/s + 15-45 s start-up) -> RUNNING.
A model that does not fit in GPU memory fails at load time with an OOM message. The app then
stays FAILED, not billed, until the agent stops it.
"""

from __future__ import annotations

import re
from typing import Any, cast

from infragym.sim.catalog import (
    BYTES_PER_PARAM,
    GPUS,
    MODELS,
    Quantization,
    fits,
    normalize_gpu,
    required_mem_gb,
    weights_gb,
)
from infragym.sim.world import CloudError, ModalAppConfig, Resource, ResourceStatus, World

_NAME = re.compile(r"^[a-z0-9][a-z0-9-]{0,39}$")
_API_LATENCY = (1.0, 3.0)
_BUILD_S = (120.0, 300.0)
_STARTUP_S = (15.0, 45.0)
_LOAD_GB_PER_S = 1.5
MAX_CONTAINERS_LIMIT = 16
MAX_CONCURRENCY = 256


def _app_view(r: Resource) -> dict[str, Any]:
    c = r.config
    return {
        "app_id": r.id,
        "name": r.name,
        "status": r.status.value,
        "model": c.model,
        "gpu": c.gpu,
        "quantization": c.quantization,
        "min_containers": c.min_containers,
        "max_containers": c.max_containers,
        "concurrency": c.concurrency,
        "endpoint": r.endpoint,
        "usd_per_hour": round(r.usd_per_hour, 4),
        "accrued_usd": round(r.accrued_usd, 4),
    }


def _modal_app(world: World, ref: str) -> Resource:
    r = world.find(ref)
    if r.provider != "modal":
        raise CloudError("not_found", f"{ref!r} is not a Modal app")
    return r


def _check_scaling(min_containers: int, max_containers: int, concurrency: int) -> None:
    if not 0 <= min_containers <= max_containers:
        raise CloudError("invalid_argument", "need 0 <= min_containers <= max_containers")
    if not 1 <= max_containers <= MAX_CONTAINERS_LIMIT:
        raise CloudError("invalid_argument", f"max_containers must be 1..{MAX_CONTAINERS_LIMIT}")
    if not 1 <= concurrency <= MAX_CONCURRENCY:
        raise CloudError("invalid_argument", f"concurrency must be 1..{MAX_CONCURRENCY}")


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
    with world.action("modal.deploy", args, _API_LATENCY) as event:
        if not _NAME.match(app_name):
            raise CloudError("invalid_argument", "app_name must be 1-40 chars of a-z, 0-9 and '-'")
        if any(r.name == app_name for r in world.live_resources()):
            raise CloudError("already_exists", f"a live app named {app_name!r} exists; scale it or stop it first")
        if model not in MODELS:
            raise CloudError("invalid_argument", f"unknown model {model!r}; known: {', '.join(MODELS)}")
        gpu_key = normalize_gpu(gpu)
        if gpu_key is None:
            raise CloudError("invalid_argument", f"unknown GPU {gpu!r}; known: {', '.join(GPUS)}")
        if quantization not in BYTES_PER_PARAM:
            raise CloudError("invalid_argument", f"quantization must be one of {', '.join(BYTES_PER_PARAM)}")
        g, m = GPUS[gpu_key], MODELS[model]
        if quantization == "fp8" and not g.fp8:
            raise CloudError("invalid_argument", f"{gpu_key} has no fp8 support")
        _check_scaling(min_containers, max_containers, concurrency)
        if gpu_key in world.unavailable_gpus:
            raise CloudError("capacity_unavailable", f"no {gpu_key} capacity available right now; try another GPU type")

        quant = cast(Quantization, quantization)  # checked against BYTES_PER_PARAM above
        image = f"{model}@{quant}"
        build_s = 0.0 if image in world.built_images else world.uniform("modal/build", *_BUILD_S)
        if image not in world.built_images:
            world.built_images.append(image)
        load_s = weights_gb(m, quant) / _LOAD_GB_PER_S + world.uniform("modal/startup", *_STARTUP_S)
        fail_reason = None
        if not fits(m, g, quant):
            need = required_mem_gb(m, quant)
            fail_reason = (
                f"CUDA out of memory loading {model} ({quant}): needs ~{need:.1f} GB, {gpu_key} has {g.mem_gb:.0f} GB"
            )
            load_s = min(load_s, 20.0)

        app_id = world.new_id("ap")
        r = Resource(
            id=app_id,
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
            ready_at_s=world.now_s + build_s + load_s,
            fail_reason=fail_reason,
            endpoint=f"https://{world.workspace}--{app_name}.modal.run",
            usd_per_hour=min_containers * g.modal_usd_per_hour,
        )
        r.logs.append(f"[t={world.now_s:.0f}s] deploy accepted: {model} ({quant}) on {gpu_key}")
        if build_s:
            r.logs.append(f"[t={world.now_s:.0f}s] building image {image}")
        else:
            r.logs.append(f"[t={world.now_s:.0f}s] image {image} cached")
        world.resources[app_id] = r
        event.resource_ids.append(app_id)
        return {"ok": True, **_app_view(r)}


def get_app(world: World, *, app: str) -> dict[str, Any]:
    with world.action("modal.get_app", {"app": app}, (0.5, 1.5)) as event:
        r = _modal_app(world, app)
        event.resource_ids.append(r.id)
        return {"ok": True, **_app_view(r)}


def list_apps(world: World) -> dict[str, Any]:
    with world.action("modal.list_apps", {}, (0.5, 1.5)):
        apps = [_app_view(r) for r in world.resources.values() if r.provider == "modal"]
        return {"ok": True, "apps": sorted(apps, key=lambda a: a["app_id"])}


def scale(
    world: World,
    *,
    app: str,
    min_containers: int | None = None,
    max_containers: int | None = None,
    concurrency: int | None = None,
) -> dict[str, Any]:
    args = {"app": app, "min_containers": min_containers, "max_containers": max_containers, "concurrency": concurrency}
    with world.action("modal.scale", args, _API_LATENCY) as event:
        r = _modal_app(world, app)
        event.resource_ids.append(r.id)
        if r.status not in (ResourceStatus.DEPLOYING, ResourceStatus.RUNNING):
            raise CloudError("failed_precondition", f"app is {r.status.value}; only deploying or running apps scale")
        c = r.config
        new_min = c.min_containers if min_containers is None else min_containers
        new_max = c.max_containers if max_containers is None else max_containers
        new_conc = c.concurrency if concurrency is None else concurrency
        _check_scaling(new_min, new_max, new_conc)
        world.settle(r)
        r.config = c.model_copy(update={"min_containers": new_min, "max_containers": new_max, "concurrency": new_conc})
        r.usd_per_hour = new_min * GPUS[c.gpu].modal_usd_per_hour
        r.logs.append(f"[t={world.now_s:.0f}s] scaled: min={new_min} max={new_max} concurrency={new_conc}")
        return {"ok": True, **_app_view(r)}


def stop_app(world: World, *, app: str) -> dict[str, Any]:
    with world.action("modal.stop_app", {"app": app}, _API_LATENCY) as event:
        r = _modal_app(world, app)
        event.resource_ids.append(r.id)
        if r.status is ResourceStatus.STOPPED:
            raise CloudError("failed_precondition", "app is already stopped")
        world.settle(r)
        r.status = ResourceStatus.STOPPED
        r.stopped_at_s = world.now_s
        r.usd_per_hour = 0.0
        r.logs.append(f"[t={world.now_s:.0f}s] stopped")
        return {"ok": True, **_app_view(r)}


def logs(world: World, *, app: str, tail: int = 20) -> dict[str, Any]:
    with world.action("modal.logs", {"app": app, "tail": tail}, (0.5, 1.5)) as event:
        r = _modal_app(world, app)
        event.resource_ids.append(r.id)
        return {"ok": True, "app_id": r.id, "lines": r.logs[-max(1, min(tail, 200)) :]}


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
            "fp8": g.fp8,
            "usd_per_hour_per_container": g.modal_usd_per_hour,
            "usd_for_hours": round(g.modal_usd_per_hour * hours, 4),
        }
