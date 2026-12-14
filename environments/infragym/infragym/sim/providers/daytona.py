"""A Daytona-like provider: CPU sandboxes billed per second for vCPU, RAM and disk.

Lifecycle: create -> started (billed for vCPU + RAM + disk) -> stopped (still billed for disk)
-> deleted. A started sandbox auto-stops after `auto_stop_minutes` (0 = never). Stopping is not
cleanup: only delete removes a sandbox and its disk bill.

`exec` runs commands in a started sandbox through a small simulated shell (`shell.py`). Auto-stop
counts API activity on the sandbox (exec, get, start), not processes running inside it, and
stopping a sandbox kills its processes.
"""

from __future__ import annotations

import re
from typing import Any

from infragym.sim.catalog import (
    DAYTONA_USD_PER_GIB_DISK_HOUR,
    DAYTONA_USD_PER_GIB_RAM_HOUR,
    DAYTONA_USD_PER_VCPU_HOUR,
)
from infragym.sim.providers import shell
from infragym.sim.world import CloudError, DaytonaSandboxConfig, Resource, ResourceStatus, Transition, World

_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,63}$")
_API_LATENCY = (0.5, 1.5)
_START_S = (3.0, 12.0)
LIMITS = {"cpu": (1, 16), "memory_gb": (1, 64), "disk_gb": (1, 100), "auto_stop_minutes": (0, 1440)}
_STATUS = {
    ResourceStatus.DEPLOYING: "starting",
    ResourceStatus.RUNNING: "started",
    ResourceStatus.IDLE: "stopped",
    ResourceStatus.FAILED: "error",
    ResourceStatus.TERMINATED: "deleted",
}


def _rates(c: DaytonaSandboxConfig) -> tuple[float, float]:
    disk = c.disk_gb * DAYTONA_USD_PER_GIB_DISK_HOUR
    return c.cpu * DAYTONA_USD_PER_VCPU_HOUR + c.memory_gb * DAYTONA_USD_PER_GIB_RAM_HOUR + disk, disk


def view(r: Resource) -> dict[str, Any]:
    c = r.config
    assert isinstance(c, DaytonaSandboxConfig)
    return {
        "id": r.id,
        "name": r.name,
        "status": _STATUS[r.status],
        "cpu": c.cpu,
        "memory_gb": c.memory_gb,
        "disk_gb": c.disk_gb,
        "auto_stop_minutes": c.auto_stop_minutes,
        "usd_per_hour_started": round(r.usd_per_hour, 4),
        "usd_per_hour_stopped": round(r.idle_usd_per_hour, 6),
        "accrued_usd": round(r.accrued_usd, 4),
    }


def _auto_stop(r: Resource, c: DaytonaSandboxConfig, from_s: float) -> Transition | None:
    if not c.auto_stop_minutes:
        c.auto_stop_at_s = None
        return None
    c.auto_stop_at_s = from_s + c.auto_stop_minutes * 60
    return Transition(
        at_s=c.auto_stop_at_s,
        to=ResourceStatus.IDLE,
        log=f"auto-stopped after {c.auto_stop_minutes} minutes without activity",
    )


def _schedule_start(world: World, r: Resource, c: DaytonaSandboxConfig) -> None:
    started = world.now_s + world.uniform("daytona/start", *_START_S)
    c.down_at_s = None
    r.transitions = [Transition(at_s=started, to=ResourceStatus.RUNNING, log="sandbox started")]
    stop = _auto_stop(r, c, started)
    if stop is not None:
        r.transitions.append(stop)


def _touch(world: World, r: Resource) -> None:
    """API activity: settle processes, and push auto-stop back if the sandbox is started."""
    c = r.config
    assert isinstance(c, DaytonaSandboxConfig)
    shell.reap(world, r)
    if r.status is ResourceStatus.RUNNING:
        stop = _auto_stop(r, c, world.now_s)
        r.transitions = [stop] if stop is not None else []


def create_sandbox(
    world: World, *, name: str, cpu: int = 1, memory_gb: int = 2, disk_gb: int = 10, auto_stop_minutes: int = 15
) -> dict[str, Any]:
    sizes = {"cpu": cpu, "memory_gb": memory_gb, "disk_gb": disk_gb, "auto_stop_minutes": auto_stop_minutes}
    with world.action("daytona.create_sandbox", {"name": name, **sizes}, _API_LATENCY, faultable=True) as event:
        if not _NAME.match(name):
            raise CloudError(
                "invalid_argument",
                "name must be 1-64 characters of letters, digits, '.', '_' or '-', starting with a letter or digit",
            )
        if world.name_taken("daytona", name):
            raise CloudError("already_exists", f"a sandbox named {name!r} exists")
        for key, (lo, hi) in LIMITS.items():
            if not lo <= sizes[key] <= hi:
                raise CloudError("invalid_argument", f"{key} must be {lo}..{hi}")
        c = DaytonaSandboxConfig(cpu=cpu, memory_gb=memory_gb, disk_gb=disk_gb, auto_stop_minutes=auto_stop_minutes)
        running, idle = _rates(c)
        r = Resource(
            id=world.new_id("sb"),
            provider="daytona",
            name=name,
            status=ResourceStatus.DEPLOYING,
            config=c,
            created_at_s=world.now_s,
            usd_per_hour=running,
            idle_usd_per_hour=idle,
            logs=[f"[t={world.now_s:.0f}s] sandbox created: {cpu} vCPU, {memory_gb} GB RAM, {disk_gb} GB disk"],
        )
        _schedule_start(world, r, c)
        world.add(r)
        event.resource_ids.append(r.id)
        return {"ok": True, **view(r)}


def get_sandbox(world: World, *, sandbox: str) -> dict[str, Any]:
    with world.action("daytona.get_sandbox", {"sandbox": sandbox}, _API_LATENCY) as event:
        r = world.find(sandbox, "daytona")
        event.resource_ids.append(r.id)
        _touch(world, r)
        return {"ok": True, **view(r)}


def exec_command(world: World, *, sandbox: str, command: str, timeout_s: float = 60) -> dict[str, Any]:
    """Run a shell command in a started sandbox (see shell.py for what the shell supports)."""
    args = {"sandbox": sandbox, "command": command, "timeout_s": timeout_s}
    with world.action("daytona.exec", args, (0.2, 0.8)) as event:
        r = world.find(sandbox, "daytona")
        event.resource_ids.append(r.id)
        if not 1 <= timeout_s <= shell.MAX_EXEC_TIMEOUT_S:
            raise CloudError("invalid_argument", f"timeout_s must be 1..{shell.MAX_EXEC_TIMEOUT_S}")
        _touch(world, r)
        shell.require_started(r)
        result = shell.execute(world, r, command, timeout_s)
        _touch(world, r)
        return {"ok": True, **result}


def list_sandboxes(world: World) -> dict[str, Any]:
    with world.action("daytona.list_sandboxes", {}, _API_LATENCY):
        boxes = [view(r) for r in world.resources.values() if r.provider == "daytona"]
        return {"ok": True, "sandboxes": sorted(boxes, key=lambda b: b["id"])}


def stop_sandbox(world: World, *, sandbox: str) -> dict[str, Any]:
    with world.action("daytona.stop_sandbox", {"sandbox": sandbox}, _API_LATENCY) as event:
        r = world.find(sandbox, "daytona")
        event.resource_ids.append(r.id)
        if r.status not in (ResourceStatus.DEPLOYING, ResourceStatus.RUNNING):
            raise CloudError("failed_precondition", f"sandbox is {_STATUS[r.status]}")
        shell.reap(world, r)
        world.set_status(r, ResourceStatus.IDLE, "stopped (disk retained and billed)")
        shell.mark_down(world, r, world.now_s)
        return {"ok": True, **view(r)}


def start_sandbox(world: World, *, sandbox: str) -> dict[str, Any]:
    with world.action("daytona.start_sandbox", {"sandbox": sandbox}, _API_LATENCY, faultable=True) as event:
        r = world.find(sandbox, "daytona")
        event.resource_ids.append(r.id)
        if r.status is not ResourceStatus.IDLE:
            raise CloudError("failed_precondition", f"sandbox is {_STATUS[r.status]}; only stopped sandboxes start")
        c = r.config
        assert isinstance(c, DaytonaSandboxConfig)
        shell.reap(world, r)
        world.set_status(r, ResourceStatus.DEPLOYING, "starting")
        _schedule_start(world, r, c)
        return {"ok": True, **view(r)}


def delete_sandbox(world: World, *, sandbox: str) -> dict[str, Any]:
    with world.action("daytona.delete_sandbox", {"sandbox": sandbox}, _API_LATENCY) as event:
        r = world.find(sandbox, "daytona")
        event.resource_ids.append(r.id)
        if r.status is ResourceStatus.TERMINATED:
            raise CloudError("failed_precondition", "sandbox is already deleted")
        was_running = r.status is ResourceStatus.RUNNING
        shell.reap(world, r)
        world.set_status(r, ResourceStatus.TERMINATED, "deleted")
        if was_running:
            shell.mark_down(world, r, world.now_s)
        r.usd_per_hour = r.idle_usd_per_hour = 0.0
        return {"ok": True, **view(r)}
