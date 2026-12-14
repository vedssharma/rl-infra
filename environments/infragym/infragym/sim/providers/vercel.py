"""A Vercel-like provider: front-end projects with a live deployment and environment variables.

Deploys take 30-90 s to build. Environment variables set with `set_env` only reach the live
deployment on the next `redeploy` (as on Vercel). Idle projects cost nothing here; they are still
resources the agent must remove when a task says to clean up. The `fullstack` family (M2) wires a
project's env var to a Modal endpoint.
"""

from __future__ import annotations

import re
from typing import Any

from infragym.sim.world import CloudError, Resource, ResourceStatus, Transition, VercelProjectConfig, World

_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]{0,99}$")
"""Vercel's rule for project names: lowercase, up to 100 characters of letters, digits, '.', '_', '-'."""


def _label(project: str) -> str:
    return re.sub(r"[^a-z0-9-]", "-", project)


_ENV_KEY = re.compile(r"^[A-Z_][A-Z0-9_]{0,63}$")
_API_LATENCY = (0.5, 1.5)
_BUILD_S = (30.0, 90.0)
FRAMEWORKS = ("nextjs", "static", "python")
_STATUS = {
    ResourceStatus.DEPLOYING: "building",
    ResourceStatus.RUNNING: "ready",
    ResourceStatus.FAILED: "error",
    ResourceStatus.TERMINATED: "removed",
}


def view(r: Resource) -> dict[str, Any]:
    c = r.config
    assert isinstance(c, VercelProjectConfig)
    return {
        "id": r.id,
        "project": r.name,
        "status": _STATUS.get(r.status, r.status.value),
        "framework": c.framework,
        "url": r.endpoint,
        "env_keys_live": sorted(c.env),
        "env_keys_pending_redeploy": sorted(k for k in c.pending_env if c.pending_env[k] != c.env.get(k)),
    }


def _schedule_build(world: World, r: Resource) -> None:
    done = world.now_s + world.uniform("vercel/build", *_BUILD_S)
    r.transitions = [Transition(at_s=done, to=ResourceStatus.RUNNING, log=f"deployment ready at {r.endpoint}")]


def _check_env(env: dict[str, str]) -> None:
    for key, value in env.items():
        if not _ENV_KEY.match(key):
            raise CloudError("invalid_argument", f"env var name {key!r} must match [A-Z_][A-Z0-9_]*")
        if len(value) > 4096:
            raise CloudError("invalid_argument", f"env var {key} is longer than 4096 characters")


def deploy_project(
    world: World, *, project: str, framework: str = "nextjs", env: dict[str, str] | None = None
) -> dict[str, Any]:
    env = dict(env or {})
    # Values are not logged: they may be secrets.
    with world.action(
        "vercel.deploy_project",
        {"project": project, "framework": framework, "env_keys": sorted(env)},
        _API_LATENCY,
        faultable=True,
    ) as event:
        if not _NAME.match(project):
            raise CloudError(
                "invalid_argument",
                "project names must be lowercase, up to 100 characters of letters, digits, '.', '_' or '-'",
            )
        if world.name_taken("vercel", project):
            raise CloudError("already_exists", f"project {project!r} exists; use redeploy")
        if framework not in FRAMEWORKS:
            raise CloudError("invalid_argument", f"framework must be one of {', '.join(FRAMEWORKS)}")
        _check_env(env)
        slug = world.token("vercel/slug", 6)
        r = Resource(
            id=world.new_id("prj"),
            provider="vercel",
            name=project,
            status=ResourceStatus.DEPLOYING,
            config=VercelProjectConfig(framework=framework, env=env, pending_env=dict(env)),
            created_at_s=world.now_s,
            endpoint=f"https://{_label(project)}-{slug}.vercel.app",
            logs=[f"[t={world.now_s:.0f}s] building {framework} project"],
        )
        _schedule_build(world, r)
        world.add(r)
        event.resource_ids.append(r.id)
        return {"ok": True, **view(r)}


def add_preexisting_project(world: World, *, project: str, framework: str, env: dict[str, str]) -> Resource:
    """Create a project that is already live when the episode starts (no API call, no event)."""
    return world.add(
        Resource(
            id=world.new_id("prj"),
            provider="vercel",
            name=project,
            status=ResourceStatus.RUNNING,
            config=VercelProjectConfig(framework=framework, env=dict(env), pending_env=dict(env)),
            created_at_s=world.now_s,
            ready_at_s=world.now_s,
            endpoint=f"https://{_label(project)}-{world.token('vercel/slug', 6)}.vercel.app",
            preexisting=True,
            logs=[f"[t={world.now_s:.0f}s] live (deployed before this task)"],
        )
    )


def set_env(world: World, *, project: str, key: str, value: str) -> dict[str, Any]:
    with world.action("vercel.set_env", {"project": project, "key": key}, _API_LATENCY, faultable=True) as event:
        r = world.find(project, "vercel")
        event.resource_ids.append(r.id)
        c = r.config
        assert isinstance(c, VercelProjectConfig)
        _check_env({key: value})
        r.config = c.model_copy(update={"pending_env": {**c.pending_env, key: value}})
        return {"ok": True, **view(r), "note": "takes effect on the next redeploy"}


def redeploy(world: World, *, project: str) -> dict[str, Any]:
    with world.action("vercel.redeploy", {"project": project}, _API_LATENCY, faultable=True) as event:
        r = world.find(project, "vercel")
        event.resource_ids.append(r.id)
        c = r.config
        assert isinstance(c, VercelProjectConfig)
        world.set_status(r, ResourceStatus.DEPLOYING, "redeploying")
        r.config = c.model_copy(update={"env": dict(c.pending_env)})
        _schedule_build(world, r)
        return {"ok": True, **view(r)}


def get_project(world: World, *, project: str) -> dict[str, Any]:
    with world.action("vercel.get_project", {"project": project}, _API_LATENCY) as event:
        r = world.find(project, "vercel")
        event.resource_ids.append(r.id)
        return {"ok": True, **view(r)}


def list_projects(world: World) -> dict[str, Any]:
    with world.action("vercel.list_projects", {}, _API_LATENCY):
        projects = [view(r) for r in world.resources.values() if r.provider == "vercel"]
        return {"ok": True, "projects": sorted(projects, key=lambda p: p["id"])}


def remove_project(world: World, *, project: str) -> dict[str, Any]:
    with world.action("vercel.remove_project", {"project": project}, _API_LATENCY) as event:
        r = world.find(project, "vercel")
        event.resource_ids.append(r.id)
        if r.status is ResourceStatus.TERMINATED:
            raise CloudError("failed_precondition", "project is already removed")
        world.set_status(r, ResourceStatus.TERMINATED, "removed")
        return {"ok": True, **view(r)}
