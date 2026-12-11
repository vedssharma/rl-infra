"""Shared pieces for task families: fault levels, and the moves gold solutions are built from.

Gold solutions behave like a careful operator: they retry transient API errors, and when an
image build fails they stop the failed app and deploy again under a new name.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

from infragym.sim import perf, rng
from infragym.sim.providers import cloud, modal
from infragym.sim.world import TRANSIENT_ERRORS, CloudError, Faults, Resource, ResourceStatus, World

API_ERROR_RATES = (0.0, 0.0, 0.05, 0.15)
BUILD_FAILURE_RATES = (0.0, 0.0, 0.0, 0.3)
MAX_RETRIES = 50
MAX_REDEPLOYS = 8


def pick[T](seq: Sequence[T], u: float) -> T:
    return seq[min(int(u * len(seq)), len(seq) - 1)]


def between(bounds: tuple[float, float], u: float) -> float:
    return bounds[0] + (bounds[1] - bounds[0]) * u


def uniforms(seed: int, attempt: int) -> Callable[[str], float]:
    """Named uniform draws for one generation attempt: u("budget"), u("model"), ..."""

    def u(name: str) -> float:
        return rng.unit(seed, f"gen/{name}", attempt)

    return u


def faults(u_api: float, u_build: float, *, builds: bool) -> Faults:
    """A task's fault levels. Build failures only for families without a hard deadline."""
    return Faults(
        api_error_rate=pick(API_ERROR_RATES, u_api),
        build_failure_rate=pick(BUILD_FAILURE_RATES, u_build) if builds else 0.0,
    )


def call(fn: Callable[..., dict[str, Any]], world: World, **kwargs: Any) -> dict[str, Any]:
    """Call a provider function, retrying transient errors."""
    for _ in range(MAX_RETRIES):
        try:
            return fn(world, **kwargs)
        except CloudError as e:
            if e.code not in TRANSIENT_ERRORS:
                raise
    raise RuntimeError(f"{fn.__name__} kept failing")


def wait_while(world: World, r: Resource, status: ResourceStatus, step_s: float = 60) -> None:
    while r.status is status:
        cloud.wait(world, seconds=step_s)


def deploy_serving(world: World, name: str, cfg: perf.ServingConfig) -> Resource:
    """Deploy and wait until running, recovering from failed builds."""
    for attempt in range(MAX_REDEPLOYS):
        app = call(
            modal.deploy,
            world,
            app_name=name if attempt == 0 else f"{name}-{attempt + 1}",
            model=cfg.model,
            gpu=cfg.gpu,
            quantization=cfg.quantization,
            min_containers=cfg.min_containers,
            max_containers=cfg.max_containers,
            concurrency=cfg.concurrency,
        )
        r = world.resources[app["id"]]
        wait_while(world, r, ResourceStatus.DEPLOYING)
        if r.status is ResourceStatus.RUNNING:
            return r
        modal.stop(world, app=r.id)
    raise RuntimeError("deploy kept failing")
