"""Provider-neutral tools: wait, list everything, read the bill, load-test, submit."""

from __future__ import annotations

import math
from typing import Any

from infragym.sim import perf
from infragym.sim.providers import modal
from infragym.sim.world import MAX_WAIT_S, CloudError, ModalAppConfig, ResourceStatus, Submission, World

LOAD_TEST_DURATION_S = (30.0, 600.0)
MAX_LOAD_TEST_RPS = 500.0
# Measurement noise on a load test's latency percentiles: a few percent, more for short tests.
NOISE_FLOOR = 0.04
NOISE_PER_SQRT_REQUEST = 0.6


def wait(world: World, *, seconds: float) -> dict[str, Any]:
    """Let simulated time pass (deployments finish, jobs run, costs accrue)."""
    with world.action("cloud.wait", {"seconds": seconds}, (0.0, 0.0)):
        if not 0 < seconds <= MAX_WAIT_S:
            raise CloudError("invalid_argument", f"seconds must be in (0, {MAX_WAIT_S:.0f}]")
        world.advance(seconds)
        return {"ok": True, "now_s": round(world.now_s, 1)}


def list_resources(world: World) -> dict[str, Any]:
    with world.action("cloud.list_resources", {}, (0.5, 1.5)):
        return {
            "ok": True,
            "now_s": round(world.now_s, 1),
            "resources": [
                {
                    "id": r.id,
                    "provider": r.provider,
                    "kind": r.config.kind,
                    "name": r.name,
                    "status": r.status.value,
                    "preexisting": r.preexisting,
                }
                for r in world.live_resources()
            ],
        }


def get_bill(world: World) -> dict[str, Any]:
    with world.action("cloud.get_bill", {}, (0.2, 0.6)):
        return {
            "ok": True,
            "now_s": round(world.now_s, 1),
            "spend_usd": round(world.spend_usd, 4),
            "burn_usd_per_hour": round(world.burn_usd_per_hour, 4),
            "by_resource": {r.id: round(r.accrued_usd, 4) for r in world.resources.values() if r.accrued_usd > 0},
        }


def load_test(
    world: World,
    *,
    endpoint: str,
    rps: float,
    duration_s: float = 120.0,
    prompt_tokens: int = 512,
    output_tokens: int = 128,
) -> dict[str, Any]:
    """Drive steady Poisson traffic at a serving endpoint and report latency percentiles.

    Takes `duration_s` of simulated time. The autoscaler runs as many containers as the traffic
    needs, and they bill for the length of the test.
    """
    args = {
        "endpoint": endpoint,
        "rps": rps,
        "duration_s": duration_s,
        "prompt_tokens": prompt_tokens,
        "output_tokens": output_tokens,
    }
    with world.action("cloud.load_test", args, (1.0, 2.0)) as event:
        if not 0 < rps <= MAX_LOAD_TEST_RPS:
            raise CloudError("invalid_argument", f"rps must be in (0, {MAX_LOAD_TEST_RPS:.0f}]")
        if not LOAD_TEST_DURATION_S[0] <= duration_s <= LOAD_TEST_DURATION_S[1]:
            raise CloudError("invalid_argument", "duration_s must be 30..600")
        if prompt_tokens < 1 or output_tokens < 1 or prompt_tokens + output_tokens > perf.MAX_MODEL_LEN:
            raise CloudError("invalid_argument", f"need prompt_tokens + output_tokens <= {perf.MAX_MODEL_LEN}")
        r = next((x for x in world.live_resources() if x.endpoint == endpoint), None)
        if r is None or not isinstance(r.config, ModalAppConfig):
            raise CloudError("not_found", f"no live serving app at {endpoint}")
        event.resource_ids.append(r.id)
        if r.status is not ResourceStatus.RUNNING:
            raise CloudError("unavailable", f"the app at {endpoint} is {r.status.value}, not running")

        est = perf.estimate(
            modal.serving_config(r), perf.Workload(rps=rps, prompt_tokens=prompt_tokens, output_tokens=output_tokens)
        )
        # Bill the containers the traffic needs for the length of the test.
        world.settle(r)
        warm_rate = r.usd_per_hour
        r.usd_per_hour = max(warm_rate, est.usd_per_hour)
        spend_before = r.accrued_usd
        world.advance(duration_s)
        world.settle(r)
        r.usd_per_hour = warm_rate
        test_cost = r.accrued_usd - spend_before

        requests = rps * duration_s
        sigma = NOISE_FLOOR + NOISE_PER_SQRT_REQUEST / math.sqrt(requests)
        noise = math.exp(sigma * world.normal("loadtest"))
        timeout_ms = perf.REQUEST_TIMEOUT_S * 1000

        def ms(seconds: float) -> float:
            return round(min(seconds * noise * 1000, timeout_ms), 1)

        r.logs.append(
            f"[t={world.now_s:.0f}s] load test: {rps:g} rps for {duration_s:g}s on {est.containers} container(s)"
        )
        return {
            "ok": True,
            "requests": int(requests),
            "containers": est.containers,
            "p50_ms": ms(est.p50_s),
            "p95_ms": ms(est.p95_s),
            "p99_ms": ms(est.p99_s),
            "error_rate": round(est.error_rate, 4),
            "achieved_rps": round(est.throughput_rps, 3),
            "steady_state_usd_per_hour": round(est.usd_per_hour, 4),
            "test_cost_usd": round(test_cost, 4),
        }


def submit(
    world: World,
    *,
    endpoint: str | None = None,
    job_id: str | None = None,
    infeasible: bool = False,
    notes: str = "",
) -> dict[str, Any]:
    """End the episode with a final answer. Allowed once."""
    args = {"endpoint": endpoint, "job_id": job_id, "infeasible": infeasible, "notes": notes}
    with world.action("cloud.submit", args, (0.0, 0.0)):
        if sum((endpoint is not None, job_id is not None, infeasible)) != 1:
            raise CloudError("invalid_argument", "give exactly one of: endpoint, job_id, or infeasible=true")
        world.submission = Submission(
            endpoint=endpoint, job_id=job_id, infeasible=infeasible, notes=notes[:2000], t_s=world.now_s
        )
        return {"ok": True, "submitted": True}
