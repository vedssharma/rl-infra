"""Provider-neutral tools: wait, list everything, read the bill, submit the final answer."""

from __future__ import annotations

from typing import Any

from infragym.sim.world import MAX_WAIT_S, CloudError, Submission, World


def wait(world: World, *, seconds: float) -> dict[str, Any]:
    """Let simulated time pass (deployments finish, costs accrue)."""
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
                    "usd_per_hour": round(r.usd_per_hour, 4),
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


def submit(world: World, *, endpoint: str | None = None, infeasible: bool = False, notes: str = "") -> dict[str, Any]:
    """End the episode with a final answer. Allowed once."""
    args = {"endpoint": endpoint, "infeasible": infeasible, "notes": notes}
    with world.action("cloud.submit", args, (0.0, 0.0)):
        if infeasible == (endpoint is not None):
            raise CloudError("invalid_argument", "give exactly one of: endpoint, or infeasible=true")
        world.submission = Submission(endpoint=endpoint, infeasible=infeasible, notes=notes[:2000], t_s=world.now_s)
        return {"ok": True, "submitted": True}
