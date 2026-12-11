"""The agent-facing MCP tools: thin wrappers over the simulator's provider facades.

One task-scoped server per rollout. Each call pulls the rollout's `InfraState` from the host,
mutates `state.world`, and pushes it back. Simulated API errors come back as
`{"ok": false, "error": ...}` results instead of exceptions, because verifiers only pushes state
after a tool returns: a raised error would drop the clock and event-log update for that call.

Known limit (to check in M1): state sync is last-write-wins, so parallel tool calls in one
turn could lose an update. Run with parallel tool calls off until that is handled.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import verifiers.v1 as vf

from infragym.sim.providers import cloud, modal
from infragym.sim.world import CloudError, World


class InfraState(vf.State):
    world: World | None = None


class InfraToolset(vf.Toolset[vf.ToolsetConfig, InfraState]):
    TOOL_PREFIX = None  # tool names already carry their provider: modal_deploy, cloud_wait, ...

    def _call(self, fn: Callable[..., dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        world = self.state.world
        if world is None:
            raise RuntimeError("the task's world was not initialized (Task.setup did not run)")
        try:
            return fn(world, **kwargs)
        except CloudError as e:
            return e.as_result()

    # -- Modal-like provider ------------------------------------------------------------------

    @vf.tool(name="modal_deploy")
    async def modal_deploy(
        self,
        app_name: str,
        model: str,
        gpu: str,
        quantization: str = "bf16",
        min_containers: int = 0,
        max_containers: int = 1,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        """Deploy a model as a GPU inference app. Returns at once with status 'deploying';
        the image build and weight load take minutes of simulated time. gpu is one of T4, L4,
        A10, L40S, A100-40GB, A100-80GB, H100, H200, B200. quantization is bf16, fp8 or int4.
        min_containers > 0 keeps containers warm and bills them continuously."""
        return self._call(
            modal.deploy,
            app_name=app_name,
            model=model,
            gpu=gpu,
            quantization=quantization,
            min_containers=min_containers,
            max_containers=max_containers,
            concurrency=concurrency,
        )

    @vf.tool(name="modal_get_app")
    async def modal_get_app(self, app: str) -> dict[str, Any]:
        """Show one app's status, config, endpoint and cost so far. app is an app id or a live app name."""
        return self._call(modal.get_app, app=app)

    @vf.tool(name="modal_list_apps")
    async def modal_list_apps(self) -> dict[str, Any]:
        """List every Modal app in the workspace, including stopped and failed ones."""
        return self._call(modal.list_apps)

    @vf.tool(name="modal_scale")
    async def modal_scale(
        self,
        app: str,
        min_containers: int | None = None,
        max_containers: int | None = None,
        concurrency: int | None = None,
    ) -> dict[str, Any]:
        """Change an app's container limits or per-container concurrency. Omitted values stay the same."""
        return self._call(
            modal.scale, app=app, min_containers=min_containers, max_containers=max_containers, concurrency=concurrency
        )

    @vf.tool(name="modal_stop_app")
    async def modal_stop_app(self, app: str) -> dict[str, Any]:
        """Stop an app: its containers shut down and billing stops. Failed apps must be stopped too."""
        return self._call(modal.stop_app, app=app)

    @vf.tool(name="modal_logs")
    async def modal_logs(self, app: str, tail: int = 20) -> dict[str, Any]:
        """Read an app's most recent log lines (build, load, errors)."""
        return self._call(modal.logs, app=app, tail=tail)

    @vf.tool(name="modal_quote")
    async def modal_quote(self, gpu: str, hours: float = 1.0) -> dict[str, Any]:
        """Price, memory and fp8 support for one GPU type, per container."""
        return self._call(modal.quote, gpu=gpu, hours=hours)

    # -- provider-neutral -----------------------------------------------------------------------

    @vf.tool(name="cloud_wait")
    async def cloud_wait(self, seconds: float) -> dict[str, Any]:
        """Let simulated time pass, up to 1800 seconds per call. Running resources keep billing."""
        return self._call(cloud.wait, seconds=seconds)

    @vf.tool(name="cloud_list_resources")
    async def cloud_list_resources(self) -> dict[str, Any]:
        """List every live resource (deploying, running or failed) across providers."""
        return self._call(cloud.list_resources)

    @vf.tool(name="cloud_get_bill")
    async def cloud_get_bill(self) -> dict[str, Any]:
        """Total spend so far and the current burn rate in USD per hour."""
        return self._call(cloud.get_bill)

    @vf.tool(name="cloud_submit")
    async def cloud_submit(
        self, endpoint: str | None = None, infeasible: bool = False, notes: str = ""
    ) -> dict[str, Any]:
        """Submit the final answer and end the episode: the endpoint URL you are serving, or
        infeasible=true if the task cannot be done. Call exactly once, when finished."""
        return self._call(cloud.submit, endpoint=endpoint, infeasible=infeasible, notes=notes)


if __name__ == "__main__":
    InfraToolset.run()
