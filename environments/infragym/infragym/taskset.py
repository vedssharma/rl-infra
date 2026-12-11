"""The verifiers v1 taskset: one task per generated spec, scored from the final World."""

from __future__ import annotations

from typing import Any, cast

import verifiers.v1 as vf
from pydantic import Field

from infragym import scoring
from infragym.sim.world import World
from infragym.tasks import smoke
from infragym.tasks.schema import InfraTaskSpec, Split
from infragym.tools import InfraState, InfraToolset

SYSTEM_PROMPT = """You are an infrastructure engineer operating a cloud workspace through tools.
Tool calls act on a simulated cloud: each call takes simulated time, and running resources cost
money every second. Deployments are asynchronous: check status with modal_get_app, and use
cloud_wait to let time pass. Read error messages and adapt. Clean up anything you no longer
need. When you are done, call cloud_submit exactly once with your final answer."""


def _world(trace: vf.Trace) -> World | None:
    # verifiers types trace.state as the base State; tasks declare InfraState, so it is one.
    return cast(InfraState, trace.state).world


class InfraTaskData(vf.TaskData):
    spec: InfraTaskSpec


class InfraTaskConfig(vf.TaskConfig):
    tools: vf.ToolsetConfig = vf.ToolsetConfig()


class InfraTask(vf.Task[InfraTaskData, InfraState, InfraTaskConfig]):
    @classmethod
    def toolsets(cls, config: InfraTaskConfig) -> list[vf.Toolset[Any, Any]]:
        return [InfraToolset(config.tools)]

    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        cast(InfraState, trace.state).world = self.data.spec.build_world()

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Model-free check: the scripted gold solution succeeds on a fresh world."""
        world = self.data.spec.build_world()
        smoke.gold(self.data.spec, world)
        return scoring.check(self.data.spec, world).success

    @vf.stop
    async def submitted(self, trace: vf.Trace) -> bool:
        world = _world(trace)
        return world is not None and world.submission is not None

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        # trace.state is not serialized, so keep the final world on the trace for replay and analysis.
        world = _world(trace)
        if world is not None:
            trace.info["world"] = world.model_dump(mode="json")
            trace.info["world_fingerprint"] = world.fingerprint()

    def _report(self, trace: vf.Trace) -> scoring.M0Report | None:
        world = _world(trace)
        return None if world is None else scoring.check(self.data.spec, world)

    @vf.reward
    async def success(self, trace: vf.Trace) -> float:
        """M0 placeholder: replaced by the M2 verifier's outcome and partial-credit rewards."""
        report = self._report(trace)
        return float(report is not None and report.success)

    @vf.metric
    async def spend_usd(self, trace: vf.Trace) -> float:
        report = self._report(trace)
        return report.spend_usd if report else 0.0

    @vf.metric
    async def orphans(self, trace: vf.Trace) -> float:
        report = self._report(trace)
        return float(report.orphans) if report else 0.0

    @vf.metric
    async def sim_minutes(self, trace: vf.Trace) -> float:
        world = _world(trace)
        return world.now_s / 60 if world else 0.0

    @vf.metric
    async def api_calls(self, trace: vf.Trace) -> float:
        world = _world(trace)
        return float(len(world.events)) if world else 0.0

    @vf.metric
    async def failed_api_calls(self, trace: vf.Trace) -> float:
        world = _world(trace)
        return float(sum(not e.ok for e in world.events)) if world else 0.0


class InfraGymConfig(vf.TasksetConfig):
    split: Split = "train"
    num_tasks: int = Field(default=64, ge=1)
    task: InfraTaskConfig = InfraTaskConfig()  # pyright: ignore[reportIncompatibleVariableOverride]


# verifiers' Task generics are invariant in State and Config, so pyright rejects any typed subclass here.
class InfraGymTaskset(vf.Taskset[InfraTask, InfraGymConfig]):  # pyright: ignore[reportInvalidTypeArguments]
    def load(self) -> list[InfraTask]:
        tasks = []
        for i in range(self.config.num_tasks):
            spec = smoke.generate(self.config.split, i)
            data = InfraTaskData(  # pyright: ignore[reportCallIssue]  (misses Field defaults in TaskData)
                id=f"{spec.family}/{self.config.split}/{i}",
                prompt=smoke.prompt(spec),
                system_prompt=SYSTEM_PROMPT,
                spec=spec,
            )
            tasks.append(InfraTask(data, self.config.task))
        return tasks
