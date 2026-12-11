"""The verifiers v1 taskset: one task per generated spec, scored from the final World."""

from __future__ import annotations

from typing import Any, cast

import verifiers.v1 as vf
from pydantic import Field

from infragym import scoring, tasks
from infragym.sim.world import World
from infragym.tasks.schema import Family, InfraTaskSpec, Split
from infragym.tools import InfraState, InfraToolset

SYSTEM_PROMPT = """You are an infrastructure engineer operating a cloud workspace through tools.
Tool calls act on a simulated cloud: each call takes simulated time, and running resources cost
money every second. Deployments and jobs are asynchronous: check them with modal_get, and use
cloud_wait to let time pass. Read error messages and logs, and adapt. Clean up anything you no
longer need. When you are done, call cloud_submit exactly once with your final answer."""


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
        tasks.gold(self.data.spec, world)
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

    def _report(self, trace: vf.Trace) -> scoring.CheckReport | None:
        world = _world(trace)
        return None if world is None else scoring.check(self.data.spec, world)

    @vf.reward
    async def success(self, trace: vf.Trace) -> float:
        """All checks pass. M2 replaces this with the verifier's outcome and partial-credit rewards."""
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
    async def correct(self, trace: vf.Trace) -> float:
        report = self._report(trace)
        return float(report is not None and report.correct)

    @vf.metric
    async def performance_ok(self, trace: vf.Trace) -> float:
        report = self._report(trace)
        return float(report is not None and report.performance_ok)

    @vf.metric
    async def cost_ok(self, trace: vf.Trace) -> float:
        report = self._report(trace)
        return float(report is not None and report.cost_ok)

    @vf.metric
    async def cost_regret(self, trace: vf.Trace) -> float:
        """Cost over the oracle's, minus 1, when the answer is correct and meets its target; else 0."""
        report = self._report(trace)
        if report is None or not (report.correct and report.performance_ok):
            return 0.0
        return report.measured.get("cost_regret", 0.0)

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
    families: list[Family] = Field(default_factory=lambda: ["serve_slo", "batch_job"], min_length=1)
    """Task families, interleaved: task i comes from families[i % len(families)]."""
    num_tasks: int = Field(default=64, ge=1)
    task: InfraTaskConfig = InfraTaskConfig()  # pyright: ignore[reportIncompatibleVariableOverride]


# verifiers' Task generics are invariant in State and Config, so pyright rejects any typed subclass here.
class InfraGymTaskset(vf.Taskset[InfraTask, InfraGymConfig]):  # pyright: ignore[reportInvalidTypeArguments]
    def load(self) -> list[InfraTask]:
        out = []
        families, split = self.config.families, self.config.split
        for i in range(self.config.num_tasks):
            family, index = families[i % len(families)], i // len(families)
            spec = tasks.generate(family, split, index)
            data = InfraTaskData(  # pyright: ignore[reportCallIssue]  (misses Field defaults in TaskData)
                id=f"{family}/{split}/{index}",
                prompt=tasks.prompt(spec),
                system_prompt=SYSTEM_PROMPT,
                spec=spec,
            )
            out.append(InfraTask(data, self.config.task))
        return out
