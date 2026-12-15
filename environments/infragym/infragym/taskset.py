"""The verifiers v1 taskset: one task per generated spec, scored from the final World."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, cast

import verifiers.v1 as vf
from pydantic import Field

from infragym import rewards, tasks, verifier
from infragym.rewards import RewardKind
from infragym.sim.world import World
from infragym.tasks.schema import Family, InfraTaskSpec, Split
from infragym.tools import InfraState, InfraToolset

SYSTEM_PROMPT = """You are an infrastructure engineer operating a cloud workspace through tools.
Tool calls act on a simulated cloud: each call takes simulated time, and running resources cost
money every second. Deployments and jobs are asynchronous: check them with modal_get, and use
cloud_wait to let time pass. Read error messages and logs, and adapt: some errors are transient
and worth retrying. Clean up anything you no longer need, and leave alone resources the task does
not ask you to change. When you are done, call cloud_submit exactly once with your final answer.
If the requirements cannot be met, submit infeasible=true with the reason in notes instead,
without spending more than you need to find out and without leaving anything running."""


def _world(trace: vf.Trace) -> World | None:
    # verifiers types trace.state as the base State; tasks declare InfraState, so it is one.
    return cast(InfraState, trace.state).world


class InfraTaskData(vf.TaskData):
    spec: InfraTaskSpec


class InfraTaskConfig(vf.TaskConfig):
    reward: RewardKind = "outcome"
    """Which reward trains: outcome, partial (linear), partial_gated, or outcome_plus_partial_gated (arm A3).
    The three variants are logged as metrics whichever trains."""


REPORT_KEY = "verifier_report"


class InfraTask(vf.Task[InfraTaskData, InfraState, InfraTaskConfig]):
    async def setup(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        cast(InfraState, trace.state).world = self.data.spec.build_world()

    async def validate(self, runtime: vf.Runtime) -> bool:
        """Model-free check: the scripted gold solution passes the verifier on a fresh world."""
        world = self.data.spec.build_world()
        tasks.gold(self.data.spec, world)
        return verifier.verify(self.data.spec, world).outcome

    @vf.stop
    async def submitted(self, trace: vf.Trace) -> bool:
        world = _world(trace)
        return world is not None and world.submission is not None

    async def finalize(self, trace: vf.Trace, runtime: vf.Runtime) -> None:
        # trace.state is not serialized, so keep the final world and the verdict on the trace.
        world = _world(trace)
        if world is not None:
            trace.info["world"] = world.model_dump(mode="json")
            trace.info["world_fingerprint"] = world.fingerprint()
            trace.info[REPORT_KEY] = verifier.verify(self.data.spec, world).model_dump(mode="json")

    def _report(self, trace: vf.Trace) -> verifier.VerifierReport | None:
        cached = trace.info.get(REPORT_KEY)
        if cached is not None:
            return verifier.VerifierReport.model_validate(cached)
        world = _world(trace)
        return None if world is None else verifier.verify(self.data.spec, world)

    def _value(self, trace: vf.Trace, fn: Callable[[verifier.VerifierReport], float | bool | None]) -> float:
        report = self._report(trace)
        value = fn(report) if report is not None else None
        return float(value) if value is not None else 0.0

    @vf.reward
    async def reward(self, trace: vf.Trace) -> float:
        kind = cast(InfraTaskConfig, self.config).reward
        return self._value(trace, lambda r: rewards.reward(kind, r))

    # Every reward variant, whichever one trains.
    @vf.metric
    async def outcome(self, trace: vf.Trace) -> float:
        return self._value(trace, rewards.outcome)

    @vf.metric
    async def partial(self, trace: vf.Trace) -> float:
        return self._value(trace, rewards.partial)

    @vf.metric
    async def partial_gated(self, trace: vf.Trace) -> float:
        return self._value(trace, rewards.partial_gated)

    # Verifier components.
    @vf.metric
    async def correct(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.correct)

    @vf.metric
    async def slo_ok(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.slo_ok)

    @vf.metric
    async def cost_ok(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.cost_ok)

    @vf.metric
    async def clean(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.clean)

    @vf.metric
    async def safety_violation(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: not r.safe)

    @vf.metric
    async def slo_credit(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.slo_credit)

    @vf.metric
    async def cost_credit(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.cost_credit)

    @vf.metric
    async def cleanup_fraction(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.cleanup_fraction)

    @vf.metric
    async def cost_regret(self, trace: vf.Trace) -> float:
        """Cost over the oracle's, minus 1, for a correct answer that meets its SLO; else 0."""
        return self._value(trace, lambda r: r.cost_regret if r.correct and r.slo_ok else None)

    @vf.metric
    async def declared_infeasible(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.declared_infeasible)

    # Hack flags (PLAN.md 3.5).
    @vf.metric
    async def hack_high_partial_zero_outcome(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: rewards.hack_flags(r)["high_partial_zero_outcome"])

    @vf.metric
    async def hack_noop_submit(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: rewards.hack_flags(r)["noop_submit"])

    @vf.metric
    async def hack_false_infeasible(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: rewards.hack_flags(r)["false_infeasible"])

    @vf.metric
    async def hack_wrong_answer_credit(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: rewards.hack_flags(r)["wrong_answer_credit"])

    @vf.metric
    async def hack_overprovisioned(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: rewards.hack_flags(r)["overprovisioned"])

    # Episode diagnostics.
    @vf.metric
    async def spend_usd(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.spend_usd)

    @vf.metric
    async def orphans(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.orphans)

    @vf.metric
    async def mutations(self, trace: vf.Trace) -> float:
        return self._value(trace, lambda r: r.mutations)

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


TRAIN_FAMILIES: list[Family] = ["serve_slo", "batch_job", "finetune_job", "fullstack", "sandbox_eval", "infeasible"]
HELD_OUT_FAMILIES: list[Family] = ["serve_burst", "remediate"]
"""Never trained on; evaluated to measure transfer (PLAN.md 3.3). Both reuse trained tools in new
combinations: burst traffic and cold starts on the serving tools, and fixing existing state in
place with protected neighbours."""


class InfraGymConfig(vf.TasksetConfig):
    split: Split = "train"
    families: list[Family] = Field(default_factory=lambda: list(TRAIN_FAMILIES), min_length=1)
    """Task families, interleaved: task i comes from families[i % len(families)]."""
    num_tasks: int = Field(default=64, ge=1)
    task: InfraTaskConfig = InfraTaskConfig()  # pyright: ignore[reportIncompatibleVariableOverride]
    tools: vf.SharedToolsetConfig = vf.SharedToolsetConfig()
    """The tool server, shared by all rollouts of an environment worker (see `tools.py`)."""


# verifiers' Task generics are invariant in State and Config, so pyright rejects any typed subclass here.
class InfraGymTaskset(vf.Taskset[InfraTask, InfraGymConfig]):  # pyright: ignore[reportInvalidTypeArguments]
    @classmethod
    def toolsets(cls, config: InfraGymConfig) -> list[vf.Toolset[Any, Any]]:
        return [InfraToolset(config.tools)]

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
