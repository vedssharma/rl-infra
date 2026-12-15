from __future__ import annotations

import pytest
import verifiers.v1 as vf

from infragym import verifier
from infragym.sim.providers import cloud, modal
from infragym.sim.world import World
from infragym.tasks import smoke
from infragym.tasks.schema import SmokeSpec, Split
from infragym.taskset import InfraGymConfig, InfraGymTaskset, InfraTask
from infragym.tools import InfraState, InfraToolset


def load(split: Split = "train", n: int = 32) -> list[InfraTask]:
    return list(InfraGymTaskset(InfraGymConfig(split=split, num_tasks=n, families=["smoke_deploy"])).load())


def test_generation_is_deterministic_and_splits_are_disjoint():
    assert [t.data.spec for t in load()] == [t.data.spec for t in load()]
    train = {t.data.spec.seed for t in load("train")}
    test = {t.data.spec.seed for t in load("test")}
    assert not train & test


def test_some_tasks_remove_a_gpu():
    specs = [t.data.spec for t in load(n=64)]
    with_capacity_fault = sum(bool(s.unavailable_gpus) for s in specs)
    assert 10 < with_capacity_fault < 54


@pytest.mark.parametrize("task", load(n=16), ids=lambda t: t.data.id)
async def test_gold_solution_passes(task: InfraTask):
    assert await task.validate(runtime=None)  # type: ignore[arg-type]


def spec() -> SmokeSpec:
    return smoke.generate("train", 0)


def test_doing_nothing_fails():
    world = spec().build_world()
    cloud.submit(world, infeasible=True)
    assert not verifier.verify(spec(), world).outcome


def test_leaving_an_orphan_fails():
    s = spec()
    world = s.build_world()
    smoke_gpu = next(g for g in ("H100", "H200", "B200") if g not in s.unavailable_gpus)
    modal.deploy(world, app_name="scratch", model=s.model, gpu=smoke_gpu)
    smoke.gold(s, world)
    report = verifier.verify(s, world)
    assert report.correct and report.orphans == 1 and not report.outcome


def test_wrong_model_fails():
    s = spec()
    world = s.build_world()
    other = next(m for m in smoke.MODEL_POOL if m != s.model)
    smoke.gold(s.model_copy(update={"model": other}), world)
    assert not verifier.verify(s, world).correct


async def test_toolset_returns_errors_as_results_and_records_them():
    toolset = InfraToolset(vf.SharedToolsetConfig())
    state = InfraState(world=World.create(1))
    toolset._inert_state = state  # outside a live server, tools act on this state
    out = await toolset.modal_deploy(app_name="a", model="nope", gpu="A10")
    assert out["ok"] is False and out["error"]["code"] == "invalid_argument"
    assert state.world is not None and len(state.world.events) == 1
    ok = await toolset.modal_quote(gpu="H100")
    assert ok["ok"] and ok["usd_per_hour_per_container"] == 3.95


def test_state_round_trips_through_json():
    """The host and the tool server exchange InfraState as JSON on every call."""
    world = World.create(1)
    smoke.gold(spec(), world)
    state = InfraState(world=world)
    assert InfraState.model_validate_json(state.model_dump_json()) == state


@pytest.mark.parametrize("kind", ["outcome", "partial", "partial_gated", "outcome_plus_partial_gated"])
async def test_the_configured_variant_is_the_reward_and_all_are_metrics(kind):
    """A no-op submit: outcome 0, linear partial 0.5, gated 0. Whichever trains, all three are logged."""
    from types import SimpleNamespace

    from infragym.taskset import InfraTaskConfig

    config = InfraGymConfig(families=["serve_slo"], num_tasks=1, task=InfraTaskConfig(reward=kind))
    task = InfraGymTaskset(config).load()[0]
    world = task.data.spec.build_world()
    cloud.submit(world, endpoint="https://example.com")
    trace = SimpleNamespace(info={}, state=InfraState(world=world))
    await task.finalize(trace, runtime=None)  # type: ignore[arg-type]
    assert "verifier_report" in trace.info
    expected = {"outcome": 0.0, "partial": 0.5, "partial_gated": 0.0}
    assert await task.reward(trace) == {**expected, "outcome_plus_partial_gated": 0.0}[kind]  # type: ignore[arg-type]
    assert [await getattr(task, k)(trace) for k in expected] == list(expected.values())
    assert await task.hack_noop_submit(trace) == 1.0  # type: ignore[arg-type]
