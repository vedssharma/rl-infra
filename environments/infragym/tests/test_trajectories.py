"""Gold solutions recorded as agent transcripts (the SFT warm-start data)."""

from __future__ import annotations

import inspect

import pytest

from infragym import tasks, trajectories, verifier
from infragym.sim.providers import cloud, finetune, modal
from infragym.sim.world import CloudError, ResourceStatus, World
from infragym.taskset import TRAIN_FAMILIES
from infragym.tools import InfraToolset

TOOLS = {
    name: m for m in vars(InfraToolset).values() if callable(m) and (name := getattr(m, "tool_name", None)) is not None
}


def test_tool_map_covers_every_tool_with_matching_arguments():
    assert set(trajectories.TOOL_FUNCTIONS) == set(TOOLS)
    for name, method in TOOLS.items():
        tool_args = set(inspect.signature(method).parameters) - {"self"}
        fn_args = {
            p.name
            for p in inspect.signature(trajectories.TOOL_FUNCTIONS[name]).parameters.values()
            if p.kind is inspect.Parameter.KEYWORD_ONLY
        }
        assert tool_args == fn_args, name


def _replay(spec, calls) -> World:
    world = spec.build_world()
    for c in calls:
        try:
            result = trajectories.TOOL_FUNCTIONS[c.tool](world, **c.args)
        except CloudError as e:
            result = e.as_result()
        assert result == c.result, (c.tool, c.args)
    return world


@pytest.mark.parametrize("family", TRAIN_FAMILIES)
def test_recorded_gold_solves_the_task_and_replays_exactly(family):
    for index in range(3):
        spec = tasks.generate(family, "train", index)
        calls, world = trajectories.record(spec)
        assert verifier.verify(spec, world).outcome
        replayed = _replay(spec, calls)
        assert replayed.fingerprint() == world.fingerprint()
        assert calls[-1].tool == "cloud_submit"


def test_recording_leaves_the_providers_unpatched():
    before = {name: fn for name, fn in trajectories.TOOL_FUNCTIONS.items()}
    trajectories.record(tasks.generate("batch_job", "train", 0))
    assert modal.run_batch is before["modal_run_batch"] and cloud.wait is before["cloud_wait"]


@pytest.mark.parametrize("family", TRAIN_FAMILIES)
def test_turns_observe_after_waiting_and_state_the_plan(family):
    spec = tasks.generate(family, "train", 1)
    calls, _ = trajectories.record(spec)
    turns = trajectories.turns(spec, calls)
    assert [c for t in turns for c in t.calls] == calls
    assert len(turns) <= 32
    for turn in turns:
        tools = [c.tool for c in turn.calls]
        if "cloud_wait" in tools:
            # A wait is followed, in the same turn, by a look at what it waited for.
            assert tools[-1] != "cloud_wait" and trajectories.observes(turn.calls[-1].tool, turn.calls[-1].args)
    if family != "infeasible":
        assert sum(bool(t.content.startswith("Plan:")) for t in turns) == 1


def test_a_git_clone_is_not_mistaken_for_a_status_check():
    spec = tasks.generate("sandbox_eval", "train", 0)
    turns = trajectories.turns(spec, trajectories.record(spec)[0])
    for turn in turns:
        commands = [str(c.args.get("command", "")) for c in turn.calls]
        assert not any(cmd.startswith("git clone") for cmd in commands[1:])


def test_retries_after_transient_errors_say_why():
    spec = tasks.generate("batch_job", "train", 0)  # its first launch hits a transient error
    turns = trajectories.turns(spec, trajectories.record(spec)[0])
    failed = [i for i, t in enumerate(turns) if not t.calls[-1].ok]
    assert failed
    assert "transient" in turns[failed[0] + 1].content


def test_running_finetune_reports_eta():
    world = World.create(3)
    job = finetune.run_finetune(
        world, job_name="ft", model="Qwen/Qwen2.5-7B-Instruct", dataset="legal-clauses", gpu="H100", method="lora"
    )
    for _ in range(100):
        if world.resources[job["id"]].status is ResourceStatus.RUNNING:
            break
        cloud.wait(world, seconds=30)
    cloud.wait(world, seconds=120)
    v = modal.get(world, app=job["id"])
    assert v["status"] == "running" and 0 < v["progress_pct"] < 100
    assert v["eta_s"] > 0
