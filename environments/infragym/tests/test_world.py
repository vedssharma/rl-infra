"""M0 exit criteria: determinism and snapshot/restore, plus clock and billing basics."""

from __future__ import annotations

import contextlib

import pytest

from infragym.sim import rng
from infragym.sim.providers import cloud, modal
from infragym.sim.world import CloudError, World


def script(world: World) -> None:
    """A fixed action sequence touching deploy, failure, scaling, waiting and teardown."""
    a = modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10", min_containers=1)
    modal.deploy(world, app_name="too-big", model="Qwen/Qwen2.5-72B-Instruct", gpu="L4")
    cloud.wait(world, seconds=600)
    modal.scale(world, app=a["id"], min_containers=2, max_containers=4)
    with pytest.raises(CloudError):
        modal.get(world, app="nope")
    cloud.wait(world, seconds=900)
    modal.stop(world, app="too-big")
    modal.logs(world, app="a")


def run(seed: int, actions=script) -> World:
    world = World.create(seed)
    actions(world)
    return world


def test_same_seed_same_world():
    assert run(7).fingerprint() == run(7).fingerprint()


def test_different_seed_different_world():
    a, b = run(7), run(8)
    assert a.fingerprint() != b.fingerprint()
    assert set(a.resources) != set(b.resources)


def test_snapshot_round_trip_is_exact():
    world = run(11)
    restored = World.restore(world.snapshot())
    assert restored == world
    assert restored.fingerprint() == world.fingerprint()


def test_fork_then_continue_matches_uninterrupted_run():
    def first_half(w: World) -> None:
        modal.deploy(w, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10", min_containers=1)
        cloud.wait(w, seconds=120)

    def second_half(w: World) -> None:
        cloud.wait(w, seconds=600)
        modal.scale(w, app="a", min_containers=3, max_containers=3)
        cloud.wait(w, seconds=1800)
        modal.deploy(w, app_name="b", model="Qwen/Qwen2.5-1.5B-Instruct", gpu="T4", min_containers=1)
        cloud.wait(w, seconds=300)

    straight = World.create(3)
    first_half(straight)
    second_half(straight)

    paused = World.create(3)
    first_half(paused)
    snap = paused.snapshot()
    # Diverge on the original after the snapshot: the snapshot must not see it.
    modal.stop(paused, app="a")

    resumed = World.restore(snap)
    second_half(resumed)
    assert resumed.fingerprint() == straight.fingerprint()


def test_fork_is_independent():
    world = run(5)
    child = world.fork()
    cloud.wait(child, seconds=60)
    assert child.now_s > world.now_s
    assert len(child.events) == len(world.events) + 1


def test_rng_streams_are_independent():
    """Extra draws in one stream must not move another stream."""
    w1, w2 = World.create(9), World.create(9)
    for _ in range(5):
        w2.draw("noise")
    assert [w1.draw("build") for _ in range(3)] == [w2.draw("build") for _ in range(3)]
    assert rng.unit(1, "s", 0) == rng.unit(1, "s", 0)
    assert 0.0 <= rng.unit(1, "s", 1) < 1.0


def test_clock_only_moves_forward():
    world = World.create(1)
    with pytest.raises(ValueError):
        world.advance(-1)


def test_every_call_is_logged_even_on_error():
    world = World.create(1)
    with pytest.raises(CloudError):
        modal.deploy(world, app_name="Bad Name", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10")
    (event,) = world.events
    assert not event.ok and event.error_code == "invalid_argument"
    assert world.now_s > 0, "a failed call still costs API latency"


def test_billing_runs_only_while_running():
    world = World.create(2)
    app = modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10", min_containers=1)
    r = world.resources[app["id"]]
    assert world.spend_usd == 0.0, "deploying is not billed"
    while r.status.value == "deploying":
        cloud.wait(world, seconds=30)
    assert r.ready_at_s is not None
    cloud.wait(world, seconds=1800)
    cloud.wait(world, seconds=1800)
    modal.stop(world, app="a")
    assert r.terminated_at_s is not None
    billed_s = r.terminated_at_s - r.ready_at_s
    assert r.accrued_usd == pytest.approx(1.10 * billed_s / 3600, rel=1e-9)
    spend = world.spend_usd
    cloud.wait(world, seconds=1800)
    assert world.spend_usd == spend, "stopped apps do not bill"


def test_scale_changes_rate_from_that_moment():
    world = World.create(4)
    modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-1.5B-Instruct", gpu="T4", min_containers=1)
    cloud.wait(world, seconds=1200)
    r = world.find("a")
    assert r.status.value == "running"
    before = r.accrued_usd
    t0 = world.now_s
    modal.scale(world, app="a", min_containers=3, max_containers=3)
    t1 = world.now_s
    cloud.wait(world, seconds=1800)
    cloud.wait(world, seconds=1800)
    # Up to the scale call at the old rate (1 container), then 3 containers.
    expected = before + 0.59 * (t1 - t0) / 3600 + 3 * 0.59 * (world.now_s - t1) / 3600
    assert r.accrued_usd == pytest.approx(expected, rel=1e-9)


def test_submit_ends_the_episode():
    world = World.create(1)
    cloud.submit(world, infeasible=True, notes="cannot be done")
    with pytest.raises(CloudError) as e:
        cloud.wait(world, seconds=10)
    assert e.value.code == "episode_over"


def test_transient_api_errors_change_nothing_and_are_seeded():
    from infragym.sim.providers import modal
    from infragym.sim.world import Faults

    def run() -> tuple[list[str | None], str]:
        world = World.create(9, faults=Faults(api_error_rate=0.5))
        for i in range(12):
            with contextlib.suppress(CloudError):
                modal.deploy(world, app_name=f"a{i}", model="Qwen/Qwen2.5-1.5B-Instruct", gpu="L4")
        modal.list_apps(world)  # reads never fault
        return [e.error_code for e in world.events], world.fingerprint()

    codes, fp = run()
    assert run() == (codes, fp)
    failed = [c for c in codes if c is not None]
    assert failed and set(failed) <= {"rate_limited", "service_unavailable"}
    world = World.restore(World.create(9).snapshot())  # sanity: default worlds have no faults
    assert world.faults == Faults()


def test_failed_build_leaves_a_failed_app_and_a_retry_succeeds():
    from infragym.sim.providers import cloud, modal
    from infragym.sim.world import Faults, ResourceStatus

    world = World.create(3, faults=Faults(build_failure_rate=0.5))
    statuses = []
    for i in range(6):
        app = modal.deploy(world, app_name=f"a{i}", model="Qwen/Qwen2.5-1.5B-Instruct", gpu="L4")
        r = world.resources[app["id"]]
        while r.status is ResourceStatus.DEPLOYING:
            cloud.wait(world, seconds=60)
        statuses.append(r.status)
        if r.status is ResourceStatus.RUNNING:
            break
    assert ResourceStatus.FAILED in statuses and statuses[-1] is ResourceStatus.RUNNING
    failed = next(r for r in world.resources.values() if r.status is ResourceStatus.FAILED)
    assert "image build failed" in (failed.fail_reason or "")
    assert failed.accrued_usd == 0.0
