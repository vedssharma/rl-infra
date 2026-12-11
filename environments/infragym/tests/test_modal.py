from __future__ import annotations

import pytest

from infragym.sim.providers import cloud, modal
from infragym.sim.world import CloudError, World


def ready(world: World, ref: str) -> None:
    while world.find(ref).status.value == "deploying":
        cloud.wait(world, seconds=60)


def test_oom_fails_and_is_not_billed_but_still_exists():
    world = World.create(1)
    modal.deploy(world, app_name="big", model="Qwen/Qwen2.5-72B-Instruct", gpu="A10", min_containers=1)
    ready(world, "big")
    r = world.find("big")
    assert r.status.value == "failed"
    assert "out of memory" in modal.logs(world, app="big")["lines"][-1]
    cloud.wait(world, seconds=1800)
    assert r.accrued_usd == 0.0
    assert [x["id"] for x in cloud.list_resources(world)["resources"]] == [r.id], "failed apps linger until stopped"
    modal.stop_app(world, app="big")
    assert cloud.list_resources(world)["resources"] == []


def test_capacity_error_creates_nothing():
    world = World.create(1, unavailable_gpus=["A10"])
    with pytest.raises(CloudError) as e:
        modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="a10g")
    assert e.value.code == "capacity_unavailable"
    assert world.resources == {}


def test_gpu_aliases_and_fp8_support():
    world = World.create(1)
    app = modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="a100")
    assert app["gpu"] == "A100-40GB"
    with pytest.raises(CloudError, match="fp8"):
        modal.deploy(world, app_name="b", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10", quantization="fp8")
    modal.deploy(world, app_name="c", model="Qwen/Qwen2.5-7B-Instruct", gpu="L4", quantization="fp8")


def test_names_are_unique_among_live_apps_and_reusable_after_stop():
    world = World.create(1)
    modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10")
    with pytest.raises(CloudError) as e:
        modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10")
    assert e.value.code == "already_exists"
    modal.stop_app(world, app="a")
    modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10")


def test_image_cache_skips_the_build():
    world = World.create(1)
    t0 = world.now_s
    modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10")
    first = (world.find("a").ready_at_s or 0) - t0
    modal.stop_app(world, app="a")
    t1 = world.now_s
    modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="L4")
    second = (world.find("a").ready_at_s or 0) - t1
    assert first > 120 > second


def test_scale_to_zero_costs_nothing_while_idle():
    world = World.create(1)
    modal.deploy(world, app_name="a", model="Qwen/Qwen2.5-7B-Instruct", gpu="A10", min_containers=0)
    ready(world, "a")
    cloud.wait(world, seconds=1800)
    assert world.spend_usd == 0.0


@pytest.mark.parametrize(
    ("kwargs", "code"),
    [
        ({"model": "nope/model"}, "invalid_argument"),
        ({"gpu": "RTX9090"}, "invalid_argument"),
        ({"quantization": "int8"}, "invalid_argument"),
        ({"min_containers": 2, "max_containers": 1}, "invalid_argument"),
        ({"max_containers": 99}, "invalid_argument"),
        ({"concurrency": 0}, "invalid_argument"),
    ],
)
def test_deploy_validation(kwargs, code):
    world = World.create(1)
    args = {"app_name": "a", "model": "Qwen/Qwen2.5-7B-Instruct", "gpu": "A10"} | kwargs
    with pytest.raises(CloudError) as e:
        modal.deploy(world, **args)
    assert e.value.code == code
    assert world.resources == {}
