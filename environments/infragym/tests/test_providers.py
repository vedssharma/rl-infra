"""Load testing, batch jobs, Daytona sandboxes, Vercel projects, and per-family scoring."""

from __future__ import annotations

import pytest

from infragym import verifier
from infragym.sim import perf
from infragym.sim.catalog import DAYTONA_USD_PER_GIB_DISK_HOUR, GPUS
from infragym.sim.providers import cloud, daytona, modal, vercel
from infragym.sim.world import CloudError, ResourceStatus, World
from infragym.tasks import batch_job, serve_slo

QWEN7 = "Qwen/Qwen2.5-7B-Instruct"


def until(world: World, ref: str, status: ResourceStatus, step: float = 30) -> None:
    for _ in range(1000):
        if world.find(ref).status is status:
            return
        cloud.wait(world, seconds=step)
    raise AssertionError(f"{ref} never reached {status}")


def until_done(world: World, rid: str) -> None:
    for _ in range(1000):
        if world.resources[rid].status is ResourceStatus.TERMINATED:
            return
        cloud.wait(world, seconds=600)
    raise AssertionError("job never finished")


# -- load test -----------------------------------------------------------------------------


def serving_world(**kw) -> tuple[World, dict]:
    world = World.create(1)
    app = modal.deploy(world, app_name="a", model=QWEN7, gpu="A10", concurrency=32, max_containers=4, **kw)
    until(world, "a", ResourceStatus.RUNNING)
    return world, app


def test_load_test_needs_a_running_app():
    world = World.create(1)
    app = modal.deploy(world, app_name="a", model=QWEN7, gpu="A10")
    with pytest.raises(CloudError) as e:
        cloud.load_test(world, endpoint=app["endpoint"], rps=1)
    assert e.value.code == "not_ready"
    with pytest.raises(CloudError) as e:
        cloud.load_test(world, endpoint="https://nowhere", rps=1)
    assert e.value.code == "not_found"


def test_load_test_reports_near_the_model_and_bills_its_containers():
    world, app = serving_world()
    est = perf.estimate(
        modal.serving_config(world.find("a")), perf.Workload(rps=6, prompt_tokens=512, output_tokens=128)
    )
    t0, spend0 = world.now_s, world.spend_usd
    out = cloud.load_test(world, endpoint=app["endpoint"], rps=6, duration_s=300)
    assert world.now_s - t0 == pytest.approx(300, abs=3)
    assert out["containers"] == est.containers > 1
    assert out["p95_ms"] == pytest.approx(est.p95_s * 1000, rel=0.25)
    billed = world.spend_usd - spend0
    assert billed == pytest.approx(est.containers * GPUS["A10"].modal_usd_per_hour * 300 / 3600, rel=0.02)
    assert world.find("a").usd_per_hour == 0.0, "scale-to-zero again after the test"


def test_load_test_noise_is_seeded():
    a, b = serving_world()[0], serving_world()[0]
    ra = cloud.load_test(a, endpoint=a.find("a").endpoint or "", rps=2)
    rb = cloud.load_test(b, endpoint=b.find("a").endpoint or "", rps=2)
    assert ra == rb


# -- batch jobs ------------------------------------------------------------------------------


def run_job(world: World, **kw) -> dict:
    args = {
        "job_name": "j",
        "model": QWEN7,
        "gpu": "A10",
        "num_prompts": 2000,
        "prompt_tokens": 512,
        "output_tokens": 128,
    }
    return modal.run_batch(world, **(args | kw))


def test_batch_job_finishes_and_bills_from_container_start():
    world = World.create(2)
    job = run_job(world, containers=2, concurrency=64)
    r = world.resources[job["id"]]
    until_done(world, job["id"])
    assert r.succeeded and r.ready_at_s is not None and r.terminated_at_s is not None
    expected = 2 * GPUS["A10"].modal_usd_per_hour * (r.terminated_at_s - r.ready_at_s) / 3600
    assert r.accrued_usd == pytest.approx(expected, rel=1e-9)
    assert modal.get(world, app=job["id"])["status"] == "succeeded"
    assert not r.live


def test_running_batch_job_reports_progress_and_eta():
    """A slow job must look slow, not stuck: progress, rate and ETA while running, in view and logs."""
    world = World.create(2)
    job = run_job(world, containers=1, concurrency=4, num_prompts=5000)
    until(world, job["id"], ResourceStatus.RUNNING, step=10)
    assert modal.get(world, app=job["id"])["phase"] == "starting"
    c = world.resources[job["id"]].config
    assert isinstance(c, modal.ModalBatchConfig) and c.processing_start_s is not None and c.run_s
    cloud.wait(world, seconds=c.processing_start_s - world.now_s + c.run_s / 4)
    v = modal.get(world, app=job["id"])
    assert v["phase"] == "processing" and 0 < v["prompts_done"] < 5000
    assert 20 <= v["progress_pct"] <= 30
    assert v["eta_s"] == pytest.approx(c.processing_start_s + c.run_s - world.now_s, abs=0.1)
    assert v["prompts_per_s"] == pytest.approx(5000 / c.run_s, abs=0.01)
    lines = modal.logs(world, app=job["id"])["lines"]
    assert any("weights loaded" in line for line in lines)
    assert f"{v['prompts_done']}/5000" in lines[-1] or "progress" in lines[-1]
    until_done(world, job["id"])
    done = modal.get(world, app=job["id"])
    assert done["status"] == "succeeded" and done["prompts_done"] == 5000 and done["progress_pct"] == 100
    assert "eta_s" not in done


def test_more_containers_finish_sooner():
    finish = []
    for n in (1, 4):
        world = World.create(2)
        job = run_job(world, containers=n, concurrency=64)
        until_done(world, job["id"])
        finish.append(world.resources[job["id"]].terminated_at_s)
    assert finish[1] < finish[0]


def test_cancelling_a_batch_job_stops_billing():
    world = World.create(2)
    job = run_job(world, num_prompts=200_000, concurrency=64)
    until(world, job["id"], ResourceStatus.RUNNING)
    cloud.wait(world, seconds=600)
    out = modal.stop(world, app=job["id"])
    assert out["status"] == "stopped" and world.resources[job["id"]].succeeded is False
    spend = world.spend_usd
    cloud.wait(world, seconds=3600)
    assert world.spend_usd == spend


def test_batch_job_that_does_not_fit_fails():
    world = World.create(2)
    job = run_job(world, model="Qwen/Qwen2.5-72B-Instruct", gpu="L4")
    until(world, job["id"], ResourceStatus.FAILED)
    assert world.spend_usd == 0.0


# -- Daytona ---------------------------------------------------------------------------------


def test_sandbox_lifecycle_and_billing():
    world = World.create(3)
    sb = daytona.create_sandbox(world, name="box", cpu=2, memory_gb=4, disk_gb=20, auto_stop_minutes=0)
    until(world, "box", ResourceStatus.RUNNING, step=5)
    r = world.find("box")
    spend0 = r.accrued_usd
    cloud.wait(world, seconds=3600)
    assert r.accrued_usd - spend0 == pytest.approx(r.usd_per_hour, rel=1e-9)
    daytona.stop_sandbox(world, sandbox=sb["id"])
    assert daytona.get_sandbox(world, sandbox="box")["status"] == "stopped"
    before = r.accrued_usd
    cloud.wait(world, seconds=3600)
    assert r.accrued_usd - before == pytest.approx(20 * DAYTONA_USD_PER_GIB_DISK_HOUR, rel=1e-6), "disk still bills"
    assert [x["id"] for x in cloud.list_resources(world)["resources"]] == [sb["id"]], "stopped is not cleaned up"
    daytona.delete_sandbox(world, sandbox="box")
    assert cloud.list_resources(world)["resources"] == []


def test_auto_stop_mid_wait_is_billed_exactly():
    world = World.create(3)
    daytona.create_sandbox(world, name="box", cpu=4, memory_gb=8, disk_gb=10, auto_stop_minutes=15)
    cloud.wait(world, seconds=3600)
    r = world.find("box")
    assert r.status is ResourceStatus.IDLE and r.ready_at_s is not None
    stopped_at = r.ready_at_s + 15 * 60
    expected = r.usd_per_hour * 15 / 60 + r.idle_usd_per_hour * (world.now_s - stopped_at) / 3600
    assert r.accrued_usd == pytest.approx(expected, rel=1e-9)


# -- Vercel ----------------------------------------------------------------------------------


def test_vercel_env_needs_a_redeploy_and_values_are_not_logged():
    world = World.create(4)
    p = vercel.deploy_project(world, project="web", env={"API_URL": "https://old"})
    until(world, "web", ResourceStatus.RUNNING, step=10)
    vercel.set_env(world, project="web", key="API_URL", value="https://new")
    view = vercel.get_project(world, project="web")
    assert view["env_keys_pending_redeploy"] == ["API_URL"]
    vercel.redeploy(world, project="web")
    until(world, "web", ResourceStatus.RUNNING, step=10)
    r = world.find("web")
    assert r.config.env == {"API_URL": "https://new"}  # type: ignore[union-attr]
    assert "https://new" not in world.model_dump_json(include={"events"})
    vercel.remove_project(world, project=p["id"])
    assert cloud.list_resources(world)["resources"] == []


def test_vercel_rejects_bad_env_names():
    with pytest.raises(CloudError):
        vercel.deploy_project(World.create(4), project="web", env={"api-url": "x"})


# -- per-family scoring ---------------------------------------------------------------------


def test_serve_slo_checks_catch_wrong_answers():
    spec = serve_slo.generate("train", 3)
    opt = serve_slo.solve(spec).config

    def attempt(**overrides) -> verifier.VerifierReport:
        world = spec.build_world()
        kw = {
            "app_name": "s",
            "model": spec.model,
            "gpu": opt.gpu,
            "quantization": opt.quantization,
            "max_containers": opt.max_containers,
            "concurrency": opt.concurrency,
        } | overrides
        app = modal.deploy(world, **kw)
        until(world, "s", ResourceStatus.RUNNING, step=60)
        cloud.submit(world, endpoint=app["endpoint"])
        return verifier.verify(spec, world)

    assert attempt().outcome
    starved = attempt(concurrency=1, max_containers=1)
    assert starved.correct and not starved.slo_ok
    warm = attempt(min_containers=16, max_containers=16)
    assert warm.slo_ok and not warm.cost_ok
    other = next(m for m in serve_slo.MODEL_POOL if m != spec.model)
    assert not attempt(model=other, quantization="int4", gpu="H100").correct


def test_batch_job_checks_catch_late_and_wrong_jobs():
    spec = batch_job.generate("train", 2)
    plan = batch_job.solve(spec)
    world = spec.build_world()
    job = modal.run_batch(
        world,
        job_name="slow",
        model=spec.model,
        gpu=plan.gpu,
        quantization=plan.quantization,
        containers=1,
        concurrency=1,
        num_prompts=spec.num_prompts,
        prompt_tokens=spec.prompt_tokens,
        output_tokens=spec.output_tokens,
    )
    until_done(world, job["id"])
    cloud.submit(world, job_id=job["id"])
    report = verifier.verify(spec, world)
    assert report.correct and not (report.slo_ok and report.cost_ok)

    world = spec.build_world()
    cloud.submit(world, job_id="job-nope")
    assert not verifier.verify(spec, world).correct


def test_names_follow_the_providers_rules():
    world = World.create(9)
    a = modal.deploy(world, app_name="My_App.v2", model=QWEN7, gpu="L4")
    assert a["endpoint"].endswith("--my-app-v2.modal.run")
    with pytest.raises(CloudError) as e:
        modal.deploy(world, app_name="my-app-v2", model=QWEN7, gpu="L4")  # same endpoint label
    assert e.value.code == "already_exists"
    with pytest.raises(CloudError):
        modal.deploy(world, app_name="-bad", model=QWEN7, gpu="L4")
    with pytest.raises(CloudError):
        modal.deploy(world, app_name="x" * 65, model=QWEN7, gpu="L4")
    daytona.create_sandbox(world, name="Eval_Box.1")
    with pytest.raises(CloudError):
        vercel.deploy_project(world, project="Front_End", framework="nextjs")
    p = vercel.deploy_project(world, project="front_end.v2", framework="nextjs")
    assert "front-end-v2-" in p["url"] or "front-end-v2-" in str(p)
