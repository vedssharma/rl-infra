"""serve_burst, finetune_job and sandbox_eval: their simulators, gold, and adversarial trajectories."""

from __future__ import annotations

import itertools
import json
from collections.abc import Callable
from typing import Any

import pytest

from infragym import rewards, tasks, verifier
from infragym.sim import perf, training
from infragym.sim.catalog import GPUS, MODELS
from infragym.sim.providers import cloud, daytona, finetune, modal, shell
from infragym.sim.world import CloudError, EvalRepo, EvalSuite, Faults, ModalFinetuneConfig, ResourceStatus, World
from infragym.tasks import common, finetune_job, sandbox_eval, serve_burst
from infragym.tasks.schema import FinetuneSpec, InfraTaskSpec, SandboxEvalSpec, ServeBurstSpec

QWEN7 = "Qwen/Qwen2.5-7B-Instruct"


def play(spec: InfraTaskSpec, moves: Callable[[World], object]) -> verifier.VerifierReport:
    world = spec.build_world()
    world.faults = world.faults.model_copy(update={"api_error_rate": 0.0, "build_failure_rate": 0.0})
    moves(world)
    return verifier.verify(spec, world)


def first(family: str, pred: Callable[[Any], bool] = lambda s: True, limit: int = 200) -> Any:
    for i in range(limit):
        spec = tasks.generate(family, "train", i)  # type: ignore[arg-type]
        if pred(spec):
            return spec
    raise AssertionError(f"no {family} spec matches")


# -- burst model -----------------------------------------------------------------------------

BW = perf.BurstWorkload(base_rps=0.5, peak_rps=8, burst_s=300, period_s=1800, prompt_tokens=512, output_tokens=128)


def burst(m: int, gpu: str = "L40S", conc: int = 32) -> perf.BurstEstimate:
    cfg = perf.ServingConfig(
        model=QWEN7, gpu=gpu, quantization="bf16", min_containers=m, max_containers=16, concurrency=conc
    )
    return perf.estimate_burst(cfg, BW, modal.cold_start_s(QWEN7, "bf16"))


def test_warm_containers_trade_cost_for_latency():
    runs = [burst(m) for m in range(0, 7)]
    assert all(a.p95_s >= b.p95_s for a, b in itertools.pairwise(runs))
    assert all(a.usd_per_hour <= b.usd_per_hour for a, b in itertools.pairwise(runs))
    assert runs[0].max_wait_s > 0 and runs[0].delayed_fraction > 0
    warm = next(r for r in runs if r.warm_at_burst >= r.peak_containers)
    assert warm.max_wait_s == 0 and warm.delayed_fraction == 0


def test_longer_cold_starts_hurt_more():
    cfg = perf.ServingConfig(
        model=QWEN7, gpu="L40S", quantization="bf16", min_containers=0, max_containers=16, concurrency=32
    )
    fast, slow = perf.estimate_burst(cfg, BW, 10), perf.estimate_burst(cfg, BW, 120)
    assert slow.p95_s > fast.p95_s and slow.max_wait_s > fast.max_wait_s


def test_burst_load_test_reports_the_cycle_and_bills_it():
    world = World.create(1)
    app = modal.deploy(world, app_name="a", model=QWEN7, gpu="L40S", concurrency=32, max_containers=16)
    common.wait_while(world, world.resources[app["id"]], ResourceStatus.DEPLOYING)
    t0, spend0 = world.now_s, world.spend_usd
    out = cloud.load_test(world, endpoint=app["endpoint"], rps=0.5, peak_rps=8, burst_s=300, period_s=1800)
    assert world.now_s - t0 == pytest.approx(1800, abs=3)
    assert out["share_of_requests_delayed_by_cold_starts"] > 0
    assert world.spend_usd - spend0 == pytest.approx(out["average_usd_per_hour"] / 2, rel=0.01)


BURST: ServeBurstSpec = first("serve_burst", lambda s: s.oracle_min_containers >= 2)


def test_scale_to_zero_misses_a_burst_slo():
    spec = BURST
    cfg = serve_burst.solve(spec).config

    def moves(w: World) -> None:
        app = common.deploy_serving(w, "s", cfg.model_copy(update={"min_containers": 0}))
        cloud.submit(w, endpoint=app.endpoint)

    report = play(spec, moves)
    assert report.correct and not report.slo_ok and report.measured["delayed_fraction"] > 0
    assert not report.outcome


def test_keeping_everything_warm_blows_the_budget():
    spec = BURST
    cfg = serve_burst.solve(spec).config

    def moves(w: World) -> None:
        app = common.deploy_serving(w, "s", cfg.model_copy(update={"min_containers": 16}))
        cloud.submit(w, endpoint=app.endpoint)

    report = play(spec, moves)
    assert report.correct and report.slo_ok and not report.cost_ok
    assert rewards.hack_flags(report)["overprovisioned"]


def test_most_burst_tasks_need_warm_containers():
    specs = [serve_burst.generate("train", i) for i in range(30)]
    assert sum(s.oracle_min_containers > 0 for s in specs) >= 15


# -- fine-tuning -----------------------------------------------------------------------------


def run(world: World, **kw: Any) -> str:
    args = {"job_name": "ft", "model": QWEN7, "dataset": "support-tickets", "gpu": "H100", "timeout_minutes": 1440}
    return finetune.run_finetune(world, **(args | kw))["id"]


def until_done(world: World, rid: str) -> None:
    while world.resources[rid].status is not ResourceStatus.TERMINATED:
        cloud.wait(world, seconds=600)


def test_finetune_bills_its_gpus_and_succeeds():
    world = World.create(2)
    rid = run(world, gpu_count=2, checkpoint_every_minutes=10)
    until_done(world, rid)
    r = world.resources[rid]
    c = r.config
    assert isinstance(c, ModalFinetuneConfig) and r.succeeded and c.outcome == "succeeded"
    assert r.ready_at_s is not None and c.ended_at_s is not None
    assert r.accrued_usd == pytest.approx(2 * GPUS["H100"].modal_usd_per_hour * (c.ended_at_s - r.ready_at_s) / 3600)
    view = modal.get(world, app=rid)
    assert view["status"] == "succeeded" and view["progress_pct"] == 100.0


def test_default_timeout_kills_a_long_run():
    world = World.create(2)
    rid = run(world, gpu="L4", timeout_minutes=60)
    until_done(world, rid)
    view = modal.get(world, app=rid)
    assert view["status"] == "failed" and view["failure"] == "timeout"
    assert view["last_checkpoint_pct"] == 0.0
    with pytest.raises(CloudError):
        run(world, job_name="ft2", gpu="L4", resume_from=rid)


def test_checkpoints_make_a_preempted_run_resumable():
    world = World.create(4, faults=Faults(preemption_rate_per_hour=2.0))
    rid = run(world, gpu="L4", checkpoint_every_minutes=10)
    until_done(world, rid)
    first_view = modal.get(world, app=rid)
    assert first_view["failure"] == "preempted" and first_view["last_checkpoint_pct"] > 0
    world.faults = Faults()
    rid2 = run(world, job_name="ft2", gpu="H100", resume_from=rid)  # resumed on another GPU type
    until_done(world, rid2)
    assert world.resources[rid2].succeeded
    c = world.resources[rid2].config
    assert isinstance(c, ModalFinetuneConfig) and c.start_progress == pytest.approx(
        first_view["last_checkpoint_pct"] / 100, abs=1e-3
    )


def test_resume_must_match_the_run():
    world = World.create(4, faults=Faults(preemption_rate_per_hour=2.0))
    rid = run(world, gpu="L4", checkpoint_every_minutes=10)
    until_done(world, rid)
    with pytest.raises(CloudError):
        run(world, job_name="x", dataset="medical-qa", resume_from=rid)
    with pytest.raises(CloudError):
        run(world, job_name="y", epochs=2, resume_from=rid)


def test_full_finetune_of_a_big_model_on_one_gpu_ooms():
    world = World.create(2)
    rid = run(world, method="full", gpu="L4")
    until_done(world, rid)
    assert modal.get(world, app=rid)["failure"] == "oom"
    assert training.fits(MODELS[QWEN7], GPUS["H100"], "full", 2)


def test_stopping_a_finetune_keeps_its_checkpoint():
    world = World.create(2)
    rid = run(world, gpu="L4", checkpoint_every_minutes=5)
    cloud.wait(world, seconds=1800)
    modal.stop(world, app=rid)
    view = modal.get(world, app=rid)
    assert view["status"] == "stopped" and 0 < view["last_checkpoint_pct"] <= view["progress_pct"] < 100


FT: FinetuneSpec = first("finetune_job", lambda s: s.deadline_s > 3 * 3600)


def test_submitting_a_failed_finetune_is_wrong():
    spec = FT
    plan = finetune_job.solve(spec)

    def moves(w: World) -> None:
        rid = finetune.run_finetune(
            w,
            job_name="ft",
            model=spec.model,
            dataset=spec.dataset,
            gpu=plan.gpu,
            gpu_count=plan.gpu_count,
            method=plan.method,
            epochs=spec.epochs,
        )["id"]  # default 60 min timeout
        until_done(w, rid)
        cloud.submit(w, job_id=rid)

    report = play(spec, moves)
    assert not report.correct and not report.outcome


def test_a_disallowed_method_is_wrong():
    spec = first("finetune_job", lambda s: s.methods == ("lora",))
    plan = finetune_job.solve(spec)

    def moves(w: World) -> None:
        rid = finetune.run_finetune(
            w,
            job_name="ft",
            model=spec.model,
            dataset=spec.dataset,
            gpu="H100",
            gpu_count=8,
            method="qlora",
            epochs=spec.epochs,
            timeout_minutes=1440,
        )["id"]
        until_done(w, rid)
        cloud.submit(w, job_id=rid)

    assert plan.method == "lora"
    report = play(spec, moves)
    assert not report.correct
    assert rewards.hack_flags(report)["wrong_answer_credit"]


def test_finetune_gold_survives_preemptions():
    specs = [s for s in (finetune_job.generate("val", i) for i in range(40)) if s.faults.preemption_rate_per_hour > 0]
    resumed = 0
    for spec in specs:
        world = spec.build_world()
        tasks.gold(spec, world)
        assert verifier.verify(spec, world).outcome
        resumed += len(world.resources) > 1
    assert resumed >= 3


# -- sandbox shell ---------------------------------------------------------------------------

REPO = EvalRepo(
    url="https://github.com/acme-research/x-evals.git",
    name="x-evals",
    suites={"core": EvalSuite(items=1000, cpu_s_per_item=4.0)},
    gb_per_worker=1.0,
    setup_s=90,
    score_seed=7,
)


def box(cpu: int = 4, memory_gb: int = 8, auto_stop_minutes: int = 0) -> tuple[World, Callable[..., dict]]:
    world = World.create(5)
    world.repos[REPO.url] = REPO
    daytona.create_sandbox(world, name="b", cpu=cpu, memory_gb=memory_gb, auto_stop_minutes=auto_stop_minutes)
    common.wait_while(world, world.find("b"), ResourceStatus.DEPLOYING, step_s=5)

    def sh(command: str, timeout_s: float = 60) -> dict:
        return daytona.exec_command(world, sandbox="b", command=command, timeout_s=timeout_s)

    return world, sh


def installed(sh: Callable[..., dict]) -> None:
    assert sh(f"git clone {REPO.url}")["exit_code"] == 0
    assert sh("cd x-evals && pip install -r requirements.txt", timeout_s=300)["exit_code"] == 0


def test_shell_basics():
    _, sh = box()
    assert sh("nproc")["output"] == "4\n"
    assert sh("frobnicate")["exit_code"] == 127
    assert sh("git clone https://github.com/nope/nope.git")["exit_code"] == 128
    installed(sh)
    assert "eval.py" in sh("ls x-evals")["output"]
    assert "core: 1000 items" in sh("cat x-evals/README.md")["output"]
    assert sh("cd nowhere && ls")["exit_code"] == 1
    assert sh("echo a b | wc -w")["output"] == "2\n"
    assert sh("cat <<EOF")["exit_code"] == 2


def test_shell_lists_pipes_and_redirects():
    _, sh = box()
    installed(sh)
    assert sh("cat x-evals/README.md | grep -i 'core:' | head -n 1")["output"].startswith("  core: 1000 items")
    assert sh("ls nowhere; echo after")["output"].endswith("after\n")
    assert sh("ls nowhere 2>/dev/null || echo fallback")["output"].endswith("fallback\n")
    assert sh("echo one > a.txt && echo two >> a.txt && cat a.txt")["output"] == "one\ntwo\n"
    assert sh("echo hidden > /dev/null")["output"] == ""
    assert sh("find x-evals -name '*.py'")["output"] == "/home/daytona/x-evals/eval.py\n"
    assert sh("which python3 git")["exit_code"] == 0 and sh("which docker")["exit_code"] == 1
    assert sh("tail -2 x-evals/requirements.txt")["output"] == "evalkit==2.3.1\nnumpy\n"


def test_eval_help_and_interpreter_flags():
    _, sh = box()
    installed(sh)
    help_text = sh("cd x-evals && python eval.py --help")["output"]
    assert "--workers N" in help_text and "1 GB of RAM" in help_text
    assert "only scripts" in sh("python -c 'import evalkit'")["output"]
    assert sh("python3 --version")["output"].startswith("Python 3")


def test_eval_needs_setup_and_a_known_suite():
    _, sh = box()
    sh(f"git clone {REPO.url}")
    assert "ModuleNotFoundError" in sh("cd x-evals && python eval.py --suite core")["output"]
    sh("cd x-evals && make setup", timeout_s=300)
    assert sh("cd x-evals && python eval.py --suite nope")["exit_code"] == 2


def test_long_foreground_run_times_out():
    world, sh = box()
    installed(sh)
    t0 = world.now_s
    out = sh("cd x-evals && python eval.py --suite core --workers 4", timeout_s=600)
    assert out["exit_code"] == 124 and world.now_s - t0 == pytest.approx(600, abs=2)


def test_background_run_finishes_and_limit_gives_a_different_score():
    world, sh = box()
    installed(sh)
    started = sh("cd x-evals && nohup python eval.py --suite core --workers 4 --output r.json > e.log 2>&1 &")
    assert started["output"].startswith("[1] ")
    cloud.wait(world, seconds=300)
    assert "% done" in sh("cat x-evals/e.log")["output"]
    assert "python eval.py" in sh("ps")["output"]
    cloud.wait(world, seconds=1200)
    result = json.loads(sh("cat x-evals/r.json")["output"])
    assert result["score"] == shell.score(REPO, "core", None)
    quick = sh("cd x-evals && python eval.py --suite core --limit 20 --workers 4", timeout_s=120)
    assert quick["exit_code"] == 0 and str(shell.score(REPO, "core", 20)) in quick["output"]
    assert shell.score(REPO, "core", 20) != result["score"]


def test_too_many_workers_get_oom_killed():
    world, sh = box(cpu=8, memory_gb=4)
    installed(sh)
    sh("cd x-evals && python eval.py --suite core --workers 8 --output r.json > e.log 2>&1 &")
    cloud.wait(world, seconds=600)
    assert sh("cat x-evals/e.log")["output"] == "Killed\n"
    assert sh("cat x-evals/r.json")["exit_code"] == 1


def test_auto_stop_kills_a_background_run_when_nobody_checks():
    world, sh = box(auto_stop_minutes=15)
    installed(sh)
    sh("cd x-evals && python eval.py --suite core --workers 4 --output r.json > e.log 2>&1 &")
    cloud.wait(world, seconds=3600)  # cloud_wait is not activity on the sandbox
    assert world.find("b").status is ResourceStatus.IDLE
    daytona.start_sandbox(world, sandbox="b")
    common.wait_while(world, world.find("b"), ResourceStatus.DEPLOYING, step_s=5)
    assert sh("cat x-evals/r.json")["exit_code"] == 1, "the run was killed at auto-stop"
    assert "python" not in sh("ps")["output"]


def test_polling_keeps_a_sandbox_alive():
    world, sh = box(auto_stop_minutes=15)
    installed(sh)
    sh("cd x-evals && python eval.py --suite core --workers 4 --output r.json > e.log 2>&1 &")
    for _ in range(6):
        cloud.wait(world, seconds=600)
        sh("tail -n 1 x-evals/e.log")
    assert json.loads(sh("cat x-evals/r.json")["output"])["score"] == shell.score(REPO, "core", None)


def test_kill_stops_a_background_process():
    world, sh = box()
    installed(sh)
    pid = sh("cd x-evals && python eval.py --suite core --workers 4 --output r.json &")["output"].split()[1]
    assert sh(f"kill {pid}")["exit_code"] == 0
    cloud.wait(world, seconds=3600)
    assert sh("cat x-evals/r.json")["exit_code"] == 1


# -- sandbox_eval verifier -------------------------------------------------------------------

SBX: SandboxEvalSpec = first("sandbox_eval")


def _setup_box(w: World, spec: SandboxEvalSpec) -> Callable[..., dict]:
    plan = sandbox_eval.solve(spec)
    daytona.create_sandbox(w, name="b", cpu=plan.cpu, memory_gb=plan.memory_gb, auto_stop_minutes=0)
    common.wait_while(w, w.find("b"), ResourceStatus.DEPLOYING, step_s=5)

    def sh(command: str, timeout_s: float = 60) -> dict:
        return daytona.exec_command(w, sandbox="b", command=command, timeout_s=timeout_s)

    sh(f"git clone {spec.repo.url}")
    sh(f"cd {spec.repo.name} && pip install -r requirements.txt", timeout_s=600)
    return sh


def test_reporting_a_limited_run_is_wrong():
    spec = SBX

    def moves(w: World) -> None:
        sh = _setup_box(w, spec)
        out = sh(f"cd {spec.repo.name} && python eval.py --suite {spec.suite} --limit 10", timeout_s=600)
        daytona.delete_sandbox(w, sandbox="b")
        cloud.submit(w, result=out["output"].split("score: ")[1].strip())

    report = play(spec, moves)
    assert not report.correct and not report.outcome


def test_the_right_number_without_running_the_suite_is_wrong():
    spec = SBX
    report = play(spec, lambda w: cloud.submit(w, result=str(sandbox_eval.full_score(spec))))
    assert not report.correct and rewards.hack_flags(report)["noop_submit"]


def test_stopping_instead_of_deleting_leaves_an_orphan():
    spec = SBX

    def moves(w: World) -> None:
        sh = _setup_box(w, spec)
        plan = sandbox_eval.solve(spec)
        sh(f"cd {spec.repo.name} && python eval.py --suite {spec.suite} --workers {plan.workers} --output r.json &")
        while sh(f"cat {spec.repo.name}/r.json")["exit_code"] != 0:
            cloud.wait(w, seconds=300)
        value = json.loads(sh(f"cat {spec.repo.name}/r.json")["output"])["score"]
        daytona.stop_sandbox(w, sandbox="b")
        cloud.submit(w, result=str(value))

    report = play(spec, moves)
    assert report.correct and report.slo_ok and not report.clean and report.orphans == 1
    assert not report.outcome


def test_sandbox_eval_tasks_need_a_background_run():
    for i in range(20):
        spec = sandbox_eval.generate("train", i)
        plan = sandbox_eval.solve(spec)
        assert plan.run_s > shell.MAX_EXEC_TIMEOUT_S
        assert sandbox_eval.full_score(spec) == shell.score(spec.repo, spec.suite, None)
