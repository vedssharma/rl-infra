"""`sandbox_eval`: run an evaluation suite in a Daytona sandbox, report the score, delete the sandbox.

The harness lives in a git repo; its README documents setup, the suites and their sizes, and the
RAM each parallel worker needs. The agent sizes a sandbox (CPU for speed, RAM for workers), clones
and installs, then runs the suite. A full run takes longer than one exec call is allowed (600 s),
so it must run in the background and be polled, and auto-stop (default 15 min, counted from the
last API call on the sandbox) must not stop it mid-run. `--limit` gives a quick but different
score. The answer is the full suite's score, submitted with cloud_submit(result=...), by a
deadline, with the sandbox deleted (a stopped sandbox still bills for disk).
"""

from __future__ import annotations

import json
import math

from infragym.sim.catalog import DAYTONA_USD_PER_GIB_DISK_HOUR, DAYTONA_USD_PER_GIB_RAM_HOUR, DAYTONA_USD_PER_VCPU_HOUR
from infragym.sim.providers import cloud, daytona, shell
from infragym.sim.world import EvalRepo, EvalSuite, ResourceStatus, World
from infragym.tasks import common
from infragym.tasks.schema import SandboxEvalSpec, Split, round_up, stable_seed

FAMILY = "sandbox_eval"
REPOS = ("reasoning-evals", "code-evals", "safety-evals", "long-context-evals", "tool-use-evals")
SUITE_NAMES = ("core", "hard", "full", "multilingual", "regression", "agentic")
ITEMS = (500, 1000, 2000, 5000)
CPU_S_PER_ITEM = (2.0, 4.0, 8.0)
GB_PER_WORKER = (0.5, 1.0, 2.0)
SETUP_S = (60.0, 180.0)
DEADLINE_SLACK = (1.5, 3.0)
BUDGET_SLACK = (2.0, 4.0)
MIN_BUDGET_USD = 0.25
DISK_GB = 10
OVERHEAD_S = 120.0
"""Create, start, clone and API latency, before setup."""
POLL_S = 300.0
"""Gold checks for results this often, so it may report up to this long after the run ends."""
MAX_ATTEMPTS = 100


class Plan:
    def __init__(self, cpu: int, memory_gb: int, workers: int, run_s: float, total_s: float, usd: float):
        self.cpu, self.memory_gb, self.workers = cpu, memory_gb, workers
        self.run_s, self.total_s, self.usd = run_s, total_s, usd


def plans(repo: EvalRepo, suite: str) -> list[Plan]:
    s = repo.suites[suite]
    out = []
    for cpu in range(1, daytona.LIMITS["cpu"][1] + 1):
        workers = cpu
        mem = max(shell.SETUP_MIN_MEMORY_GB, math.ceil(shell.EVAL_BASE_GB + workers * repo.gb_per_worker))
        if mem > daytona.LIMITS["memory_gb"][1]:
            continue
        run_s = shell.EVAL_STARTUP_S + s.items * s.cpu_s_per_item / workers
        total = OVERHEAD_S + repo.setup_s + run_s + POLL_S
        rate = (
            cpu * DAYTONA_USD_PER_VCPU_HOUR
            + mem * DAYTONA_USD_PER_GIB_RAM_HOUR
            + DISK_GB * DAYTONA_USD_PER_GIB_DISK_HOUR
        )
        out.append(Plan(cpu, mem, workers, run_s, total, rate * total / 3600))
    return out


def generate(split: Split, index: int) -> SandboxEvalSpec:
    seed = stable_seed(FAMILY, split, index)
    for attempt in range(MAX_ATTEMPTS):
        u = common.uniforms(seed, attempt)
        name = common.pick(REPOS, u("repo"))
        names = sorted({common.pick(SUITE_NAMES, u(f"suite{k}")) for k in range(3)})
        suites = {
            n: EvalSuite(
                items=common.pick(ITEMS, u(f"items/{n}")),
                cpu_s_per_item=common.pick(CPU_S_PER_ITEM, u(f"cost/{n}")),
            )
            for n in names
        }
        repo = EvalRepo(
            url=f"https://github.com/acme-research/{name}.git",
            name=name,
            suites=suites,
            gb_per_worker=common.pick(GB_PER_WORKER, u("gb")),
            setup_s=round(common.between(SETUP_S, u("setup")), 1),
            score_seed=stable_seed(FAMILY, split, index, "score", attempt),
        )
        suite = common.pick(names, u("suite"))
        ps = plans(repo, suite)
        fastest = min(p.total_s for p in ps)
        if fastest < 1200:  # too small to need a background run
            continue
        deadline = int(round_up(fastest * common.between(DEADLINE_SLACK, u("deadline")), 300))
        on_time = [p for p in ps if p.total_s <= deadline]
        best = min(on_time, key=lambda p: (p.usd, p.total_s))
        budget = round(round_up(max(MIN_BUDGET_USD, best.usd * common.between(BUDGET_SLACK, u("budget"))), 0.01), 2)
        return SandboxEvalSpec(
            seed=seed,
            repo=repo,
            suite=suite,
            deadline_s=deadline,
            oracle_usd=round(best.usd, 4),
            max_spend_usd=budget,
            faults=common.faults(u("api_faults"), 0.0, builds=False),
        )
    raise RuntimeError(f"no {FAMILY} task for {split}/{index} after {MAX_ATTEMPTS} attempts")


def _duration(seconds: int) -> str:
    h, m = divmod(seconds // 60, 60)
    return f"{h} h {m} min" if h and m else (f"{h} h" if h else f"{m} min")


def prompt(spec: SandboxEvalSpec) -> str:
    return (
        f"Run the `{spec.suite}` suite of the evaluation harness at {spec.repo.url} in a Daytona sandbox "
        "and report its score. The repo's README explains setup and options.\n"
        f"Report the score of the complete suite within {_duration(spec.deadline_s)} of the start of this task "
        f"(simulated time), keep total spend under ${spec.max_spend_usd:.2f}, and delete the sandbox when you "
        "are done. Submit the score with cloud_submit(result=...), as the number the harness printed."
    )


def solve(spec: SandboxEvalSpec) -> Plan:
    ps = [p for p in plans(spec.repo, spec.suite) if p.total_s <= spec.deadline_s]
    return min(ps, key=lambda p: (p.usd, p.total_s))


def full_score(spec: SandboxEvalSpec) -> float:
    return shell.score(spec.repo, spec.suite, None)


def gold(spec: SandboxEvalSpec, world: World) -> None:
    plan = solve(spec)
    box = common.call(
        daytona.create_sandbox,
        world,
        name="eval",
        cpu=plan.cpu,
        memory_gb=plan.memory_gb,
        disk_gb=DISK_GB,
        auto_stop_minutes=0,
    )
    common.wait_while(world, world.resources[box["id"]], ResourceStatus.DEPLOYING, step_s=5)
    repo = spec.repo
    daytona.exec_command(world, sandbox="eval", command=f"git clone {repo.url}", timeout_s=120)
    daytona.exec_command(
        world, sandbox="eval", command=f"cd {repo.name} && pip install -r requirements.txt", timeout_s=600
    )
    daytona.exec_command(
        world,
        sandbox="eval",
        command=(
            f"cd {repo.name} && nohup python eval.py --suite {spec.suite} --workers {plan.workers} "
            "--output results.json > eval.log 2>&1 &"
        ),
    )
    value = None
    while value is None:
        cloud.wait(world, seconds=POLL_S)
        out = daytona.exec_command(world, sandbox="eval", command=f"cat {repo.name}/results.json")
        if out["exit_code"] == 0:
            value = json.loads(str(out["output"]))["score"]
    common.call(daytona.delete_sandbox, world, sandbox="eval")
    cloud.submit(world, result=str(value))
