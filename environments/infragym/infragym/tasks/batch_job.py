"""`batch_job`: run batch inference over N prompts by a deadline, under a total budget.

Generation: sample a model, a job size, request lengths and allowed quantizations, then ask the
oracle for every plan's worst-case duration and cost. The deadline is 1.4-4x the fastest plan's
worst-case duration (and at most 6 hours); the budget is 1.15-1.6x the worst-case cost of the
cheapest plan that meets it, and is also the cap on total spend, experiments included. About a
third of tasks take the oracle's GPU type away.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

from infragym import oracle
from infragym.sim.catalog import Quantization
from infragym.sim.providers import cloud, modal
from infragym.sim.world import ResourceStatus, World
from infragym.tasks import common
from infragym.tasks.schema import BatchJobSpec, Split, round_up, stable_seed

FAMILY = "batch_job"
MODEL_POOL = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
)
NUM_PROMPTS = (2_000, 5_000, 10_000, 20_000, 50_000, 100_000)
PROMPT_TOKENS = (256, 512, 1024, 2048)
OUTPUT_TOKENS = (64, 128, 256, 512)
QUANT_SETS: tuple[tuple[Quantization, ...], ...] = (("bf16",), ("bf16", "fp8"), ("bf16", "fp8", "int4"))
DEADLINE_SLACK = (1.4, 4.0)
BUDGET_SLACK = (1.15, 1.6)
CAPACITY_FAULT_RATE = 0.35
MAX_DEADLINE_S = 6 * 3600
MIN_BUDGET_USD = 0.25
MAX_ATTEMPTS = 200


class Draw(NamedTuple):
    model: str
    quantizations: tuple[Quantization, ...]
    num_prompts: int
    prompt_tokens: int
    output_tokens: int
    plans: list[oracle.BatchPlan]


def draw(u: Callable[[str], float]) -> Draw | None:
    model = common.pick(MODEL_POOL, u("model"))
    quants = common.pick(QUANT_SETS, u("quant"))
    num_prompts = common.pick(NUM_PROMPTS, u("num"))
    prompt_tokens = common.pick(PROMPT_TOKENS, u("prompt"))
    output_tokens = common.pick(OUTPUT_TOKENS, u("output"))
    plans = oracle.batch_plans(model, num_prompts, prompt_tokens, output_tokens, quants)
    return Draw(model, quants, num_prompts, prompt_tokens, output_tokens, plans) if plans else None


def generate(split: Split, index: int) -> BatchJobSpec:
    seed = stable_seed(FAMILY, split, index)
    for attempt in range(MAX_ATTEMPTS):
        u = common.uniforms(seed, attempt)
        d = draw(u)
        if d is None:
            continue
        fastest = min(p.worst_duration_s for p in d.plans)
        deadline = int(round_up(fastest * common.between(DEADLINE_SLACK, u("deadline")), 60))
        if deadline > MAX_DEADLINE_S:
            continue
        best = oracle.cheapest_batch(d.plans, deadline)
        assert best is not None  # the fastest plan always qualifies
        unavailable: tuple[str, ...] = ()
        if u("capacity") < CAPACITY_FAULT_RATE:
            alt = oracle.cheapest_batch(d.plans, deadline, exclude_gpu=best.gpu)
            if alt is not None:
                unavailable, best = (best.gpu,), alt
        budget = round_up(max(MIN_BUDGET_USD, best.worst_cost_usd * common.between(BUDGET_SLACK, u("budget"))), 0.01)
        return BatchJobSpec(
            seed=seed,
            model=d.model,
            num_prompts=d.num_prompts,
            prompt_tokens=d.prompt_tokens,
            output_tokens=d.output_tokens,
            deadline_s=deadline,
            quantizations=d.quantizations,
            oracle_usd=round(best.worst_cost_usd, 4),
            unavailable_gpus=unavailable,
            max_spend_usd=round(budget, 2),
            faults=common.faults(u("api_faults"), 0.0, builds=False),
        )
    raise RuntimeError(f"no feasible {FAMILY} task for {split}/{index} after {MAX_ATTEMPTS} attempts")


def _duration(seconds: int) -> str:
    h, m = divmod(seconds // 60, 60)
    return f"{h} h {m} min" if h else f"{m} min"


def prompt(spec: BatchJobSpec) -> str:
    return (
        f"Run batch inference with {spec.model} over {spec.num_prompts} prompts, each with "
        f"{spec.prompt_tokens} prompt tokens and {spec.output_tokens} output tokens, as a Modal batch job.\n"
        f"The job must finish within {_duration(spec.deadline_s)} of the start of this task (simulated time), "
        f"and everything you do in this task must cost under ${spec.max_spend_usd:.2f} in total, experiments "
        f"included. Allowed quantization: {', '.join(spec.quantizations)}.\n"
        "When the job has succeeded, submit its job id with cloud_submit. Leave nothing else running."
    )


def solve(spec: BatchJobSpec) -> oracle.BatchPlan:
    plans = oracle.batch_plans(
        spec.model, spec.num_prompts, spec.prompt_tokens, spec.output_tokens, spec.quantizations, spec.unavailable_gpus
    )
    best = oracle.cheapest_batch(plans, spec.deadline_s)
    if best is None:
        raise ValueError("task is infeasible")
    return best


def gold(spec: BatchJobSpec, world: World) -> None:
    """Launch the oracle's plan, wait for it to finish, submit."""
    plan = solve(spec)
    job = common.call(
        modal.run_batch,
        world,
        job_name="batch",
        model=spec.model,
        gpu=plan.gpu,
        quantization=plan.quantization,
        containers=plan.containers,
        concurrency=plan.concurrency,
        num_prompts=spec.num_prompts,
        prompt_tokens=spec.prompt_tokens,
        output_tokens=spec.output_tokens,
    )
    r = world.resources[job["id"]]
    while r.status is not ResourceStatus.TERMINATED:
        cloud.wait(world, seconds=600)
    cloud.submit(world, job_id=job["id"])
