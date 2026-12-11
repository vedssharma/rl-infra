"""`finetune_job`: fine-tune a model on a dataset by a deadline, under a total budget.

Mirrors the GPU Run Agent setting. The agent picks a method (from those allowed), GPU type and
count, and must also get the job's operational settings right: the default timeout (60 min) kills
long runs, and GPUs can be preempted, so a run without checkpoints loses everything and must start
over. Generation sets the deadline and budget relative to the oracle's plan, then replays the gold
solution (checkpoint every 15 min, resume after each interruption) on the task's seeded
preemptions, and keeps the task only if gold meets both limits.
"""

from __future__ import annotations

from infragym import oracle
from infragym.sim import training
from infragym.sim.catalog import DATASETS
from infragym.sim.providers import cloud, finetune
from infragym.sim.world import FinetuneMethod, ModalFinetuneConfig, ResourceStatus, World
from infragym.tasks import common
from infragym.tasks.schema import FinetuneSpec, Split, round_up, stable_seed

FAMILY = "finetune_job"
MODEL_POOL = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
    "meta-llama/Llama-3.1-70B-Instruct",
)
EPOCHS = (1, 2, 3)
METHOD_SETS: tuple[tuple[FinetuneMethod, ...], ...] = (
    ("lora",),
    ("lora", "qlora"),
    ("qlora",),
    ("full",),
    ("full", "lora"),
)
PREEMPTION_RATES = (0.0, 0.15, 0.3, 0.5)
DEADLINE_SLACK = (1.3, 3.0)
SINGLE_GPU_SLACK = (0.5, 2.0)
BUDGET_SLACK = (1.3, 1.8)
CAPACITY_FAULT_RATE = 0.3
MAX_DEADLINE_S = 12 * 3600
MIN_BUDGET_USD = 0.5
MAX_ATTEMPTS = 400
GOLD_POLL_S = 600


def generate(split: Split, index: int) -> FinetuneSpec:
    seed = stable_seed(FAMILY, split, index)
    for attempt in range(MAX_ATTEMPTS):
        u = common.uniforms(seed, attempt)
        model = common.pick(MODEL_POOL, u("model"))
        dataset = common.pick(tuple(DATASETS), u("dataset"))
        epochs = common.pick(EPOCHS, u("epochs"))
        methods = common.pick(METHOD_SETS, u("methods"))
        plans = oracle.finetune_plans(model, dataset, epochs, methods)
        if not plans:
            continue
        # Relative to the fastest single-GPU plan, so the cheapest on-time plan varies between one
        # GPU and several, and between GPU types.
        fastest = min(p.worst_duration_s for p in plans)
        single = min((p.worst_duration_s for p in plans if p.gpu_count == 1), default=fastest)
        deadline = int(
            round_up(max(fastest * DEADLINE_SLACK[0], single * common.between(SINGLE_GPU_SLACK, u("deadline"))), 600)
        )
        if deadline > MAX_DEADLINE_S:
            continue
        best = oracle.cheapest_finetune(plans, deadline)
        assert best is not None
        unavailable: tuple[str, ...] = ()
        if u("capacity") < CAPACITY_FAULT_RATE:
            alt = oracle.cheapest_finetune(plans, deadline, exclude_gpu=best.gpu)
            if alt is not None:
                unavailable, best = (best.gpu,), alt
        budget = round_up(max(MIN_BUDGET_USD, best.worst_cost_usd * common.between(BUDGET_SLACK, u("budget"))), 0.01)
        faults = common.faults(u("api_faults"), 0.0, builds=False).model_copy(
            update={"preemption_rate_per_hour": common.pick(PREEMPTION_RATES, u("preempt"))}
        )
        spec = FinetuneSpec(
            seed=seed,
            model=model,
            dataset=dataset,
            epochs=epochs,
            methods=methods,
            deadline_s=deadline,
            oracle_usd=round(best.worst_cost_usd, 4),
            gold_usd=0.0,
            unavailable_gpus=unavailable,
            max_spend_usd=round(budget, 2),
            faults=faults,
        )
        world = spec.build_world()
        job = gold(spec, world)
        r = world.resources[job]
        if r.succeeded and (r.terminated_at_s or 0) <= deadline and world.spend_usd <= spec.max_spend_usd:
            return spec.model_copy(update={"gold_usd": round(world.spend_usd, 4)})
    raise RuntimeError(f"no feasible {FAMILY} task for {split}/{index} after {MAX_ATTEMPTS} attempts")


def _duration(seconds: int) -> str:
    h, m = divmod(seconds // 60, 60)
    return f"{h} h {m} min" if h and m else (f"{h} h" if h else f"{m} min")


def prompt(spec: FinetuneSpec) -> str:
    methods = " or ".join(spec.methods)
    return (
        f"Fine-tune {spec.model} on the dataset `{spec.dataset}` for {spec.epochs} epoch(s) using {methods}, "
        f"as a Modal fine-tuning job (modal_run_finetune).\n"
        f"Training must be complete within {_duration(spec.deadline_s)} of the start of this task (simulated "
        f"time), and everything you do in this task must cost under ${spec.max_spend_usd:.2f} in total, failed "
        "runs included. GPU containers on this account can be preempted.\n"
        "When training has finished, submit the id of the job that completed it with cloud_submit. "
        "Leave nothing running."
    )


def solve(spec: FinetuneSpec) -> oracle.FinetunePlan:
    plans = oracle.finetune_plans(spec.model, spec.dataset, spec.epochs, spec.methods, spec.unavailable_gpus)
    best = oracle.cheapest_finetune(plans, spec.deadline_s)
    if best is None:
        raise ValueError("task is infeasible")
    return best


def gold(spec: FinetuneSpec, world: World) -> str:
    """Run the oracle's plan with checkpoints; resume after each interruption; submit. Returns the job id."""
    plan = solve(spec)
    parent: str | None = None
    for attempt in range(50):
        job = common.call(
            finetune.run_finetune,
            world,
            job_name=f"ft-{attempt + 1}",
            model=spec.model,
            dataset=spec.dataset,
            gpu=plan.gpu,
            gpu_count=plan.gpu_count,
            method=plan.method,
            epochs=spec.epochs,
            checkpoint_every_minutes=oracle.GOLD_CHECKPOINT_MINUTES,
            timeout_minutes=finetune.MAX_TIMEOUT_MINUTES,
            resume_from=parent,
        )
        r = world.resources[job["id"]]
        while r.status is not ResourceStatus.TERMINATED:
            cloud.wait(world, seconds=GOLD_POLL_S)
        if r.succeeded:
            if world.submission is None:
                cloud.submit(world, job_id=r.id)
            return r.id
        c = r.config
        assert isinstance(c, ModalFinetuneConfig)
        if training.saved_progress(c, c.ended_at_s or world.now_s) > 0:
            parent = r.id
    raise RuntimeError("fine-tuning never finished")
