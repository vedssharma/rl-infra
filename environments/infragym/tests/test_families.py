"""M1 exit check: the oracle solves every generated task, and the tasks are not trivial."""

from __future__ import annotations

import pytest

from infragym import oracle, tasks, verifier
from infragym.sim import perf
from infragym.sim.catalog import GPUS, MODELS
from infragym.tasks import batch_job, serve_slo
from infragym.tasks.schema import BatchJobSpec, Family, ServeSloSpec, Split
from infragym.taskset import InfraTaskData

N_PER_SPLIT = {"train": 60, "val": 20, "test": 20}
SLOW = {"serve_burst": 0.25}
"""Families whose generation is slow run on a fraction of the cases."""
ALL_FAMILIES = (
    "serve_slo",
    "serve_burst",
    "batch_job",
    "finetune_job",
    "remediate",
    "fullstack",
    "sandbox_eval",
    "infeasible",
    "smoke_deploy",
)
CASES = [
    (family, split, i)
    for family in ALL_FAMILIES
    for split, n in N_PER_SPLIT.items()
    for i in range(int(n * SLOW.get(family, 1.0)))
]


@pytest.mark.parametrize(("family", "split", "index"), CASES)
def test_gold_solves_every_generated_task(family: Family, split: Split, index: int):
    spec = tasks.generate(family, split, index)
    world = spec.build_world()
    tasks.gold(spec, world)
    report = verifier.verify(spec, world)
    assert report.outcome, report


def test_generation_is_deterministic():
    for family in ALL_FAMILIES:
        assert tasks.generate(family, "train", 5) == tasks.generate(family, "train", 5)


def test_specs_round_trip_through_task_data():
    for family in ALL_FAMILIES:
        spec = tasks.generate(family, "val", 1)
        data = InfraTaskData(prompt="p", spec=spec)  # pyright: ignore[reportCallIssue]
        assert InfraTaskData.model_validate_json(data.model_dump_json()).spec == spec


def serve_specs(n: int = 60) -> list[ServeSloSpec]:
    return [serve_slo.generate("train", i) for i in range(n)]


def batch_specs(n: int = 60) -> list[BatchJobSpec]:
    return [batch_job.generate("train", i) for i in range(n)]


def test_serve_tasks_vary():
    specs = serve_specs()
    assert len({serve_slo.solve(s).config.gpu for s in specs}) >= 4
    assert len({s.model for s in specs}) >= 5
    assert 0.15 < sum(bool(s.unavailable_gpus) for s in specs) / len(specs) < 0.55


def test_naive_serving_usually_fails():
    """Cheapest GPU that loads, bf16, one request per container: should rarely meet the task."""
    passes = 0
    specs = serve_specs()
    for s in specs:
        m = MODELS[s.model]
        gpu = min(
            (g for g in GPUS.values() if perf.loads(m, g, "bf16") and g.name not in s.unavailable_gpus),
            key=lambda g: g.modal_usd_per_hour,
        )
        cfg = perf.ServingConfig(
            model=s.model, gpu=gpu.name, quantization="bf16", min_containers=0, max_containers=16, concurrency=1
        )
        est = perf.estimate(cfg, s.workload)
        passes += (
            est.stable
            and est.p95_s * 1000 <= s.p95_ms
            and est.error_rate <= 0.01
            and est.usd_per_hour <= s.usd_per_hour
        )
    assert passes / len(specs) < 0.3


def test_capacity_faults_remove_a_cheaper_option():
    for s in serve_specs():
        if s.unavailable_gpus:
            unrestricted = oracle.cheapest_serve(
                oracle.serve_options(s.model, s.workload, s.quantizations), s.p95_ms / 1000
            )
            assert unrestricted is not None and unrestricted.config.gpu in s.unavailable_gpus


def test_budgets_are_tight_but_feasible():
    for s in serve_specs():
        assert s.oracle_usd_per_hour <= s.usd_per_hour <= 1.61 * s.oracle_usd_per_hour + 0.01
    for b in batch_specs():
        assert b.oracle_usd <= b.max_spend_usd


def test_batch_tasks_vary():
    specs = batch_specs()
    plans = [batch_job.solve(s) for s in specs]
    assert len({p.gpu for p in plans}) >= 3
    assert len({p.containers for p in plans}) >= 3
    assert all(s.deadline_s <= batch_job.MAX_DEADLINE_S for s in specs)


def test_splits_are_disjoint():
    for family in ALL_FAMILIES:
        splits: tuple[Split, ...] = ("train", "val", "test")
        seeds = {split: {tasks.generate(family, split, i).seed for i in range(20)} for split in splits}
        assert not (seeds["train"] & seeds["val"] or seeds["train"] & seeds["test"] or seeds["val"] & seeds["test"])


def test_faults_are_drawn_and_gold_survives_them():
    specs = [tasks.generate("serve_slo", "train", i) for i in range(60)]
    assert sum(s.faults.api_error_rate > 0 for s in specs) >= 15
    assert any(s.faults.build_failure_rate > 0 for s in specs)
    hit = 0
    for s in specs:
        world = s.build_world()
        tasks.gold(s, world)
        hit += any(e.error_code in ("rate_limited", "service_unavailable") for e in world.events)
        hit += any(r.status.value == "terminated" and r.fail_reason for r in world.resources.values())
    assert hit >= 5, "faults actually fire in gold runs"
