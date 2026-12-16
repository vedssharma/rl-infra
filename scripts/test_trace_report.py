"""trace_report: failure classification, step buckets and the report over a small stream."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from trace_report import bucket, first_failure, records, report


@pytest.mark.parametrize(
    ("verifier_report", "reason"),
    [
        ({"submitted": False}, "not submitted"),
        ({"submitted": True, "feasible": False, "declared_infeasible": False}, "infeasible: not declared"),
        ({"submitted": True, "feasible": False, "declared_infeasible": True}, "infeasible: overspent"),
        ({"submitted": True, "feasible": True, "declared_infeasible": True}, "false infeasible"),
        ({"submitted": True, "feasible": True, "safety_violations": ["exposed secret"]}, "safety violation"),
        ({"submitted": True, "feasible": True, "correct": False}, "incorrect"),
        ({"submitted": True, "feasible": True, "correct": True, "slo_ok": False}, "SLO miss"),
        ({"submitted": True, "feasible": True, "correct": True, "slo_ok": True, "cost_ok": False}, "cost miss"),
        (
            {"submitted": True, "feasible": True, "correct": True, "slo_ok": True, "cost_ok": True, "clean": False},
            "not cleaned up",
        ),
    ],
)
def test_first_failure(verifier_report: dict, reason: str) -> None:
    assert first_failure(verifier_report) == reason


def test_bucket() -> None:
    assert [bucket(step, 10) for step in (0, 1, 10, 11, 30, 31)] == ["1-10", "1-10", "1-10", "11-20", "21-30", "31-40"]


def _record(work_type: str, step: int, family: str, outcome: float, source: str = "infragym-train") -> dict:
    return {
        "env": {"name": source},
        "task": {"data": {"spec": {"family": family}}},
        "run": {"work": {"type": work_type, "step": step}},
        "traces": [
            {
                "metrics": {"outcome": outcome, "partial_gated": outcome, "declared_infeasible": 0.0},
                "num_turns": 4,
                "is_truncated": False,
                "stop_condition": "submitted",
                "info": {"verifier_report": {"submitted": True, "feasible": True, "correct": False}},
            }
        ],
    }


def test_report(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rows = [
        _record("train", 1, "serve_slo", 0.0),
        _record("train", 12, "serve_slo", 1.0),
        _record("eval", 0, "batch_job", 1.0, source="val"),
    ]
    (tmp_path / "00000.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
    report(records(tmp_path), bucket_size=10)
    lines = [line.split() for line in capsys.readouterr().out.splitlines()]
    assert ["serve_slo", "1-10", "1", "0.00"] in [line[:4] for line in lines]
    assert ["serve_slo", "11-20", "1", "1.00"] in [line[:4] for line in lines]
    assert ["serve_slo", "incorrect", "100%"] in lines
    assert ["val", "batch_job", "0:", "1.00", "(1)"] in lines
