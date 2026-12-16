"""Break an InfraGym GRPO run down by task family, from its full rollout traces (PLAN.md 4.3).

    python scripts/trace_report.py pilot-a2b            # pulls the trace stream from the infragym-rl volume
    python scripts/trace_report.py --local <dir>        # a directory of stream chunks (*.jsonl or *.jsonl.zst)

`rl_report.py` reads only the run's metrics and trace index, which have no task family. The
average reward over all families can stay flat while families move in opposite directions,
so this report reads the traces themselves and prints:

- train rollouts per family (and per train source, when there are several) and step bucket:
  outcome, partial_gated, each verifier check, the rate of infeasible declarations,
  truncation, turns, the share of failed tool calls, and the high-partial-zero-outcome hack flag;
- the first verifier check that each failed train rollout misses;
- train stop conditions per family;
- eval outcome per eval source, family and policy step.

The step of a train rollout is the step it was dispatched at. Compressed chunks need the
`zstd` command. A pilot's stream is 1-2 GB uncompressed, so this takes a minute or two.
"""

from __future__ import annotations

import argparse
import collections
import json
import shutil
import subprocess
import sys
import tempfile
from collections.abc import Iterator
from pathlib import Path
from typing import Any

CHECKS = ["outcome", "partial_gated", "correct", "slo_ok", "cost_ok", "clean", "declared_infeasible"]


def pull(run: str, dest: Path) -> Path:
    subprocess.run(
        ["modal", "volume", "get", "--force", "infragym-rl", f"{run}/monitors/file/traces/stream", str(dest)],
        check=True,
        capture_output=True,
    )
    return dest / "stream"


def records(directory: Path) -> Iterator[dict[str, Any]]:
    chunks = sorted(directory.glob("*.jsonl")) + sorted(directory.glob("*.jsonl.zst"))
    if not chunks:
        raise SystemExit(f"no trace chunks in {directory}")
    for chunk in chunks:
        if chunk.suffix == ".zst":
            if shutil.which("zstd") is None:
                raise SystemExit(f"{chunk} is compressed and the zstd command is missing")
            proc = subprocess.Popen(["zstd", "-dc", str(chunk)], stdout=subprocess.PIPE, text=True)
            assert proc.stdout is not None
            yield from (json.loads(line) for line in proc.stdout if line.strip())
            proc.wait()
        else:
            with chunk.open() as f:
                yield from (json.loads(line) for line in f if line.strip())


def first_failure(report: dict[str, Any]) -> str:
    """The first verifier check a rollout with outcome 0 misses, in the verifier's order."""
    if not report.get("submitted"):
        return "not submitted"
    if report.get("feasible") is False:
        return "infeasible: overspent" if report.get("declared_infeasible") else "infeasible: not declared"
    if report.get("declared_infeasible"):
        return "false infeasible"
    if report.get("safety_violations"):
        return "safety violation"
    for check, reason in (("correct", "incorrect"), ("slo_ok", "SLO miss"), ("cost_ok", "cost miss")):
        if not report.get(check):
            return reason
    if not report.get("clean"):
        return "not cleaned up"
    return "other"


def bucket(step: int, size: int) -> str:
    start = (max(step, 1) - 1) // size * size + 1
    return f"{start}-{start + size - 1}"


def _mean(rows: list[dict[str, float]], key: str) -> float:
    values = [row[key] for row in rows if key in row]
    return sum(values) / len(values) if values else float("nan")


def report(records_: Iterator[dict[str, Any]], bucket_size: int) -> None:
    train: dict[tuple[str, str], dict[str, list[dict[str, float]]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    failures: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(collections.Counter)
    stops: dict[tuple[str, str], collections.Counter[str]] = collections.defaultdict(collections.Counter)
    evals: dict[tuple[str, str], dict[int, list[float]]] = collections.defaultdict(
        lambda: collections.defaultdict(list)
    )
    for record in records_:
        if not record.get("traces"):
            continue
        trace = record["traces"][0]
        metrics = trace.get("metrics") or {}
        family = record["task"]["data"]["spec"]["family"]
        work = record["run"]["work"]
        source = record["env"]["name"]
        if work["type"] != "train":
            evals[(source, family)][work["step"]].append(float(metrics.get("outcome") or 0.0))
            continue
        row = {key: float(metrics[key]) for key in CHECKS if metrics.get(key) is not None}
        row["truncated"] = float(bool(trace.get("is_truncated")))
        row["turns"] = float(trace.get("num_turns") or 0)
        row["api_calls"] = float(metrics.get("api_calls") or 0)
        row["failed_api_calls"] = float(metrics.get("failed_api_calls") or 0)
        row["hack"] = float(metrics.get("hack_high_partial_zero_outcome") or 0)
        train[(source, family)][bucket(work["step"], bucket_size)].append(row)
        stops[(source, family)][str(trace.get("stop_condition"))] += 1
        if row.get("outcome") == 0:
            failures[(source, family)][first_failure((trace.get("info") or {}).get("verifier_report") or {})] += 1

    several = len({source for source, _ in train}) > 1

    def label(key: tuple[str, str]) -> str:
        return f"{key[0]}/{key[1]}" if several else key[1]

    width = max([len(label(key)) for key in train] + [6]) + 2
    print("train rollouts by family and dispatch step")
    print(
        f"{'family':<{width}}{'steps':<8}{'n':>5}{'outcome':>9}{'p_gated':>9}{'correct':>9}{'slo':>6}{'cost':>6}"
        f"{'clean':>7}{'infeas':>8}{'trunc':>7}{'turns':>7}{'apifail':>9}{'hack':>6}"
    )
    for key in sorted(train):
        for step_range, rows in sorted(train[key].items(), key=lambda item: int(item[0].split("-")[0])):
            api_fail = sum(row["failed_api_calls"] for row in rows) / max(1.0, sum(row["api_calls"] for row in rows))
            print(
                f"{label(key):<{width}}{step_range:<8}{len(rows):>5}{_mean(rows, 'outcome'):>9.2f}"
                f"{_mean(rows, 'partial_gated'):>9.2f}{_mean(rows, 'correct'):>9.2f}{_mean(rows, 'slo_ok'):>6.2f}"
                f"{_mean(rows, 'cost_ok'):>6.2f}{_mean(rows, 'clean'):>7.2f}{_mean(rows, 'declared_infeasible'):>8.2f}"
                f"{_mean(rows, 'truncated'):>7.2f}{_mean(rows, 'turns'):>7.1f}{api_fail:>9.2f}"
                f"{_mean(rows, 'hack'):>6.2f}"
            )
    print("\nfirst failed check, train rollouts with outcome 0")
    for key in sorted(failures):
        total = sum(failures[key].values())
        print(f"{label(key):<{width}}" + ", ".join(f"{k} {v / total:.0%}" for k, v in failures[key].most_common()))
    print("\ntrain stop conditions")
    for key in sorted(stops):
        print(f"{label(key):<{width}}" + ", ".join(f"{k} {v}" for k, v in stops[key].most_common()))
    print("\neval outcome by policy step (rollouts per cell)")
    for (source, family), by_step in sorted(evals.items()):
        cells = "  ".join(f"{step:>3}: {sum(v) / len(v):.2f} ({len(v)})" for step, v in sorted(by_step.items()))
        print(f"{source:<9}{family:<14}{cells}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run", nargs="?", help="run name on the infragym-rl volume")
    parser.add_argument("--local", type=Path, help="directory of trace stream chunks")
    parser.add_argument("--bucket", type=int, default=10, help="train steps per row (default 10)")
    args = parser.parse_args()
    if bool(args.run) == bool(args.local):
        parser.error("give a run name or --local, not both")
    if args.local:
        report(records(args.local), args.bucket)
        return
    with tempfile.TemporaryDirectory() as tmp:
        print(f"pulling {args.run} traces...", file=sys.stderr)
        report(records(pull(args.run, Path(tmp))), args.bucket)


if __name__ == "__main__":
    main()
