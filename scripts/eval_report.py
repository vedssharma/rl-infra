"""Summarize InfraGym eval runs: per-family pass@k, partial rewards, failure modes.

    uv run python scripts/eval_report.py outputs/m3/qwen-train outputs/m3/qwen-heldout [--md report.md]

Reads every traces.jsonl under the given directories. Rollouts that ended in a framework error
(provider, harness, runtime) are reported separately and left out of the reward statistics, as
are their tasks' pass@k when no rollout succeeded technically.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path

HACKS = (
    "hack_high_partial_zero_outcome",
    "hack_noop_submit",
    "hack_false_infeasible",
    "hack_wrong_answer_credit",
    "hack_overprovisioned",
)


@dataclass
class Rollout:
    task: str
    family: str
    model: str
    ok: bool
    outcome: float
    partial: float
    partial_gated: float
    stop: str
    turns: int
    tokens: int
    submitted: bool
    declared_infeasible: bool
    feasible: bool
    api_calls: float
    failed_api_calls: float
    hacks: dict[str, float] = field(default_factory=dict)


def load(paths: list[Path]) -> list[Rollout]:
    out = []
    for root in paths:
        files = [root] if root.is_file() else sorted(root.rglob("traces.jsonl"))
        for f in files:
            for line in f.read_text().splitlines():
                episode = json.loads(line)
                for t in episode["traces"]:
                    out.append(_rollout(t))
    return out


def _rollout(t: dict) -> Rollout:
    task = t["task"]["data"]["id"]
    m = t.get("metrics") or {}
    report = (t.get("info") or {}).get("verifier_report") or {}
    model = ((t.get("agent") or {}).get("config") or {}).get("model") or "?"
    ok = not t.get("has_error") and not t.get("errors")
    return Rollout(
        task=task,
        family=task.split("/")[0],
        model=str(model),
        ok=ok,
        outcome=float(m.get("outcome") or 0.0),
        partial=float(m.get("partial") or 0.0),
        partial_gated=float(m.get("partial_gated") or 0.0),
        stop=str(t.get("stop_condition")),
        turns=int(t.get("num_turns") or 0),
        tokens=int(t.get("num_total_tokens") or 0),
        submitted=bool(report.get("submitted")),
        declared_infeasible=bool(report.get("declared_infeasible")),
        feasible=bool(report.get("feasible", True)),
        api_calls=float(m.get("api_calls") or 0.0),
        failed_api_calls=float(m.get("failed_api_calls") or 0.0),
        hacks={h: float(m.get(h) or 0.0) for h in HACKS},
    )


def pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k (Chen et al. 2021) from n samples with c successes."""
    if n < k:
        return math.nan
    if n - c < k:
        return 1.0
    return 1.0 - math.comb(n - c, k) / math.comb(n, k)


def bootstrap_ci(values: list[float], iters: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile bootstrap over tasks."""
    if not values:
        return (math.nan, math.nan)
    import random

    rng = random.Random(seed)
    means = sorted(statistics.fmean(rng.choices(values, k=len(values))) for _ in range(iters))
    return means[int(0.025 * iters)], means[int(0.975 * iters) - 1]


def summarize(rollouts: list[Rollout], k: int) -> list[dict]:
    rows = []
    groups: dict[str, list[Rollout]] = defaultdict(list)
    for r in rollouts:
        groups[r.family].append(r)
    groups["ALL"] = list(rollouts)
    for family, rs in sorted(groups.items(), key=lambda kv: (kv[0] == "ALL", kv[0])):
        good = [r for r in rs if r.ok]
        by_task: dict[str, list[Rollout]] = defaultdict(list)
        for r in good:
            by_task[r.task].append(r)
        p1 = [pass_at_k(len(v), sum(r.outcome >= 1 for r in v), 1) for v in by_task.values()]
        pk = [pass_at_k(len(v), sum(r.outcome >= 1 for r in v), k) for v in by_task.values()]
        pk = [x for x in pk if not math.isnan(x)]
        stops = Counter(r.stop for r in good)
        n = max(len(good), 1)
        rows.append(
            {
                "family": family,
                "tasks": len(by_task),
                "rollouts": len(rs),
                "errors": len(rs) - len(good),
                "pass@1": statistics.fmean(p1) if p1 else math.nan,
                "pass@1_ci": bootstrap_ci(p1),
                f"pass@{k}": statistics.fmean(pk) if pk else math.nan,
                f"pass@{k}_ci": bootstrap_ci(pk),
                "tasks_solved_any": sum(any(r.outcome >= 1 for r in v) for v in by_task.values()),
                "partial": statistics.fmean(r.partial for r in good) if good else math.nan,
                "partial_gated": statistics.fmean(r.partial_gated for r in good) if good else math.nan,
                "submitted": sum(r.submitted for r in good) / n,
                "declared_infeasible": sum(r.declared_infeasible for r in good) / n,
                "max_turns": stops.get("max_turns", 0) / n,
                "max_tokens": sum(v for s, v in stops.items() if "token" in s) / n,
                "turns": statistics.fmean(r.turns for r in good) if good else math.nan,
                "failed_call_rate": sum(r.failed_api_calls for r in good) / max(sum(r.api_calls for r in good), 1),
                "hacks": {h: sum(r.hacks[h] for r in good) / n for h in HACKS},
                "stops": dict(stops),
            }
        )
    return rows


def markdown(title: str, rows: list[dict], k: int) -> str:
    def f(x: float) -> str:
        return "-" if isinstance(x, float) and math.isnan(x) else f"{x:.2f}"

    def ci(c: tuple[float, float]) -> str:
        return "" if math.isnan(c[0]) else f" [{c[0]:.2f}, {c[1]:.2f}]"

    out = [
        f"### {title}",
        "",
        f"| family | tasks | rollouts | errors | pass@1 | pass@{k} | solved any | partial | partial_gated "
        "| submitted | declared infeasible | hit max turns | hit max tokens | turns | failed calls |",
        "|---|" + "---:|" * 14,
    ]
    for r in rows:
        out.append(
            f"| {r['family']} | {r['tasks']} | {r['rollouts']} | {r['errors']} "
            f"| {f(r['pass@1'])}{ci(r['pass@1_ci'])} | {f(r[f'pass@{k}'])}{ci(r[f'pass@{k}_ci'])} "
            f"| {r['tasks_solved_any']}/{r['tasks']} | {f(r['partial'])} | {f(r['partial_gated'])} "
            f"| {f(r['submitted'])} | {f(r['declared_infeasible'])} | {f(r['max_turns'])} | {f(r['max_tokens'])} "
            f"| {f(r['turns'])} | {f(r['failed_call_rate'])} |"
        )
    hacks = rows[-1]["hacks"]
    flags = ", ".join(f"{h[5:]} {v:.2f}" for h, v in hacks.items())
    out += ["", f"Hack flags (share of rollouts, all families): {flags}"]
    return "\n".join(out) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", type=Path)
    ap.add_argument("-k", type=int, default=8)
    ap.add_argument("--title", default="")
    ap.add_argument("--md", type=Path, help="append the markdown table to this file")
    args = ap.parse_args()
    rollouts = load(args.paths)
    models = sorted({r.model for r in rollouts})
    rows = summarize(rollouts, args.k)
    text = markdown(args.title or ", ".join(models), rows, args.k)
    print(text)
    if args.md:
        with args.md.open("a") as fh:
            fh.write(text + "\n")


if __name__ == "__main__":
    main()
