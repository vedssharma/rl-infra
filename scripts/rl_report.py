"""Summarize an InfraGym GRPO run from its prime-rl file monitor (PLAN.md 4.3).

    python scripts/rl_report.py smoke-a0-v2          # pulls from the infragym-rl Modal volume
    python scripts/rl_report.py --local <dir>        # a directory with metrics.jsonl and stream.index.jsonl

Reports, per trainer step and train source: the batch reward on all finished train rollouts and on
the trainable ones, and the outcome rate. Over all complete train groups of each source: the
fraction with zero reward variance (no GRPO signal), split into all-fail and all-pass. Per eval:
the outcome reward (avg@k) for each eval source and policy version.

Arm A3 has two train sources, `infragym-train` (outcome) and `infragym-train-blend`
(outcome + partial_gated); the blend source's share of complete groups is the realized lambda.

The batch reward on trainable samples is biased upward under outcome reward: prime-rl skips
zero-advantage (all-fail) groups to keep the trainer batch full. The zero-variance fraction counts
every complete group, so it is the unbiased one.
"""

from __future__ import annotations

import argparse
import collections
import json
import subprocess
import tempfile
from pathlib import Path


def pull(run: str, dest: Path) -> None:
    for remote in (f"{run}/monitors/file/metrics.jsonl", f"{run}/monitors/file/traces/stream.index.jsonl"):
        subprocess.run(
            ["modal", "volume", "get", "--force", "infragym-rl", remote, str(dest)],
            check=True,
            capture_output=True,
        )


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def report(directory: Path, group_size: int) -> None:
    metrics = load(directory / "metrics.jsonl")
    index = load(directory / "stream.index.jsonl")

    envs = sorted(
        {key.split("/")[1] for row in metrics for key in row if key.startswith("train/") and key.count("/") > 2}
        - {"agg"}
    )
    print("step  source                reward(all)  reward(trainable)  outcome(all)  turns  truncated")
    for row in metrics:
        step = row.get("step")
        for env in envs:
            key = f"train/{env}/all/agent/reward/mean"
            if step is None or key not in row:
                continue
            print(
                f"{step:>4}  {env:<20}  {row[key]:>11.3f}"
                f"  {row.get(f'train/{env}/effective/agent/reward/mean', float('nan')):>17.3f}"
                f"  {row.get(f'train/{env}/all/agent/metrics/outcome/mean', float('nan')):>12.3f}"
                f"  {row.get(f'train/{env}/all/agent/num_turns/mean', float('nan')):>5.1f}"
                f"  {row.get(f'train/{env}/all/agent/is_truncated/mean', float('nan')):>9.2f}"
            )

    groups: dict[tuple[str, str], list[float]] = collections.defaultdict(list)
    for r in index:
        if r["kind"] == "train" and r["ok"]:
            groups[(r.get("env") or "", r["group"])].append(r["reward"])
    by_env: dict[str, list[list[float]]] = collections.defaultdict(list)
    for (env, _), rewards in groups.items():
        if len(rewards) == group_size:
            by_env[env].append(rewards)
    total = sum(map(len, by_env.values()))
    for env, complete in sorted(by_env.items()):
        constant = [g for g in complete if len(set(g)) == 1]
        fail = sum(1 for g in constant if g[0] <= 0)
        share = f" ({len(complete) / total:.0%} of groups)" if len(by_env) > 1 else ""
        print(
            f"\n{env}: complete train groups {len(complete)}{share}: zero-variance {len(constant) / len(complete):.0%}"
            f" (all-fail {fail}, all-pass {len(constant) - fail}), mixed {len(complete) - len(constant)};"
            f" mean reward {sum(map(sum, complete)) / (group_size * len(complete)):.3f}"
        )
    errors = sum(not r["ok"] for r in index)
    print(f"errored episodes {errors}/{len(index)}")

    print("\neval (outcome reward, avg over rollouts)")
    for row in metrics:
        for key, value in sorted(row.items()):
            if key.startswith("eval/") and key.endswith("/all/agent/reward/mean"):
                source = key.split("/")[1]
                print(f"  step {int(row.get('step') or 0):>3}  {source:<8} {value:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("run", nargs="?")
    parser.add_argument("--local", type=Path)
    parser.add_argument("--group-size", type=int, default=8)
    args = parser.parse_args()
    if args.local:
        report(args.local, args.group_size)
        return
    if not args.run:
        parser.error("give a run name or --local")
    with tempfile.TemporaryDirectory() as tmp:
        pull(args.run, Path(tmp))
        report(Path(tmp), args.group_size)


if __name__ == "__main__":
    main()
