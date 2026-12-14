"""Build the SFT warm-start data from InfraGym gold solutions (PLAN.md 4.1).

Two steps, with a vf-run replay in between so the data is exactly what the policy sees:

1. `scripts`: record the gold solution of each task as tool-calling turns
   (`infragym.trajectories`), in the same task order as the taskset (families round-robin).

       uv run python scripts/make_sft_data.py scripts --split train --num-tasks 1200 -o gold.jsonl

2. Replay them: `scripts/replay_server.py gold.jsonl` plus `vf-run @ configs/sft-gold.toml`.

3. `export`: keep the replayed traces that score outcome 1 and write chat-format SFT rows,
   one per trace: {"id", "messages": [...], "tools": [...]} in OpenAI function-calling form.

       uv run python scripts/make_sft_data.py export outputs/sft-gold -o data/sft/infragym-gold.jsonl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
from collections import Counter
from typing import Any


def cmd_scripts(args: argparse.Namespace) -> None:
    from infragym import tasks, trajectories, verifier
    from infragym.taskset import TRAIN_FAMILIES

    families = args.families.split(",") if args.families else TRAIN_FAMILIES
    kept, dropped = Counter(), Counter()
    seen: set[str] = set()
    with open(args.output, "w") as f:
        for i in range(args.num_tasks):
            family, index = families[i % len(families)], i // len(families)
            spec = tasks.generate(family, args.split, index)
            prompt = tasks.prompt(spec)
            if prompt in seen:  # the replay server finds scripts by prompt
                dropped[f"{family} (same prompt)"] += 1
                continue
            seen.add(prompt)
            calls, world = trajectories.record(spec)
            if not verifier.verify(spec, world).outcome:
                dropped[family] += 1
                continue
            turns = trajectories.turns(spec, calls)
            row = {
                "id": f"{family}/{args.split}/{index}",
                "prompt": prompt,
                "turns": [
                    {
                        "content": t.content,
                        "tool_calls": [{"name": c.tool, "arguments": c.args, "result": c.result} for c in t.calls],
                    }
                    for t in turns
                ],
            }
            f.write(json.dumps(row) + "\n")
            kept[family] += 1
    print(f"wrote {sum(kept.values())} scripts to {args.output}: {dict(kept)}; gold failed: {dict(dropped)}")


def _tool(t: dict[str, Any]) -> dict[str, Any]:
    fn = {k: t[k] for k in ("name", "description", "parameters") if k in t}
    return {"type": "function", "function": fn}


def _message(m: dict[str, Any]) -> dict[str, Any]:
    if m["role"] == "assistant":
        out: dict[str, Any] = {"role": "assistant", "content": m.get("content") or ""}
        calls = m.get("tool_calls") or []
        if calls:
            out["tool_calls"] = [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in calls
            ]
        return out
    if m["role"] == "tool":
        return {"role": "tool", "tool_call_id": m["tool_call_id"], "name": m.get("name"), "content": m["content"]}
    return {"role": m["role"], "content": m["content"]}


def cmd_export(args: argparse.Namespace) -> None:
    files = [p for d in args.runs for p in glob.glob(os.path.join(d, "**", "traces.jsonl"), recursive=True)]
    kept, skipped = Counter(), Counter()
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    with open(args.output, "w") as out:
        for path in files:
            with open(path) as f:
                for line in f:
                    for t in json.loads(line)["traces"]:
                        task_id = t["task"]["data"]["id"]
                        family = task_id.split("/")[0]
                        if t.get("has_error") or t["metrics"].get("outcome") != 1.0:
                            skipped[family] += 1
                            continue
                        nodes = t["nodes"]
                        tools = next((n["tools"] for n in nodes if n.get("tools")), [])
                        row = {
                            "id": task_id,
                            "messages": [_message(n["message"]) for n in nodes],
                            "tools": [_tool(x) for x in tools],
                        }
                        out.write(json.dumps(row) + "\n")
                        kept[family] += 1
    print(f"wrote {sum(kept.values())} rows to {args.output}: {dict(kept)}; skipped: {dict(skipped)}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)
    s = sub.add_parser("scripts", help="record gold solutions as scripted turns")
    s.add_argument("--split", default="train")
    s.add_argument("--num-tasks", type=int, required=True)
    s.add_argument("--families", default="", help="comma-separated; default: the training families")
    s.add_argument("-o", "--output", required=True)
    s.set_defaults(fn=cmd_scripts)
    e = sub.add_parser("export", help="turn replayed traces into SFT rows")
    e.add_argument("runs", nargs="+", help="vf-run output directories")
    e.add_argument("-o", "--output", required=True)
    e.set_defaults(fn=cmd_export)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()
