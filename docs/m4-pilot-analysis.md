# M4 pilots by task family (2026-12-15)

The four 30-step pilots (`pilot-a0b`…`pilot-a3b`, see `docs/m4-grpo-smoke.md`) left the average
outcome reward flat in every arm. Broken down by task family, they show that the arms are learning,
but in opposite directions on one decision: whether to declare a task infeasible. The two shifts cancel in
the average.

Data: every rollout trace, broken down with `scripts/trace_report.py`. Train rollouts are bucketed by
the step they were dispatched at, 300–1,000 rollouts per family per bucket, so differences above
about 0.05 are well outside sampling noise. Val is 60 tasks (10 per training family) × 4 rollouts,
and held-out is 20 tasks × 4. Each val cell below is 40 rollouts on 10 tasks, so it is noisier.

## The infeasible-declaration trade-off

Every training task could be infeasible (the `infeasible` family is a sixth of the mix, and its prompts look
like `serve_slo` or `batch_job`). `infeas` is the share of rollouts that declare the task infeasible.

**A0 (outcome) learns to declare infeasible.** Under outcome reward, a false declaration on a feasible
task scores 0, the same as any other failure, but it is quick and pays 1 on every truly infeasible
task. So the policy declares more often and works less:

| A0, train | steps 1–10 | steps 11–20 |
|---|---|---|
| `infeasible` family: outcome | 0.44 | **0.71** |
| `serve_slo`: declares infeasible | 0.54 | **0.83** |
| `serve_slo`: correct deployment | 0.37 | 0.13 |
| `serve_slo`: turns | 6.8 | 4.1 |
| `batch_job`: declares infeasible / outcome | 0.38 / 0.21 | 0.61 / 0.14 |
| `finetune_job`: declares infeasible / outcome | 0.31 / 0.15 | 0.43 / 0.13 |

Val shows the same shift: the `infeasible` family goes from 0.10 to 0.42 at step 10.

**A2 (partial_gated) learns never to declare.** `partial_gated` scores a false declaration 0, but gives
partial credit for a correct deployment that misses latency or cost. So on feasible tasks (five sixths of the mix),
trying always pays at least as much as declaring. The policy stops declaring, gets much better at feasible
tasks, and loses the infeasible family:

| A2, train outcome | steps 1–10 | 11–20 | 21–31 | val, step 0 → 30 |
|---|---|---|---|---|
| `batch_job` | 0.18 | 0.36 | **0.40** | 0.45 → **0.72** |
| `finetune_job` | 0.18 | 0.19 | **0.31** | 0.03 → **0.20** |
| `fullstack` | 0.11 | 0.14 | 0.19 | 0.15 → 0.23 |
| `serve_slo` | 0.03 | 0.06 | **0.15** | 0.10 → 0.12 |
| `sandbox_eval` | 0.02 | 0.04 | 0.05 | 0.00 → 0.00 |
| `infeasible` | 0.42 | 0.24 | **0.12** | 0.10 → **0.00** |
| declares infeasible on `serve_slo` | 0.45 | 0.29 | 0.13 | |

A2's correct-deployment rate rises on every feasible family (`serve_slo` 0.45 → 0.77, `batch_job`
0.46 → 0.72), and so do its SLO and cost pass rates.

**A1 (linear partial, 15 steps)** barely moves: `finetune_job` rises from 0.16 to 0.24, and the
declaration rate holds at 0.33–0.55 by family. Its hack flag (high partial reward with outcome 0) is high, 0.88 on
`serve_slo`, but it was that high at step 1 too. **A3** (21 steps) trains mostly on the blend source
early, and that source follows A2: its `infeasible` family success falls from 0.44 to 0.25 and its
declaration rate falls. Its val `batch_job` reaches 0.85 at step 20.

These are the two reward hacks that PLAN.md 3.3 and 3.5 anticipated: "always give up" under outcome reward
and "always deploy something" under partial credit. They show up within 10–20 steps. For RQ2 this is a
result, not a bug. But it means the average outcome is the wrong headline metric. The headline metrics should
be per-family success, and infeasible-detection accuracy on both feasible and infeasible tasks.

## Problems that are not about reward

- **`sandbox_eval` can't be learned at 32 turns.** 70–75% of its rollouts hit `max_turns`, and about 80% of
  its failures never submit. Success stays at 0.02–0.08 in every arm, so it adds no signal and adds cost. The suite has to
  run in the background and be polled, and its rollouts average 25–27 turns.
- **`finetune_job` is also turn-limited.** 30–40% of its rollouts are truncated, about half of its failures never submit,
  and a third of its tool calls fail.
- **Held-out families don't move.** `serve_burst` and `remediate` stay at 0.00–0.05 in every arm and at
  every step.

## What this means for M5

1. **Keep the reward definitions.** They are the experimental variable, and the hacks they produce are what RQ2
   asks about. Do report per-family success, declaration rates on feasible and infeasible tasks, and
   infeasible-detection accuracy at every eval. `trace_report.py` gives all of them.
2. **Fix the turn budget before the sweep**, because it confounds every arm. **Done (2026-12-16):**
   `max_turns` went from 32 to 48 for every train and eval source in `configs/rl/`. Rollouts that hit 32
   turns used 140–310 tokens per turn (about 4.3k of that is the first prompt), so 48 turns of
   `finetune_job` need about 19k tokens. `max_total_tokens` and the trainer's `seq_len` therefore went from 16,384
   to 24,576; vLLM keeps the model's own 40,960 limit. Longer rollouts make each step slower, so expect
   the run-length costs below to rise somewhat. This doesn't apply to the M3 baseline config
   (`configs/eval-qwen3-1.7b.toml`, still 32 turns), so later evals with it aren't comparable to
   training-time evals.
3. **Run length:** the per-family shifts are clear by step 20–30, so 100–150 steps per run is probably enough.
   A2's 30 steps took 55 min, about $10 at about $11/hr. So 150 steps is about $50 per run, and A0–A3 × 3
   seeds is about $600, plus a 4B check. That is the top of PLAN.md's $200–600 range. At 100 steps it is
   about $400.
4. **Optional:** add an `infeasible`-aware metric to the hack detector (false declarations on feasible
   tasks; attempts on infeasible ones), so these hacks are counted the same way as the others.
