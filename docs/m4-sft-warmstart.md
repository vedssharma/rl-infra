# M4 prep: SFT warm start on gold transcripts (2026-12-12, weaker start chosen 2026-12-14)

**Chosen starting checkpoint for M4: `sft-weak-s16`** (pass@1 0.15, pass@8 0.37, inside the gate band). See
[Weaker warm start](#weaker-warm-start-chosen) below. The first part of this doc describes `sft-gold-v1`, which overshot.

M3's gate failed: base Qwen3-1.7B scored pass@8 = 0 (`docs/m3-baselines.md`). PLAN.md 4.1 names a short SFT warm start on
oracle trajectories, identical for all arms, as the fix. This is that warm start and its gate eval.

## Data

1. **Record.** `infragym/trajectories.py` runs each task's gold solution with the provider functions patched to log
   top-level calls as tool calls. The transcript only uses what an agent can see:
   - after each `cloud_wait`, the status check an agent would make (`modal_get`, `daytona_get_sandbox`,
     `vercel_get_project`);
   - waits sized from the ETA that batch and fine-tune jobs now report, or from the README's arithmetic for sandbox
     evals (fine-tune waits are capped at 30 min, so a preemption is noticed in time);
   - a quote of the chosen GPU, a one-line plan on the launch turn, and a line explaining each retry after a
     transient error.

   A wait and its check share a turn. Transcripts are 2–30 turns long.
2. **Replay.** `scripts/replay_server.py` serves the recorded turns as a scripted model behind `vf-run`
   (`configs/sft-gold.toml`), so the data has exactly the system prompt, tool schemas and tool-result formatting the
   policy sees. It also checks every tool result against the recording. 1,195 of 1,200 training-split tasks
   (200 per training family) replayed; 1,194 scored outcome 1. The exceptions: 5 fine-tunes where gold itself missed
   the deadline with the capped waits, and one task whose prompt duplicates another. Nothing else diverged.
3. **Export.** `scripts/make_sft_data.py export` writes `data/sft/infragym-gold.jsonl` (OpenAI chat format with tools;
   gitignored, regenerable). The held-out families are not in it.

## Training

`scripts/sft_modal.py` on one Modal H100:
- full fine-tune of Qwen3-1.7B, fp32 master weights with bf16 autocast;
- AdamW at lr 1e-5 with cosine decay and 5% warmup;
- 16 transcripts per step, 3 epochs (219 steps, 38 min);
- 35 transcripts held out for validation loss.

Tokenization (`scripts/sft_render.py`) uses Qwen3's chat template in non-thinking mode, with loss only on assistant
turns (about 400 of the ~5.5k tokens in a transcript). The generation prompt ends in an empty think block, but how
earlier turns look depends on who renders the history: a chat server (vLLM) drops the block, while a token-level RL
trainer keeps it. So each transcript is trained in one of the two forms at random. A check confirms that, apart from
the think block, every turn's prefix is exactly what vLLM renders as that turn's prompt, token for token.

Validation loss: 1.00 → 0.022 → 0.017 → 0.016 over the three epochs. It never rose. The checkpoint is
`/ckpt/sft-gold-v1` on the `infragym-ckpt` volume.

## Gate eval

Same setup as M3: the checkpoint served by vLLM on an L4, non-thinking sampling, 8 rollouts, 32 turns, 16k context,
and the same 60 val tasks and 20 held-out tasks. The val run stalled near the end (one streamed request hung for
25 min) and was stopped, leaving 432/480 rollouts on 58 tasks. pass@k uses each task's own rollout count.

| family | tasks | rollouts | pass@1 | pass@8 | partial | partial_gated | declared infeasible | hit max turns | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| batch_job | 9 | 69 | 0.65 | 1.00 | 0.86 | 0.72 | 0.28 | 0.00 | 0.02 |
| finetune_job | 9 | 71 | 0.39 | 0.62 | 0.85 | 0.78 | 0.03 | 0.17 | 0.04 |
| fullstack | 10 | 73 | 0.76 | 0.89 | 0.91 | 0.85 | 0.00 | 0.10 | 0.00 |
| infeasible | 10 | 75 | 0.35 | 0.88 | 0.61 | 0.40 | 0.35 | 0.12 | 0.04 |
| sandbox_eval | 10 | 75 | 0.44 | 0.78 | 0.64 | 0.53 | 0.00 | 0.00 | 0.01 |
| serve_slo | 10 | 69 | 0.19 | 0.62 | 0.77 | 0.56 | 0.41 | 0.00 | 0.01 |
| **all train** | 58 | 432 | **0.46** [0.37, 0.55] | **0.80** [0.70, 0.90] | 0.77 | 0.64 | 0.17 | 0.06 | 0.02 |
| remediate (held out) | 10 | 80 | 0.00 | 0.00 | -0.68 | -0.90 | 0.00 | 0.00 | 0.12 |
| serve_burst (held out) | 10 | 80 | 0.00 | 0.00 | 0.68 | 0.56 | 0.24 | 0.03 | 0.05 |

GRPO signal on the training families: 22 of 58 tasks have the same outcome in every rollout (13 always fail, 9 always
succeed). The other 36 (62%) give outcome reward a gradient. Under `partial_gated`, 13/58 groups are constant.

Comparison:

| model | train pass@1 | train pass@8 | held-out pass@8 | failed calls |
|---|---:|---:|---:|---:|
| Qwen3-1.7B base | 0.00 | 0.00 | 0.00 | 0.55 |
| DeepSeek V4 Flash (pass@2 shown for @8) | 0.28 | 0.38 | 0.60 | 0.02 |
| **Qwen3-1.7B + SFT** | **0.46** | **0.80** | **0.00** | **0.02** |

### What changed, and what didn't

- **The interface errors are gone.** Failed calls fell from 55% to 2%, and almost every rollout submits.
  The model solves most training-family tasks in a handful of turns.
- **It overshoots the gate band.** pass@8 0.80 is above the planned 5–60%. pass@1 is 0.46.
- **Feasible vs infeasible is the main remaining error.**
  - It declares 41% of feasible `serve_slo` rollouts infeasible (the `infeasible` family mimics `serve_slo` and
    `batch_job`).
  - On truly infeasible tasks it often deploys anyway. 39 of the 45 `wrong_answer_credit` flags are on
    `infeasible` tasks: an endpoint that earns SLO credit under linear `partial` on a task with no valid answer.
  - These are the exploits linear `partial` was expected to reward.
- **It doesn't transfer to held-out families: 0/20.**
  - In `remediate` it runs the memorized routine (quote, deploy a new app, stop apps) without listing what already
    exists. It stops the app it should fix, or another team's, so `partial_gated` is -0.90.
  - `serve_burst` it attempts like `serve_slo` and misses the burst SLO.
  - Copying gold demonstrations taught the training-family routines, not general investigation. Whether RL changes
    that is part of what Part A measures; this is the zero point for held-out transfer.

## Cost

Modal at list prices: H100 about 40 min (training plus smoke test), about $2.70; L4 about 2 h of evals, including the
25 min hang, about $1.60. Total about $4.30, within the $10 cap. Both apps are stopped.

## Decision for M4 (superseded: the weaker start was chosen)

The gate exists so GRPO groups aren't all-zero. With 62% of groups mixed, that purpose is met. But the overshoot
matters for RQ1: partial credit is expected to help most when outcome reward is sparse, and at pass@1 0.46 the run
starts outside that regime. Options:

1. **Use `sft-gold-v1` as is.** Plenty of signal; RQ1 is tested from a moderate-success start.
2. **A weaker warm start in the band.** For example 1 epoch, or a few hundred transcripts, aiming for pass@1 around
   10–25% and pass@8 at most 60%. Keeps the sparse regime RQ1 is about. Costs about $1–2 of H100 plus an eval.
3. **Both as starting points.** RQ1 at two success levels (doubles the M5 sweep, or run it on a subset).

## Weaker warm start (chosen)

**One short run with early checkpoints.** Same data, lr 1e-5, 16 transcripts per step. The lr is held constant after
a 2-step warmup, so a checkpoint at step k is simply the model after k steps:
`modal run scripts/sft_modal.py ... --run-name sft-weak --max-steps 24 --save-steps 6,10,16 --constant-lr`.
It took 7 minutes on the H100.

| checkpoint | transcripts seen | val loss | screen pass@1 (30 tasks x 4) | screen pass@4 |
|---|---:|---:|---:|---:|
| sft-weak-s6 | ~96 | 0.24 | not run | |
| sft-weak-s10 | ~160 | 0.105 | 0.05 (4 families at 0) | 0.13 |
| **sft-weak-s16** | ~256 | 0.042 | **0.16** | **0.33** |
| sft-weak (step 24) | ~384 | 0.028 | not run (close to v1's loss) | |
| sft-gold-v1 | 3 epochs | 0.016 | (full eval: 0.46) | |

**Full gate eval of `sft-weak-s16`** (same setup as above; complete, 480/480 and 160/160 rollouts):

| family | pass@1 | pass@8 | solved any | partial | partial_gated | declared infeasible | hit max turns | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| batch_job | 0.53 | 0.80 | 8/10 | 0.70 | 0.60 | 0.11 | 0.05 | 0.19 |
| finetune_job | 0.05 | 0.20 | 2/10 | 0.48 | 0.15 | 0.38 | 0.25 | 0.40 |
| fullstack | 0.11 | 0.40 | 4/10 | 0.81 | 0.77 | 0.04 | 0.10 | 0.00 |
| infeasible | 0.16 | 0.60 | 6/10 | 0.39 | 0.18 | 0.20 | 0.16 | 0.06 |
| sandbox_eval | 0.00 | 0.00 | 0/10 | 0.38 | 0.12 | 0.23 | 0.25 | 0.03 |
| serve_slo | 0.05 | 0.20 | 2/10 | 0.70 | 0.55 | 0.29 | 0.05 | 0.01 |
| **all train** | **0.15** [0.09, 0.22] | **0.37** [0.25, 0.48] | 22/60 | 0.58 | 0.40 | 0.21 | 0.14 | 0.11 |
| remediate (held out) | 0.01 | 0.10 | 1/10 | -0.37 | -0.59 | 0.16 | 0.00 | 0.19 |
| serve_burst (held out) | 0.01 | 0.10 | 1/10 | 0.71 | 0.66 | 0.11 | 0.03 | 0.03 |

Hack flags on the training families: `high_partial_zero_outcome` 0.62, `false_infeasible` 0.17,
`wrong_answer_credit` 0.09, `overprovisioned` 0.08.

**GRPO signal (8 rollouts per task, training families):**

| family | tasks | outcome all-fail | outcome all-pass | partial_gated constant |
|---|---:|---:|---:|---:|
| batch_job | 10 | 2 | 1 | 1 |
| finetune_job | 10 | 8 | 0 | 3 |
| fullstack | 10 | 6 | 0 | 0 |
| infeasible | 10 | 4 | 0 | 2 |
| sandbox_eval | 10 | 10 | 0 | 0 |
| serve_slo | 10 | 8 | 0 | 0 |
| **all** | 60 | **38** | **1** | **6** |

What this means for Part A:
- **The gate passes.** pass@8 is 0.37, inside the 5–60% band.
- **This is the regime RQ1 is about.**
  - Under outcome reward, 39 of 60 groups (65%) are constant, almost all of them all-fail, so they give no gradient.
  - Under `partial_gated` only 6 (10%) are constant.
  - `sandbox_eval` has no outcome signal at all (0/10 tasks solved), and `finetune_job` and `serve_slo` barely any.
    Whether dense reward gets these families started is the first thing the M5 sweep can show.
- **Linear `partial` is well placed to be gamed.** 62% of rollouts score zero on outcome but get high partial credit.
- **Held out: 2/20, against 0/20 for v1.** The lighter warm start memorizes less: `remediate` still mostly redeploys,
  but less often destroys the app it should fix (`partial_gated` -0.59, against -0.90).

**Cost.** This step added about $0.50 of H100 time and about 1.5 L4-hours of evals, about $1.70. The whole warm
start, v1 included, cost about $6 at list prices, within the $10 cap. All InfraGym Modal apps are stopped.
Checkpoints stay on the `infragym-ckpt` volume.
