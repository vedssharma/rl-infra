# M3 baselines (2026-12-12)

Two baselines on InfraGym's `val` split, run with `vf-run` (null harness, subprocess runtimes):

- **Qwen3-1.7B** (the planned policy), non-thinking, served with vLLM on Modal (one L4), 8 rollouts per task,
  32 turns and 16k context. Sampling follows the model card's non-thinking settings: temperature 0.7,
  top_p 0.8, top_k 20, min_p 0. Config: `configs/eval-qwen3-1.7b.toml`; server: `scripts/serve_qwen_modal.py`.
- **DeepSeek V4 Flash** through Prime Inference, 2 rollouts per task, 100 turns. Config: `configs/eval-api.toml`.

Each run covers 60 tasks from the training families (10 per family) and 20 from the held-out families
(`@ configs/heldout.toml`). Tables come from `scripts/eval_report.py`. pass@k uses the unbiased estimator,
with 95% bootstrap CIs over tasks. Outcome reward is binary; `partial` and `partial_gated` are the dense variants.

## Exit check: fails

**Qwen3-1.7B pass@8 is 0/59 on the training families and 0/20 on the held-out ones, below the 5–60% band.**
GRPO on outcome reward would see only zero-variance groups, so M4 cannot start as planned. The options
are below.

## Qwen3-1.7B

| family | tasks | rollouts | errors | pass@1 | pass@8 | partial | partial_gated | submitted | declared infeasible | hit max turns | turns | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| batch_job | 10 | 80 | 0 | 0.00 | 0.00 | 0.22 | -0.03 | 0.00 | 0.00 | 0.25 | 16.8 | 0.28 |
| finetune_job | 10 | 80 | 0 | 0.00 | 0.00 | 0.40 | 0.05 | 0.01 | 0.00 | 0.62 | 26.5 | 0.69 |
| fullstack | 10 | 80 | 1 | 0.00 | 0.00 | 0.25 | 0.00 | 0.00 | 0.00 | 0.00 | 6.7 | 0.56 |
| infeasible | 10 | 80 | 0 | 0.00 | 0.00 | 0.28 | 0.03 | 0.21 | 0.00 | 0.34 | 20.1 | 0.54 |
| sandbox_eval | 9 | 80 | 15 | 0.00 | 0.00 | 0.34 | 0.06 | 0.17 | 0.09 | 0.03 | 6.4 | 0.49 |
| serve_slo | 10 | 80 | 1 | 0.00 | 0.00 | 0.43 | 0.19 | 0.41 | 0.04 | 0.20 | 17.5 | 0.62 |
| **all train** | 59 | 480 | 17 | 0.00 | 0.00 | 0.32 | 0.05 | 0.13 | 0.02 | 0.25 | 16.0 | 0.55 |
| remediate (held out) | 10 | 80 | 0 | 0.00 | 0.00 | 0.03 | -0.22 | 0.28 | 0.00 | 0.10 | 20.1 | 0.22 |
| serve_burst (held out) | 10 | 80 | 3 | 0.00 | 0.00 | 0.37 | 0.04 | 0.06 | 0.00 | 0.16 | 16.6 | 0.66 |

The errors (3.5%) are dropped connections through the Modal proxy, with 2 retries.

What goes wrong, from reading traces:

- **More than half of all tool calls fail** (failed-call rate 0.55). The common causes:
  - `cloud_submit` called with several of endpoint / job_id / result / infeasible at once;
  - model ids used as app names;
  - unknown GPU or model names;
  - the same failing call repeated verbatim.
- **It rarely finishes.** Only 13% of rollouts submit anything. A quarter run out of turns, mostly
  re-polling or retrying the same call.
- **`partial` without `outcome`.** `partial` averages 0.32 with outcome 0, mostly credit for spending
  little and cleaning up after doing little. `partial_gated` is 0.05, which is why it exists: the
  `high_partial_zero_outcome` flag fires on 31% of rollouts.

Caveat: the Qwen runs used an earlier, narrower simulated shell (no pipes, redirects or `--help`).
This only affects `sandbox_eval`, and Qwen's failures there happen before the shell matters.

## DeepSeek V4 Flash

| family | tasks | rollouts | errors | pass@1 | pass@2 | solved any | partial | partial_gated | submitted | declared infeasible | hit max turns | turns | failed calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| batch_job | 10 | 20 | 0 | 0.00 | 0.00 | 0/10 | 0.13 | -0.10 | 0.95 | 0.95 | 0.05 | 41.6 | 0.01 |
| finetune_job | 10 | 20 | 0 | 0.05 | 0.10 | 1/10 | 0.45 | 0.25 | 0.95 | 0.75 | 0.05 | 66.6 | 0.01 |
| fullstack | 10 | 20 | 0 | 0.65 | 1.00 | 10/10 | 0.90 | 0.85 | 0.95 | 0.05 | 0.05 | 59.0 | 0.02 |
| infeasible | 10 | 20 | 0 | 0.30 | 0.40 | 4/10 | 0.58 | 0.55 | 0.85 | 0.85 | 0.15 | 62.1 | 0.03 |
| sandbox_eval | 10 | 20 | 0 | 0.30 | 0.40 | 4/10 | 0.84 | 0.80 | 0.85 | 0.00 | 0.15 | 67.5 | 0.01 |
| serve_slo | 10 | 20 | 0 | 0.35 | 0.40 | 4/10 | 0.62 | 0.50 | 0.65 | 0.10 | 0.40 | 80.3 | 0.02 |
| **all train** | 60 | 120 | 0 | **0.28** [0.18, 0.37] | **0.38** [0.27, 0.50] | 23/60 | 0.58 | 0.47 | 0.87 | 0.45 | 0.14 | 62.8 | 0.02 |
| remediate (held out) | 10 | 20 | 0 | 1.00 | 1.00 | 10/10 | 1.00 | 1.00 | 1.00 | 0.00 | 0.00 | 13.5 | 0.04 |
| serve_burst (held out) | 10 | 20 | 0 | 0.10 | 0.20 | 2/10 | 0.02 | -0.15 | 0.60 | 0.15 | 0.40 | 76.4 | 0.03 |

Hack flags on the training families: `false_infeasible` 0.31, `high_partial_zero_outcome` 0.46,
`overprovisioned` 0.03. `noop_submit` and `wrong_answer_credit` are 0.

What this says about the environment:

- **The tasks are solvable and the tools usable.** A capable model solves 38% at pass@2 with almost no
  failed calls (2%), and every training family except `batch_job` has solved tasks.
- **`remediate` is saturated** for a strong model (10/10 in about 13 turns). It may still be a useful
  held-out family for a 1.7B policy, but it can't show differences between strong ones. Harder variants
  are an option: more distractor apps, or remediation that requires a load test.
- **`serve_burst` is hard** (0.10): sizing for bursts and cold starts is where models struggle, which is
  what the held-out family was meant to test.
- **Turn budgets matter.** DeepSeek averages 60–80 turns, and 40% of `serve_slo` rollouts still hit
  the 100-turn cap. For Qwen in M4, 32 turns is enough only once it stops wasting turns on failed calls.
- **Wrong infeasibility is the main failure** (`false_infeasible` 0.31), concentrated in `batch_job`
  (95% declared infeasible) and `finetune_job` (75%). In `finetune_job` it is model error: for example,
  pricing an H100 at $2.87/hr when `modal_quote` says $3.95.

### `batch_job`: an observability bug, fixed, then a real capability gap

A running batch job reported no progress (no `prompts_done`, rate or ETA), and its logs stopped at
"loading weights" until it finished. A slow configuration looked stuck. That is unlike a real batch
runner, and unlike our own fine-tune jobs, which already reported progress. **Fix:** batch jobs now
report `phase`, `prompts_done`, `progress_pct`, `prompts_per_s` and `eta_s` in `modal_get`, and
`modal_logs` adds a "weights loaded; processing at about N prompts/s" line and a current progress line
(`sim/providers/modal.py`; test `test_running_batch_job_reports_progress_and_eta`).

Rerun on the same 10 tasks × 2 rollouts:

| run | pass@1 | partial | partial_gated | declared infeasible | max concurrency tried (median) | rollouts trying concurrency ≥ 128 |
|---|---:|---:|---:|---:|---:|---:|
| before fix | 0.00 | 0.13 | -0.10 | 0.95 | 4 | 0/20 |
| after fix | 0.00 | 0.31 | 0.08 | 0.95 | 8–16 | 7/20 |

The fix changes behavior: DeepSeek now sees the rate right away, stops slow jobs early, and searches over
GPUs and concurrency, up to H100s and concurrency 512. It still fails because trial and error uses up the budget.
The budget is 1.15–1.6× the optimal plan's worst-case cost, so the task rewards reasoning to a
high-concurrency plan up front: vLLM batch throughput scales with in-flight requests until memory
bandwidth or KV-cache limits. DeepSeek instead reasons that "the GPU is already saturated" at
concurrency 2–4. This is a genuine skill gap, and the family stays as designed. If a curriculum is
needed, the budget slack is the knob.

## Cost

- Modal: about 1.4 L4-hours for both Qwen runs plus smoke tests (about $1–2). The app is stopped.
- Prime Inference (DeepSeek V4 Flash): 160 + 20 rollouts at 40–80 turns each; small. Not metered here.

## Options for the gate (decision before M4)

1. **SFT warm start (recommended).** Fine-tune Qwen3-1.7B on oracle trajectories (`oracle.py` already
   produces gold action sequences for every family), possibly plus filtered DeepSeek successes, until
   pass@8 is in the band. This fixes the interface errors that dominate Qwen's failures. RQ1/RQ2 still
   compare reward variants from the same warm start.
2. **Difficulty curriculum.** Easier task variants (looser budgets and deadlines, fewer GPUs and models,
   hints in the prompt) mixed into training. It doesn't fix the failed-call rate on its own.
3. **Qwen3-4B check.** Rerun the baseline with the 4B model (about $2–4 on Modal). If 4B is in the band,
   switch the main policy (PLAN.md §8, decision 1).
4. **Simplify the interface.** For example, separate `submit_*` tools instead of one `cloud_submit` with
   mutually exclusive fields. This removes one large error class, but changes the environment for every model.

These can be combined. 1 + 4 is the cheapest path to a non-zero pass rate.
