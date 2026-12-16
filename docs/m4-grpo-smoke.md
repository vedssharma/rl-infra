# M4: GRPO stack and smoke test (2026-12-14)

The M4 budget was capped at $15 for a smoke test only: prove the prime-rl stack end to end, then stop
and decide on the pilots. This doc covers the stack, the smoke results, and a throughput problem
that was found and fixed.

## Stack

| Piece | Setting |
|---|---|
| prime-rl | `ghcr.io/primeintellect-ai/prime-rl:commit-8718eba82` (main, 2026-12-14), verifiers 0.5.1 |
| Launcher | `scripts/rl_modal.py`: one Modal container, 2× H100 (inference + trainer), 32 CPUs |
| Model | `/ckpt/sft-weak-s16` (the M4 warm start), full fine-tune, AdamW lr 1e-6 |
| Renderer | `qwen3`, `enable_thinking = false` (keeps the empty think block in history, one of the two SFT history forms) |
| Train sampling | temperature 1.0, no top-p/top-k, 2048 tokens per turn |
| Rollouts | null harness, subprocess runtime, 32 turns and 16k tokens max (as in every M3/M4 eval) |
| Eval | val (60 tasks) and held-out (20 tasks), 4 rollouts each, every 10 steps, M3 sampling (0.7 / 0.8 / top-k 20, no thinking), hermes tool parser |
| Configs | `configs/rl/base.toml` + one arm overlay (`a0-outcome`, `a1-partial`, `a2-partial-gated`); `smoke.toml` shrinks the run |
| Report | `scripts/rl_report.py <run>`: per-step reward, zero-variance groups, eval scores |

Changes needed along the way:
- `infragym` now allows Python 3.12 (prime-rl pins `~=3.12`). All 1,000 tests pass on 3.12.
- Each arm overlay carries the whole train source. prime-rl overlays replace lists wholesale, and the
  group-level `taskset.task` block rejects our custom `reward` field.
- An `[inference]` block is required, or the launcher starts no vLLM server.
- Online eval goes through vLLM chat completions, so it needs `tool_call_parser = "hermes"` and
  `enable_thinking = false`. Training rollouts go through the renderer and need neither.

A3 (annealed partial credit) was configured after these runs: two train sources whose live `ratio`s
`scripts/anneal.py` moves through the orchestrator's control API, so λ is the share of groups trained
on R_outcome + partial_gated (see PLAN.md, M4). Blending in one source with λ passed in the sampling
args was ruled out: on the training path verifiers sends every sampling key to vLLM as a sampling
parameter.

## Smoke results (arm A0, outcome reward, 3 steps × 64 rollouts)

Two runs, `smoke-a0` and `smoke-a0-v2`. The second pre-spawned 16 env workers; otherwise the
runs are identical.

| | smoke-a0 | smoke-a0-v2 |
|---|---:|---:|
| Train reward, all finished rollouts (steps 1/2/3) | 0.16 / 0.21 / 0.22 | 0.19 / 0.13 / 0.25 |
| Complete train groups | 43 | 46 |
| Zero-variance groups (all all-fail) | 44% | 46% |
| Errored / timed-out episodes | 0 / 0 | 0 / 0 |
| Val outcome, step 0 → 3 (12 tasks × 4) | 0.06 → 0.13 | 0.17 → 0.19 |
| Held-out outcome, step 0 → 3 (12 tasks × 4) | 0.00 → 0.02 | 0.00 → 0.00 |
| Wall time (container) | 13.9 min | 17.6 min |

- **The stack works.** Rollouts, scoring, GRPO updates, weight broadcast to vLLM, evals and the final
  checkpoint all ran. The trainer peaked at 31 GiB on one H100.
- **Reward signal.** At temperature 1, the warm start's train reward (0.19) matches its pass@1 of 0.15
  at temperature 0.7. 54–56% of groups have mixed outcomes, better than the 35% that the M4-prep
  estimate predicted at n = 60 under outcome reward.
- **Three steps say nothing about learning.** The eval sample is 12 tasks, and the val numbers move by
  more than that between the two identical starts (0.06 vs 0.17 at step 0).
- The "reward" prime-rl prints per step (0.27–0.47) covers trainable samples only: it skips
  all-fail groups to keep the batch full, so it overstates the success rate. `rl_report.py` reports both.

## Throughput was CPU-bound, not GPU-bound (before the fix)

| Per train rollout (mean) | smoke-a0 | smoke-a0-v2 |
|---|---:|---:|
| Setup (start the tool server and harness) | 66–156 s | 99–194 s |
| Tool calls (harness) | 32–51 s | 67–87 s |
| Model | 4–18 s | 5–6 s |

vLLM ran 5–28 requests at a time with under 7% of its KV cache in use: the inference GPU mostly
waited. Every rollout starts two Python processes, its own InfraGym tool server and the null
harness's `uv` script, and every tool call pulls and pushes the rollout state over MCP/HTTP.

Reproduced locally with the replay server (gold scripts, an instant model, 192 rollouts, 12 cores):

| Concurrency | Setup | Per tool turn | Wall time |
|---:|---:|---:|---:|
| 8 | 3.1 s | 0.15 s | 121 s |
| 96 | 27 s | 1.9 s | 113 s |

Throughput is flat at about 1.6 rollouts/s. The tool-server processes use about 10 of the 12 cores,
the host process stays light, and idle tool servers use almost nothing. The simulator itself is
cheap (a whole gold solution runs in about 2 ms, and the state is about 5 KB), so the cost is in process startup and the
per-call MCP and state-sync work. That is roughly 6.5 CPU-seconds per (short, gold) rollout. More
env workers made it worse, because the CPUs were already saturated.

**Pilot cost before the fix.** A 30-step pilot at 256 rollouts per step needs about 470
finished rollouts per step (about 45% of groups are all-fail and get skipped). At the observed
40–60 rollouts/min that is 8–12 min per step, 4–6 h, **about $40–55 per arm**, versus the $20 estimated
before. Most of that money pays for idle GPUs.

## Fix: one shared tool server per env worker

The InfraGym toolset is now taskset-scoped: `InfraToolset` takes a `vf.SharedToolsetConfig`, and
`InfraGymTaskset.toolsets` declares it, so each env worker starts one tool server for all its
rollouts. Every call still carries its rollout's state channel, and verifiers keeps concurrent
calls' states apart with a context variable. The tools hold no state of their own, so nothing they
compute changes. The config path moved from `env.taskset.task.tools` to `env.taskset.tools`.

Checks:
- 1,000 tests pass.
- Replaying 192 gold scripts through `vf-run` gives the same final world fingerprint for every
  task as the per-rollout server, at concurrency 8 and at 96, so the rollouts' states stay apart.
  All 192 episodes run without error, and mean reward is 0.995 (the one 0 is
  `batch_job/train/16`, the known duplicate-prompt replay).
- Local replay throughput: 41–45 s for 192 rollouts instead of 113–121 s; setup is 0.01 s instead
  of 3.1 s at concurrency 8. The remaining CPU is the null harness: verifiers runs its chat loop as
  one `uv` script process per rollout, which a harness cannot avoid.

Re-measured on Modal (`smoke-a0-v3`, same 32 CPUs and 16 workers, 6 steps × 64 rollouts):

| | before (`smoke-a0`, `-v2`) | after (`smoke-a0-v3`) |
|---|---:|---:|
| Train episodes per minute | about 43 | **125** |
| Setup per rollout (mean) | 66–194 s | 0.0–0.5 s |
| Tool calls per rollout (mean) | 32–87 s | 7–25 s |
| Model time per rollout (mean) | 4–18 s | 6–126 s (now the bottleneck) |
| vLLM requests running | 5–28 | 150–330 |
| Step-0 eval, 96 rollouts | 2m 37s – 3m 9s | 53 s |

Rollout time is now spent waiting on the model, which is where it should be. The rest of the run
agrees with the earlier two: 0 errored episodes out of 1,270, 44% zero-variance groups (all
all-fail), and mean train reward 0.18. Val outcome went 0.08 → 0.13 → 0.13 at steps 0, 3 and 6 on 12 tasks: noise at
this size.

**Pilot cost after the fix.** About 470 finished rollouts per 256-rollout step, at 125/min, is about
4 min per step: about 2 h for a 30-step pilot with evals and startup, **about $20 per arm**, the
original estimate. A larger batch keeps more requests in flight, so it may run a little faster per
rollout.

## A3 smoke (`smoke-a3b`, 2026-12-15, 3 steps × 64 rollouts)

The budget cap was raised to about $100 for this run and the four 30-step pilots.

- **Admin token.** The first try (`smoke-a3`, stopped during startup) got 401 from the control API.
  When no `PRIME_RL_ADMIN_TOKEN` is set, prime-rl's launcher makes a random one and gives the
  orchestrator only its digest, so a separate process cannot call the control API. `rl_modal.py` now sets the token
  for annealed arms before it starts the run and the scheduler, and the launcher uses it.
- **The schedule works.** Both updates were accepted and applied at the intended steps
  (`Applied config revision 1 from step 2: … ratio: 1e-06 -> 0.5 …`, then revision 2 from step 3:
  outcome 1.0, blend 1e-6), and new dispatches followed: at step 3, 112 of 168 in-flight rollouts
  were from `infragym-train`.
- **The trained λ lags the schedule by about 2 steps.** The orchestrator keeps 100–170 rollouts in
  flight or buffered for each 64-rollout batch, and batches are filled from older dispatches. All
  three smoke steps trained only on the blend source; the outcome rollouts were cancelled when the run ended.
  In a 30-step pilot this shifts the ramp by about 2 steps, so the last steps still carry a little
  partial credit. `rl_report.py` prints each source's share of trained groups per step, which is
  the λ actually used.
- 0/512 errored episodes, 0% zero-variance groups (partial credit separates every group), train
  reward 0.61 → 0.35 → 0.66. 7.2 min in the container.

## Pilots (2026-12-15, 30 steps × 256 rollouts, four arms in parallel)

**First launch (`pilot-a0`…`pilot-a3`): lost.** The runs were tied to the local `modal run` clients,
which died with the agent session after about 25 min (A0 at step 6, the others at 13–15). Relaunched
with `modal run --detach`.

**Second launch (`pilot-a0b`…`pilot-a3b`).** A2 finished all 30 steps in 55 min. A0, A1 and A3 got a
Modal cancellation signal at 23:11:01 UTC, all in the same second, with no error in the runs. Not
from the scripts; probably the workspace's credit running out or a stop from the dashboard. Checkpoints
are only written at the end of training, so none can be resumed.

| Arm | Steps | Zero-variance groups | Train outcome, first 5 → last 5 steps | Val outcome (step 0 → 10 → 20 → 30) |
|---|---|---|---|---|
| A0 outcome | 19 | 50% (602 all-fail, 11 all-pass) | 0.17 → 0.17 | 0.10 → 0.20 |
| A1 partial | 15 | (report failed: traces index missing) | (reward 0.55 → 0.56, partial) | 0.11 → 0.18 |
| A2 partial gated | 30 | 5% | 0.19 → 0.20 (0.21–0.29 at steps 28–30) | 0.14 → 0.16 → 0.20 → 0.21 |
| A3 annealed | 21 | 42% outcome source, 5% blend | 0.19 → 0.18 | 0.16 → 0.15 |

- **No arm's average training outcome rises clearly** in 15–30 steps. Val is 60 tasks × 4 rollouts and
  rises a little in A0, A1 and A2. Held-out stays at 0.00–0.03. The average hides opposite shifts by family:
  A0 learns to declare tasks infeasible and A2 learns never to. See `docs/m4-pilot-analysis.md`.
- **Partial credit removes zero-variance groups** (5% against 50% for A0), as designed, without raising
  the outcome so far.
- **A3:** by step 21 the outcome source was 31% of trained groups, against a schedule λ of about 0.31,
  so the effective λ is about where the 2-step lag predicts.
- 0 errored episodes in about 38,000 train rollouts.
- **Cost:** a 2× H100 container with 32 CPUs and 128 GB of memory bills about $11/hr, not $8. The pilot
  launches cost about $66 in total (Modal billing report).

## Cost

Three smoke runs, 44 min of 2× H100 with 24–32 CPUs: about $8 at Modal list prices, plus image
builds and CPU dry-runs (under $0.50). Within the $15 cap. All `infragym-rl` apps are stopped.
Run directories (configs, logs, metrics, traces, final checkpoints) are on the `infragym-rl` volume
under `smoke-a0/`, `smoke-a0-v2/` and `smoke-a0-v3/`.
