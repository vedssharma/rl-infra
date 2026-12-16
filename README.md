# rl-infra

Can a small language model learn to run cloud infrastructure well: serve a model under a latency
target and a budget, run a batch job by a deadline, and clean up after itself? And what kind of
reward teaches it best?

This repo has two connected projects:

- **Part A: InfraGym.** A [verifiers](https://github.com/PrimeIntellect-ai/verifiers) v1 environment
  where an agent provisions and serves models through MCP tools on a simulated Modal, Daytona and
  Vercel. A deterministic verifier checks correctness, latency, cost and cleanup. A small Qwen model is then
  trained with GRPO ([prime-rl](https://github.com/PrimeIntellect-ai/prime-rl)) to compare
  outcome-only reward against partial-credit reward.
- **Part B: DenseBench-Infra.** A training-free harness, in the style of
  [SignalBench](https://arxiv.org/abs/2603.17815), that measures how well dense step signals
  (process reward models, LLM-judge step scores, hindsight self-distillation) track Monte Carlo
  value estimates in multi-turn tool use, with terminal tasks as a second domain.

Both rest on one asset: **a deterministic simulator that can snapshot and fork its state at any
step**. That makes Part A's verifier exact and Part B's Monte Carlo rollouts cheap and
reproducible.

The full design, with decisions and per-milestone notes, is in [PLAN.md](PLAN.md).

## Research questions

| # | Question | Where |
|---|---|---|
| RQ1 | Can a small model (Qwen3-1.7B, with 4B as a check) learn multi-step cloud provisioning under SLO and budget limits with GRPO? | Part A, M4–M5 |
| RQ2 | Does partial-credit reward beat outcome-only reward on sample efficiency, final success, cost regret and cleanup? Does it invite reward hacking, and which kind? | Part A, M5 |
| RQ3 | In multi-turn tool use, which dense signal tracks the true value of a state best? | Part B, M6–M7 |
| RQ4 | Does a signal's offline correlation with Monte Carlo value predict how much it helps as a dense reward in GRPO? | M8, joins both parts |

## How InfraGym works

**Simulator** (`environments/infragym/infragym/sim/`). A simulated cloud with a clock, a cost
ledger billed to the second, seeded random streams, and `snapshot()` / `restore()`. The same
seed and actions always give the same world. Its parts:

- `perf.py`, an analytic serving model: GPU memory and KV cache, prefill and decode timing,
  autoscaling, Erlang-C queueing and cold starts under bursts. This is what makes the right
  configuration something to reason out rather than look up.
- `training.py`, which models fine-tuning throughput, memory, timeouts and checkpoints.
- Provider facades for Modal-like apps and jobs, Daytona-like sandboxes with a small shell, and
  Vercel-like projects.
- Injected faults: transient API errors, failed image builds, GPU preemption.

**Tools** (`tools.py`). There are 28 MCP tools with prefixes `modal_`, `daytona_`, `vercel_` and
`cloud_`. They cover deploying, scaling, load testing, quoting, listing resources, reading the bill
and submitting. One shared tool server runs per environment worker.

**Task families** (`tasks/`). Each family's constraints are set relative to the optimum that
`oracle.py` finds by exhaustive search, so tasks are feasible but not trivially so.

| Family | The agent must… |
|---|---|
| `serve_slo` | serve a model at a target RPS under a p95 latency target and a $/hr budget |
| `serve_burst` *(held out)* | the same under bursty traffic, where cold starts matter |
| `batch_job` | finish a batch inference job by a deadline within a total budget, then tear down |
| `finetune_job` | fine-tune by a deadline and within budget, through timeouts and preemption |
| `fullstack` | serve a model and wire a Vercel front end to it, keeping the API key server-side |
| `sandbox_eval` | run an eval suite in a sandbox in the background, report its score, delete the sandbox |
| `remediate` *(held out)* | fix a running app that misses its SLO and overspends, in place, without touching another team's app |
| `infeasible` | recognize that no configuration meets the constraints, and say so cheaply |

**Verifier** (`verifier.py`). A pure function of the final world that ignores anything the agent claims.
It checks correctness, a hidden load test, steady-state and total cost, cleanup of orphaned
resources, safety violations (deleting protected resources, exposing secrets) and infeasibility.

**Rewards** (`rewards.py`). Every reward comes from the same verifier report:

- `outcome`: 1 only if every check passes.
- `partial`: linear credit for correctness, latency, cost and cleanup, minus a penalty for safety
  violations.
- `partial_gated`: the same, but latency and cost credit require a correct answer, and doing
  nothing earns nothing. This closes the obvious hacks.
- `outcome_plus_partial_gated`: the sum of the two, used by arm A3.

## GRPO experiments (Part A)

| Arm | Reward | Purpose |
|---|---|---|
| A0 | `outcome` | the sparse baseline |
| A1 | `partial` | the naive dense version, expected to hack |
| A2 | `partial_gated` | the designed dense version |
| A3 | `outcome` + λ·`partial_gated`, λ annealed 1 → 0 | a common practical compromise |
| A4+ | `outcome` + the best dense signal from Part B | added in M8, answers RQ4 |

The main metric is held-out success rate, with bootstrap confidence intervals over tasks and seeds.
Other metrics are sample efficiency, cost regret, cleanup rate, infeasible-detection accuracy, a
reward-hack detector, and the fraction of GRPO groups with zero reward variance. That fraction is
the mechanism by which partial credit should help early on.

Every arm starts from the same SFT warm start (`sft-weak-s16`), a Qwen3-1.7B fine-tuned briefly on
oracle transcripts. The base model solved 0 tasks, so it needed a warm start. Training runs on one
Modal container with 2× H100: one GPU for vLLM inference, one for the trainer.

A3's λ can't reach the reward function, because the environment never sees the training step. So
A3 uses two training sources on the same tasks, one scored by `outcome` and one by
`outcome_plus_partial_gated`. `scripts/anneal.py` shifts the share of groups between them during
the run, through the orchestrator's live config API.

## Part B: DenseBench-Infra

Part B scores dense signals against reference value labels:

- **Labels:** Monte Carlo estimates of V(s), Q(s, a) and advantages. Each comes from K rollouts
  continued from a snapshot of the world at each step, with a split-half noise ceiling.
- **Signals scored:**
  - off-the-shelf process reward models, and one trained in-domain;
  - LLM-judge step scores, with prompt variants and several backbone sizes;
  - hindsight self-distillation (log-ratios and relabelling);
  - simple baselines;
  - a learned critic.
- **Metrics:** within-task rank correlation, sibling-action accuracy, mistake-detection AUROC,
  calibration, and a quality-versus-cost frontier.
- **Second domain:** terminal tasks (Harbor / Terminal-Bench style), at smaller scale.

## Milestones

| M | Deliverable | Exit check | Status |
|---|---|---|---|
| M0 | Repo scaffold; world, clock, ledger; snapshot/restore; Modal-like provider | determinism and snapshot tests pass | ✅ done |
| M1 | Perf model, pricing, three providers, toolset, `serve_slo` and `batch_job`, oracle | oracle solves every feasible task; `vf-validate` passes | ✅ done |
| M2 | Verifier, reward variants, remaining families, faults, adversarial tests | gold scores 1.0, adversarial 0, hacks flagged | ✅ done |
| M3 | Baselines: an API model and base Qwen3-1.7B | base pass@8 in the 5–60% band | ✅ done; gate failed, fixed by an SFT warm start |
| M4 | prime-rl configs; a short pilot per arm | rewards rise in the pilot; zero-variance fraction logged | 🟡 stack works; pilots partly run |
| M5 | Full sweep: A0–A3 × 3 seeds on 1.7B, plus a 4B check | RQ1 and RQ2 answered, with CIs and hack analysis | ⬜ |
| M6 | Prefix collection; MC value labels with a noise ceiling | split-half reliability ≥ 0.8 | ⬜ |
| M7 | Signal implementations and scoring; terminal domain | RQ3 table and cost frontier | ⬜ |
| M8 | Dense-signal GRPO arms; offline-vs-online analysis; write-up | RQ4 plot and report | ⬜ |

### Where things stand

- **M2:** 979 tests pass. Gold solutions score 1.0 on every family under every reward, adversarial
  trajectories score 0, and hacks are flagged.
- **M3** ([docs/m3-baselines.md](docs/m3-baselines.md)): base Qwen3-1.7B solves 0 of 59 training
  tasks at pass@8. DeepSeek V4 Flash reaches pass@1 0.28, so the tasks are solvable.
- **SFT warm start** ([docs/m4-sft-warmstart.md](docs/m4-sft-warmstart.md)): a full SFT run
  overshoots the gate band, with pass@8 at 0.80. `sft-weak-s16` (16 steps) lands inside it: pass@1 0.15,
  pass@8 0.37.
- **M4** ([docs/m4-grpo-smoke.md](docs/m4-grpo-smoke.md)): the prime-rl stack runs end to end with
  no errored episodes, and A3's λ schedule works on a live run.
  - In 30-step pilots (only A2 finished all 30 steps), partial credit cuts zero-variance groups
    from 50% to 5%.
  - The average outcome stays flat, but by family the arms learn opposite hacks
    ([docs/m4-pilot-analysis.md](docs/m4-pilot-analysis.md)). Outcome reward learns to declare tasks
    infeasible, and `partial_gated` learns never to, while it improves on most feasible families.
  - The turn limit is now 48, up from 32, with a 24,576-token context, because `sandbox_eval` hit the
    old limit. Next, before M5: report per-family metrics and fix the sweep's budget.

## Repository layout

```
PLAN.md                        design, decisions and milestone notes
environments/infragym/         the verifiers v1 taskset package (uv workspace member)
  infragym/sim/                simulator: world, perf model, training model, providers
  infragym/tools.py            MCP toolset
  infragym/tasks/              task families and the task schema
  infragym/oracle.py           exhaustive solver: feasibility, optimal cost, gold solutions
  infragym/verifier.py         deterministic checks -> VerifierReport
  infragym/rewards.py          reward variants and hack flags
  infragym/taskset.py          the vf.Taskset and its config
  infragym/trajectories.py     gold solutions as tool-calling transcripts
  tests/
configs/                       vf-run eval configs (API model, Qwen, held-out overlay, SFT replay)
configs/rl/                    prime-rl configs: base, smoke overlay, arms A0–A3
scripts/                       Modal launchers, the A3 scheduler, SFT data and report tools
docs/                          per-milestone write-ups and analyses
```

## Getting started

Requires Python 3.13 and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
```

```bash
uv run pytest -q
```

```bash
uv run vf-validate infragym -n 50 --runtime.type subprocess
```

Evaluate a model on the training families, or on the held-out families by adding the overlay
config:

```bash
uv run vf-run @ configs/eval-api.toml
```

```bash
uv run vf-run @ configs/eval-api.toml @ configs/heldout.toml
```

```bash
uv run python scripts/eval_report.py outputs/<run-dir>
```

### GPU work on Modal

These scripts need a Modal account and cost money. Each script's docstring gives its cost bounds.

| Script | What it does |
|---|---|
| `scripts/serve_qwen_modal.py` | serves Qwen3-1.7B, or an SFT checkpoint, with vLLM for evals |
| `scripts/make_sft_data.py`, `scripts/replay_server.py` | build the SFT warm-start data from gold solutions |
| `scripts/sft_modal.py` | runs SFT on one H100 |
| `scripts/rl_modal.py` | runs a GRPO arm on 2× H100 (a dry run, a 3-step smoke test, or a pilot) |
| `scripts/rl_report.py` | summarizes a GRPO run: reward per step, zero-variance groups, evals |
| `scripts/trace_report.py` | breaks a GRPO run down by task family, from its rollout traces |

```bash
uv run modal run scripts/rl_modal.py --arm a0-outcome --smoke --dry-run-only
```

```bash
uv run modal run --detach scripts/rl_modal.py --arm a2-partial-gated --run-name pilot-a2
```

```bash
uv run python scripts/rl_report.py pilot-a2
```

Use `--detach` for real runs, so they keep going if the local client exits. A 2× H100 container
bills about $11/hr.
