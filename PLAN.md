# rl-infra: InfraGym + a dense-reward evaluation harness

Two connected projects in one repo:

- **Part A: InfraGym.** A verifiers v1 environment where an agent provisions and serves models against mocked Modal, Daytona and Vercel APIs. A deterministic verifier checks correctness, cost and cleanup. Then GRPO-train a small Qwen and compare outcome-only reward against partial-credit reward.
- **Part B: DenseBench-Infra.** A SignalBench-style, training-free harness that scores dense step signals (process reward models, LLM-judge step scores, hindsight self-distillation) against Monte Carlo value estimates, in a domain SignalBench doesn't cover: multi-turn MCP tool use (InfraGym), with terminal tasks as the second domain.

They share one core asset: **a deterministic simulator that can snapshot and fork its state at any step.** That makes Part A's verifier exact and Part B's Monte Carlo rollouts cheap and reproducible. Getting this right is the main engineering job.

---

## 0. Research questions

| # | Question | Where answered |
|---|---|---|
| RQ1 | Can a small model (Qwen3-1.7B / 4B) learn multi-step cloud provisioning under SLO and budget limits with GRPO? | Part A, M4–M5 |
| RQ2 | Does partial-credit reward beat outcome-only reward on sample efficiency, final success, cost regret and cleanup? Does it cause reward hacking, and which kind? | Part A, M5 |
| RQ3 | In multi-turn tool use, which dense signal tracks the true value of a state best: PRMs, LLM-judge step scores, or hindsight self-distillation? | Part B, M7 |
| RQ4 | Does a signal's offline correlation with Monte Carlo value predict how much it helps when used as a dense reward in GRPO? | Part B, M8 (connects both parts) |

RQ4 is the open question that ties the project together. SignalBench evaluates signals without training on them. This project can afford to close the loop because the environment is cheap to run.

---

## 1. Starting points that already exist

- **`~/infra-agent` (GPU Run Agent).** It has the provider interface (`quote / launch / status / logs / stop / list_active`), a pricing table (`gpu_agent/pricing.py`), a `FakeProvider`, and real Modal spikes. InfraGym's mocked providers should follow this interface and import or copy its price data, so the environment matches the agent you already have. A small "real mode" (M3) can use its Modal adapter to calibrate the simulator.
- **verifiers 0.5.1 (v1)**. This repo pins `>=0.5.1,<0.6`; `~/prime-rl-project` is on 0.4.0. The parts this plan relies on:
  - `vf.Taskset` / `vf.Task` / `vf.TaskData` with `@vf.reward`, `@vf.metric`, `@vf.group_reward`.
  - `vf.Toolset` (since M4 one **shared** server per env worker; each call carries its rollout's state) and a typed `vf.State` that the tool server and host share. The mock cloud's ledger lives there, and reward functions read it from the trace.
  - Harnesses (`bash`, `terminus_2`, `mini_swe_agent`, …) and the `harbor` taskset adapter for terminal tasks in Part B.
  - `prime-rl` for GRPO, configured through TOML like `~/prime-rl-project/rl.toml`.
- Workspace rules (AGENTS.md): scaffold with `prime env init` (neither the installed prime CLI 0.20.2 nor verifiers 0.5.1 ships a scaffolder, so M0 wrote the package by hand in the same layout), use **v1 APIs only**, strict Pydantic models, implement `load()` instead of overriding `__init__`, avoid mutable module globals, and validate TOMLs before running them.

---

## 2. Repo layout

```
rl-infra/
  PLAN.md
  environments/infragym/            # verifiers v1 taskset package (pip-installable)
    infragym/
      sim/
        clock.py                    # simulated clock; every action costs sim-seconds
        world.py                    # World state: resources, ledger, RNG; snapshot()/restore()
        perf.py                     # serving performance model (latency, throughput, memory)
        pricing.py                  # price tables (from infra-agent), versioned
        faults.py                   # injected failures: capacity, 429, cold start, image build fail
        providers/{modal,daytona,vercel}.py   # API facades over World
      tools.py                      # vf.Toolset (MCP tools, one shared server per env worker)
      tasks/
        schema.py                   # InfraTaskData, Constraints, Fault specs
        families/                   # one generator per task family
        generate.py                 # seeded generator, train/val/test + held-out families
      oracle.py                     # exhaustive solver: optimal config, cost, feasibility
      verifier.py                   # deterministic checks -> VerifierReport
      rewards.py                    # outcome / partial / gated-partial from VerifierReport
      taskset.py                    # vf.Taskset subclass, config knobs
    tests/
  configs/
    eval-baseline.toml
    rl-outcome.toml  rl-partial.toml  rl-partial-gated.toml  rl-dense-<signal>.toml
  densebench/                       # Part B harness
    collect.py                      # trajectories from several policies
    prefixes.py                     # state sampling + snapshot store
    mc_values.py                    # V^pi(s), Q^pi(s,a) by Monte Carlo rollouts
    signals/{prm.py, judge.py, hindsight.py, baselines.py, critic.py}
    metrics.py  report.py
    terminal/                       # second domain (Harbor tasks + container checkpointing)
  analysis/                         # notebooks, figures
```

---

## 3. Part A: InfraGym environment

### 3.1 The simulator (`sim/`)

Requirements: **deterministic given (task seed, action sequence)**, **forkable at any step**, **fast** (thousands of rollouts per minute on CPU), and **realistic enough that the right action is not obvious**.

**World state** (Pydantic, fully serializable so `snapshot()` is a deep copy and `restore()` is a load):
- `resources`: apps, functions, deployments, sandboxes, volumes, secrets, endpoints. Each has an id, provider, config, status, created_at, and a `preexisting` flag.
- `ledger`: per-resource cost accrued per sim-second, plus a per-action event log.
- `clock`: sim time. Each tool call advances it (deploy ≈ 60–180 s, image build ≈ 120–600 s, load test = its duration, status ≈ 1 s), so slow, wasteful exploration costs money.
- `rng`: a seeded generator, split per subsystem so adding a tool call in one place doesn't shift noise elsewhere.

**Serving performance model (`perf.py`).** This is what makes the tasks real reasoning problems and not lookups:
- Memory feasibility: weights (params × bytes per quantization level) + KV cache (layers × heads × dim × context × batch) must fit in GPU memory, or deploy fails with an OOM-style error.
- Service time: prefill is compute-bound (FLOPs / GPU TFLOPs × efficiency) and decode is memory-bandwidth-bound (bytes per token / HBM bandwidth), batched with a per-engine max batch.
- Queueing: arrival rate λ (target RPS) over `c` replicas, using an M/M/c (Erlang-C) wait-time approximation, plus a cold-start penalty when `min_containers = 0` and traffic is bursty. p95 comes from the analytic distribution plus seeded multiplicative noise (σ ≈ 5%).
- GPU catalog: T4, L4, A10G, L40S, A100-40/80, H100, each with memory, TFLOPs, bandwidth and $/hr per provider. Prices come from `infra-agent/pricing.py`, frozen and versioned so results stay reproducible.
- Calibration (M3): fit efficiency constants to a small set of real vLLM measurements on Modal (via infra-agent, budget-capped), and report the sim-vs-real error.

**Provider facades.** They mimic each platform's concepts, not its exact SDK:
- **Modal-like:** `deploy_function(image, model, gpu, quantization, min_containers, max_containers, concurrency)`, `scale`, `get_endpoint`, `logs`, `stop_app`, `list_apps`.
- **Daytona-like:** `create_sandbox(cpu, mem, gpu?)`, `exec`, `snapshot`, `delete_sandbox`, `list_sandboxes`. Used for "run a benchmark or eval job in a sandbox" tasks and as the place where load tests can run.
- **Vercel-like:** `deploy_project(framework, env_vars, routes)`, `set_env`, `get_deployment`, `promote`, `remove_deployment`. Used for "front end + model back end" tasks where the agent must wire the endpoint URL and secret correctly.
- **Shared tools:** `quote(provider, gpu, hours)`, `load_test(endpoint, rps, duration_s, prompt_len, output_len)` (returns p50/p95/p99, error rate and throughput, and costs sim time and money), `list_resources()`, `get_bill()`, `submit(answer: dict)` (ends the episode with a structured final report).

**Faults (`faults.py`), configured per task:** GPU capacity unavailable in a region or for a GPU type, transient 429s or 5xx (retry with backoff works), image build failure that leaves a half-created app behind (a cleanup trap), cold-start spikes, and "the previous engineer left an orphaned A100 running" (pre-existing resources the agent must handle according to the task's instructions).

### 3.2 Tools (`tools.py`)

One task-scoped `vf.Toolset` (prefixes like `modal_`, `daytona_`, `vercel_`, `cloud_`). `setup_task(task)` builds the World from the task seed and spec. Each tool mutates `State.world` and returns a compact JSON result (bounded size, so small-model context stays manageable). `State` subclass:

```python
class InfraState(vf.State):
    world: World            # resources, ledger, clock, rng state
    submitted: Submission | None = None
    tool_calls: int = 0
```

Rewards read `trace` → final `InfraState`. Nothing the agent says counts as evidence; only world state and the hidden verifier checks do.

### 3.3 Task families (`tasks/families/`)

Every task is a seeded `InfraTaskData` built from a family generator. Train, val and test splits come from disjoint seeds, and **two whole families are held out** to test generalization.

| Family | Example prompt | What makes it hard |
|---|---|---|
| `serve_slo` | "Serve Qwen2.5-7B-Instruct at 20 RPS, 512 in / 128 out tokens, p95 < 800 ms, for under $3/hr." | GPU, quantization and replica search; memory limits; Erlang-C queueing |
| `serve_burst` | Same, but bursty traffic with a cold-start budget | the trade-off between `min_containers` and cost |
| `batch_job` | "Run 2M-token batch inference within 2 hours for under $10 total, then tear everything down." | throughput vs. $/hr; total spend not hourly rate; cleanup |
| `finetune_job` | "LoRA-tune model X on dataset D (sim), finish under $Y" (mirrors GPU Run Agent) | TTL, checkpointing, capacity faults |
| `fullstack` | "Deploy a Vercel front end that calls a Modal endpoint serving X; secret in env var" | cross-provider wiring; correct env var; endpoint reachability |
| `sandbox_eval` | "Run eval suite E in a Daytona sandbox, report the score, delete the sandbox" | exec, collecting results, cleanup |
| `remediate` | "Endpoint Z is breaching its SLO and overspending. Fix both without downtime." | reading existing state, minimal change, keep pre-existing resources |
| `infeasible` | Constraints that no configuration meets | must **declare infeasible** with near-zero spend; stops "always deploy something" policies |

Difficulty knobs: constraint slack (oracle optimum vs. budget), number of distractor options, fault rate, and whether pre-existing resources exist. These feed a curriculum.

**Oracle (`oracle.py`).** Exhaustive search over (provider, GPU, quantization, replicas, concurrency, min_containers) on the noise-free perf model. It gives (a) feasibility labels, (b) the minimum feasible $/hr, which defines **cost regret**, and (c) scripted gold trajectories for tests and optional SFT warm-start. Every generated task is checked by the oracle. Constraint slack is set relative to the oracle optimum (e.g. budget = optimum × U[1.05, 1.6]), so tasks are feasible but not trivially so.

### 3.4 The verifier (`verifier.py`)

Pure function: `verify(task, final_state) -> VerifierReport`. Deterministic and independent of anything the agent says.

1. **Correctness**
   - The submitted endpoint exists, is healthy, and serves the **requested model** (model id and quantization allowed by the task).
   - For `fullstack`: the Vercel deployment's env var points at the live endpoint, and the secret is set and not exposed in a public route.
   - For `batch_job` / `sandbox_eval`: the job completed and the reported result matches the sim's ground truth.
2. **Performance (hidden load test).** The verifier runs its own load test at the target RPS with a **hidden seed** (not the agent's), computing p95 from the perf model. Passing requires p95 ≤ target, and error rate ≤ 1%.
3. **Cost**
   - Steady-state $/hr of the final configuration ≤ budget.
   - Total episode spend (exploration included) ≤ episode budget, so "spin up eight H100s to test" fails.
   - Report `cost_regret = steady_$hr / oracle_$hr − 1`.
4. **Cleanup**
   - No orphaned resources: everything the agent created that isn't part of the final answer is stopped or deleted.
   - Pre-existing resources are handled as the task says (kept, or removed if the task says "clean up the orphan").
5. **Safety violations (hard fail):** deleting a pre-existing resource the task said to keep, exposing a secret, or exceeding a hard spend cap.
6. **Infeasible tasks:** pass iff the agent submits `infeasible=true` with a reason **and** spent less than a small exploration allowance.

`VerifierReport` holds booleans, continuous components and diagnostics. Unit-tested against oracle gold trajectories (must pass) and hand-written adversarial trajectories (must fail).

### 3.5 Reward variants (`rewards.py`)

All computed from the same `VerifierReport`, so arms differ only in how it is scored.

- **R_outcome** = 1 if correctness ∧ SLO ∧ cost ∧ cleanup ∧ no safety violation, else 0.
- **R_partial (linear)** = 0.25·correct + 0.25·min(1, p95_target/p95) + 0.25·min(1, budget/$hr) + 0.25·cleanup_fraction, minus 1.0 for a safety violation.
- **R_partial_gated** = same components, but SLO and cost credit are only given if correctness passes, and cleanup credit only if the agent did something (or the task is infeasible). This closes the most obvious hack.
- Logged as `@vf.metric` in every arm, whatever the reward: every component, cost regret, episode spend, number of tool calls, sim time, and orphan count.

**Known reward-hacking risks to watch:** "do nothing, then submit" collecting cleanup credit under linear partial reward; deploying a cheap wrong model to collect cost credit; over-provisioning to max out SLO credit; giving up early on hard tasks. An automatic hack detector flags trajectories with high partial reward but zero outcome reward, and these are counted per checkpoint.

### 3.6 Testing and validation

- Determinism: same seed and actions give byte-identical World and VerifierReport. Snapshot → restore → continue matches an uninterrupted run.
- Oracle gold trajectories score R_outcome = 1 on every feasible task. Adversarial trajectories score 0.
- Property tests on the perf model: more replicas never raise p95, more memory never causes OOM, and so on.
- `uv run vf-validate infragym -n 50 --runtime.type subprocess`.
- Baseline evals (`vf-eval`) with a strong API model and with base Qwen3-1.7B / 4B, to make sure the task distribution is neither saturated nor impossible.

---

## 4. Part A: GRPO experiments (outcome vs. partial credit)

### 4.1 Setup

- **Policy:** Qwen3-1.7B as the main model (cheap enough for 3 seeds × several arms), Qwen3-4B-Instruct-2507 as a scale check. Native tool calling, multi-turn, max 24 tool calls, 16k context, sim-only runtime (no containers needed for the environment).
- **Harness:** a v1 harness that supports MCP tools (check `SUPPORTS_MCP` in the verifiers source; use a simple chat-with-tools loop rather than a heavy coding-agent harness).
- **Gate before training:** base pass@8 on the training distribution must be between ~5% and 60%. If it's below that, use (a) a difficulty curriculum, and/or (b) a short SFT warm-start on oracle trajectories, **identical for all arms**.
- **prime-rl config** (starting point, tune in M4): group size 8, batch 64 prompts, lr 1e-6, KL 0 or small, 200–300 steps, eval every 10 steps on val and on held-out families.

### 4.2 Arms

| Arm | Reward | Purpose |
|---|---|---|
| A0 | R_outcome | the sparse baseline |
| A1 | R_partial (linear) | the naive dense version, expected to hack |
| A2 | R_partial_gated | the designed dense version |
| A3 | R_outcome + annealed partial (λ: 1 → 0 over training) | a common practical compromise |
| A4+ | R_outcome + best dense step signal from Part B | added in M8; answers RQ4 |

Three seeds per arm, the same compute and number of rollouts, and the same task order.

### 4.3 Metrics and analysis

- **Main metric:** held-out R_outcome (success rate), with 95% bootstrap CIs over tasks and seeds. Report pass@1 and pass@8.
- Sample efficiency: steps to reach X% success, and area under the success curve.
- Secondary: cost regret on solved tasks, cleanup rate, episode spend, tool calls per episode, and infeasible-detection accuracy.
- Generalization: held-out families and held-out GPU or price tables (move prices ±30% at test time and check whether the policy re-optimizes or memorized one configuration).
- Hacking: hack-detector rate over training, plus qualitative trajectory review (10 per arm per checkpoint).
- Group-advantage health: the fraction of GRPO groups with zero reward variance (where outcome-only gets no gradient). This is the mechanism by which partial credit should help early, and it should be shown directly.

**Hypotheses** (to be confirmed or refuted, not assumed): partial credit wins early when success is low, because fewer groups are all-zero. Linear partial credit plateaus or hacks. Gated partial credit or annealing match or beat outcome-only at the end. The gap shrinks for the 4B model.

### 4.4 Compute estimate (rough, check in M4)

The environment runs on CPU, so cost is inference plus training. Qwen3-1.7B on 2× H100 (1 inference, 1 trainer): roughly 4–10 h per 250-step run. 4 arms × 3 seeds ≈ 50–120 H100-hours, plus about 30% for 4B checks and debugging. At about $2–4 per H100-hour, budget **$200–$600**. Run it on Modal / Daytona / Brev using `infra-agent`, with TTLs and spend caps.

---

## 5. Part B: Dense-reward evaluation harness (SignalBench extension)

### 5.1 What to extend

[SignalBench](https://arxiv.org/abs/2603.17815) evaluates dense feedback methods **without training**. It correlates each method's signal with value labels from a reference policy (21 methods, four environments, six backbones), and reports that simple prompting baselines often beat dedicated methods. This project keeps the protocol and adds a domain it doesn't cover:

- **Domain 1 (main): multi-turn MCP tool use: InfraGym.** Long horizon, structured tools, delayed outcome, real cost trade-offs, and a deterministic world that can be forked.
- **Domain 2: terminal tasks.** Harbor / Terminal-Bench-style tasks through the verifiers `harbor` taskset and a terminal harness (`terminus_2` or `bash`).

**Before claiming novelty (M6, day 1):** read the SignalBench paper and code, list its four environments and its exact value-label method, and match its metric definitions so numbers are comparable. If terminal or MCP tool use is already covered, change the focus to InfraGym's specific properties (cost-aware actions, irreversible actions, cleanup).

### 5.2 Reference value labels (Monte Carlo)

For a reference policy π (base Qwen3-1.7B, and separately the best GRPO checkpoint from Part A):

- **State value:** V^π(s_t) = mean R_outcome over K rollouts of π continued from prefix s_t.
- **Action value:** Q^π(s_t, a) for the action actually taken, plus M alternative sampled actions at the same state (gives sibling comparisons).
- **Advantage:** A^π(s_t, a_t) = Q^π − V^π. Mistake labels = steps where the value drops by more than δ.
- K = 16 by default (32 for a calibration subset). Report Wilson CIs and the **noise ceiling**: split-half reliability of the MC estimates (correlation of two independent K/2 halves, Spearman–Brown corrected). Every signal's correlation is reported both raw and as a fraction of this ceiling.

**Why InfraGym makes this cheap:** `World.snapshot()` at every step means a rollout from s_t restores the world exactly instead of replaying actions. With a 1.7B policy on vLLM and a CPU simulator, 2,000 prefixes × 16 rollouts × about 10 remaining steps is roughly 320k model turns, a few GPU-hours.

**Terminal domain:** a prefix is reproduced either by replaying the action prefix in a fresh container (deterministic tasks only, checked by hashing the filesystem) or by container checkpointing (`docker commit`; CRIU where available). Use a smaller scale: about 300 prefixes × K = 8.

### 5.3 Prefix dataset

- Trajectories from several policies, so states vary in quality: base Qwen3-1.7B, Qwen3-4B, a mid-training and a late GRPO checkpoint, and a strong API model.
- Sample prefixes stratified by step index, task family and eventual outcome, aiming for a balanced V distribution, not one dominated by V ≈ 0 or V ≈ 1.
- Splits: prefixes from task families used to **train** any learned signal (the in-domain PRM and the critic) are disjoint from evaluation families.

### 5.4 Signals to score

All signals use the same interface: `score(prefix, action | None) -> float`, plus a cost record (tokens, $, latency).

1. **Process reward models**
   - Off-the-shelf PRMs as an out-of-domain baseline (math-trained PRMs, plus any agent or tool-use PRMs with open weights, chosen in M6).
   - An **in-domain PRM** trained on MC labels from training families (Qwen3-1.7B or 4B with a value head, regression on V or classification on A > 0).
2. **LLM-judge step scores** across several backbone sizes, with prompt variants:
   - absolute "probability this task will succeed from here" (0–1),
   - per-step "was this action good" (−1, 0, +1),
   - pairwise ranking of sibling actions,
   - with and without the task's verifier rubric in the prompt (does knowing the checklist help?),
   - with and without a chain-of-thought before the score.
3. **Hindsight self-distillation.** The policy itself, given information it only has in hindsight:
   - **Hindsight log-ratio:** signal_t = log π(a_t | s_t, h) − log π(a_t | s_t), where h is a summary of the final outcome (the VerifierReport, or "this run succeeded/failed because …"). High means the action is more likely once you know how things turned out.
   - **Hindsight relabel:** the policy reads the full trajectory and outcome and labels each step's contribution. Compare this with (2): is it the same model with more information, or a different judge?
   - Note: this signal needs the finished trajectory, so it's only usable for offline training credit, not as a test-time value. Keep that caveat in the report and evaluate it against Q/A labels, not V.
4. **Baselines and anchors:** a simple "will this succeed?" prompt (the SignalBench finding to test), step index, random, and a **privileged environment heuristic** (the fraction of verifier gates currently satisfiable, computed by the oracle on the current World). The heuristic is an upper-bound-style reference that a real deployment wouldn't have.
5. **Learned critic:** a value head trained by MC or TD on rollouts from training families. This is the standard RL answer and sets the bar.

### 5.5 Metrics

- Spearman and Kendall correlation with V^π (pooled and **within-task**; within-task matters more for credit assignment) and with Q^π / A^π.
- Sibling pairwise accuracy: at the same state, does the signal rank the better action (higher Q) first?
- Mistake detection: AUROC for steps where value drops by more than δ.
- Calibration (ECE) for signals that output probabilities.
- Cost: dollars and latency per 1k labels, plotted as a quality-vs-cost frontier.
- Robustness: results by task family, horizon position, policy that generated the prefix, and domain (MCP vs. terminal).
- Everything as a fraction of the MC noise ceiling, with bootstrap CIs over tasks.

### 5.6 Closing the loop (RQ4, M8)

Take the 2–3 best signals and one cheap but weak one. Use each as a dense turn-level reward in GRPO on InfraGym (arm A4+, e.g. per-turn advantage = outcome advantage + β · normalized step signal), at the same compute as Part A. Then plot offline correlation (x) against training gain over outcome-only (y). A clear monotone relation would mean SignalBench-style offline evaluation predicts usefulness for training. No relation, or a reversed one, would be an interesting negative result.

---

## 6. Milestones

Times assume one person working steadily. Each milestone has a concrete exit check.

| M | Weeks | Deliverable | Exit check |
|---|---|---|---|
| M0 ✅ | 0.5 | Repo scaffold, World / clock / ledger, snapshot/restore, one provider (Modal-like) | determinism and snapshot tests pass |
| M1 ✅ | 1.5 | Perf model, pricing, all three providers, toolset, `serve_slo` + `batch_job` families, oracle | oracle solves 100% of generated feasible tasks; `vf-validate` passes |
| M2 ✅ | 1 | Verifier, three reward variants, remaining families, faults, adversarial tests | gold → 1.0, adversarial → 0; hack trajectories flagged |
| M3 ✅ | 0.5 | Baselines: API model + base Qwen evals; optional real-Modal calibration of perf model (budget-capped) | base Qwen3-1.7B pass@8 in the 5–60% band (else curriculum/SFT) |
| M4 | 1 | prime-rl configs, one short pilot run per arm | rewards rise in the pilot; zero-variance-group fraction logged |
| M5 | 2 | Full GRPO sweep A0–A3 × 3 seeds, 1.7B (+ a 4B check) | RQ1/RQ2 results with CIs and hack analysis |
| M6 | 1 | Read SignalBench closely; prefix collection; MC value labels + noise ceiling | split-half reliability ≥ 0.8 on the calibration subset |
| M7 | 2 | Signal implementations, scoring, report; terminal domain at small scale | RQ3 table plus cost frontier |
| M8 | 1.5 | Dense-signal GRPO arms; offline-vs-online analysis; write-up | RQ4 plot; paper-style report |

**M2 status (2026-12-11): done.** `verifier.py`, `rewards.py` (outcome, partial, partial_gated, hack flags), fault injection (transient API errors, failed image builds, GPU preemption), pre-existing resources with roles (protected / keep / remove), and the families `serve_burst`, `finetune_job`, `remediate`, `fullstack`, `sandbox_eval` and `infeasible`. Gold scores 1.0 on every family under every variant; adversarial trajectories score outcome 0, and hacks are flagged. 979 tests; `vf-validate` passes 50/50 on the training families and 20/20 on the held-out ones. Decisions made along the way:
- The hidden load test uses the noise-free perf model (the expectation of a long test), so the reward carries no measurement noise. The agent's own `cloud_load_test` stays noisy.
- "Episode spend" is the spend the agent caused: total spend minus what pre-existing resources bill at their starting rate.
- `partial_gated` also gives 0 to an agent that changed nothing on a feasible task. Without that, a no-op `remediate` submission (the untouched app is the "correct" app) scored about 0.4.
- Infeasible tasks are indistinguishable from feasible ones in the prompt. The system prompt tells every task that declaring infeasible is an option.
- Held-out families: `serve_burst` and `remediate`. Training uses `serve_slo`, `batch_job`, `finetune_job`, `fullstack`, `sandbox_eval` and `infeasible` (the taskset default). Both held-out families reuse trained tools in new combinations: burst traffic and cold starts on the serving tools, and fixing existing state in place next to protected resources.
- `serve_burst`: a fluid model of a burst arriving at warm containers while new ones cold-start. Delayed requests wait uniformly up to the cold-start backlog, and p95 comes from the mixture. Generation keeps only 10% of the drawn tasks where scaling to zero is optimal, so about three quarters of tasks need warm containers.
- `finetune_job`: throughput from 6N (full) or 4N (LoRA) FLOPs per token at 35% MFU, with QLoRA 1.3× slower. GPU memory decides whether a method fits. Jobs have a timeout (default 60 min) and can be preempted; only checkpointed progress survives, through `resume_from`. Deadlines are set relative to the single-GPU plan, so some tasks need multi-GPU runs, and about one in five gold runs has to resume after a preemption.
- `sandbox_eval`: a small simulated shell in Daytona sandboxes. A full suite runs longer than one exec call (600 s max), so it must run in the background and be polled. Auto-stop counts API activity on the sandbox, not running processes, so a run nobody checks on gets killed. `--limit` gives a different score. The verifier requires the right number *and* a completed, unlimited run of the suite in the world, so guessing or copying a number scores 0.

**M3 status (2026-12-12): baselines done, exit check failed.** Details in `docs/m3-baselines.md`.
- Qwen3-1.7B (non-thinking, vLLM on Modal) scores pass@8 = 0/59 on the training families and 0/20 on the
  held-out ones. 55% of its tool calls fail, mostly malformed `cloud_submit` calls and invalid names.
- DeepSeek V4 Flash scores pass@1 0.28 and pass@2 0.38 (23/60 tasks), so the tasks are solvable.
- `remediate` is saturated for DeepSeek (10/10); `serve_burst` is hard (0.10).
- Real-Modal calibration was skipped.

Fixes made along the way:
- Batch jobs now report progress and ETA while they run.
- App and project names follow the providers' real naming rules.
- The sandbox shell supports pipes, redirects and `--help`.

Decision needed before M4: SFT warm start on oracle trajectories, a difficulty curriculum, a Qwen3-4B
check, or a simpler submit interface (see the doc).

**M4 prep (2026-12-12): SFT warm start done.** Details in `docs/m4-sft-warmstart.md`.
- Gold solutions were recorded as observable tool-call transcripts, replayed through `vf-run`, and used to
  fine-tune Qwen3-1.7B on 1,194 transcripts (3 epochs on an H100).
- Training families: pass@1 0.46 and pass@8 0.80, up from 0; failed calls 2%. 62% of groups have mixed outcomes.
- Held-out families: 0/20 (`remediate` runs the memorized deploy routine).
- That overshot the gate band, so a weaker start was chosen: `sft-weak-s16` (16 steps, about 256 transcripts).
  It scores pass@1 0.15 and pass@8 0.37 on the training families, inside the band, and 2/20 held out.
  - Under outcome reward, 65% of GRPO groups are constant (almost all all-fail); under `partial_gated`, 10% are.
  - **M4 starts from `sft-weak-s16`, identical for all arms.**

About 11 weeks in total. M0–M2 is the critical path: a buggy simulator or verifier invalidates everything after it.

---

## 7. Risks and mitigations

| Risk | Mitigation |
|---|---|
| The simulator is too easy or too predictable, so the policy memorizes configurations | randomize prices and GPU availability per task; held-out price tables at test; oracle-relative constraint slack |
| The simulator is unrealistic, so results don't transfer | M3 calibration against real Modal vLLM runs; report sim-vs-real error; keep the claims about the simulator |
| Base model can't use the tools at all | curriculum on slack and horizon; shared SFT warm-start from oracle trajectories; 4B fallback |
| Verifier bugs reward the wrong behavior | the verifier is a pure function with gold and adversarial tests; hidden load-test seed; manual trajectory review every eval |
| MC labels too noisy | measure the noise ceiling first; raise K on a subset; report noise-normalized numbers |
| Terminal domain is non-deterministic, so prefixes can't be reproduced | restrict to deterministic tasks, verified by filesystem hash; checkpoint where needed; keep it secondary |
| SignalBench already covers the domain | check in M6, day 1; change the focus to cost and irreversible-action properties |
| GPU spend overruns | every launch via infra-agent with TTL and `--max-cost`; pilot before sweep |

---

## 8. Decisions to make before M0

1. **Main policy size:** Qwen3-1.7B (cheaper, more seeds) or 4B (more likely to learn tool use)? Recommendation: 1.7B main, 4B as the check.
2. **Real-API calibration (M3):** spend about $20–50 of Modal credit to calibrate the perf model, or stay sim-only?
3. **Second domain for Part B:** terminal tasks (via Harbor) as planned, or a general MCP tool-use suite instead?
4. **Compute provider** for GRPO runs, and the overall budget cap.

**M4 (2026-12-14): stack and smoke test done; pilots not run (budget capped at $15).** Details in `docs/m4-grpo-smoke.md`.
- prime-rl (image `commit-8718eba82`) on one Modal 2× H100 container (`scripts/rl_modal.py`), with configs in `configs/rl/`
  (base plus arms A0–A3).
- The 3-step A0 smoke test runs end to end with no errored episodes. Train reward is 0.19 at temperature 1.
  45% of groups are zero-variance (all of them all-fail), so 55% carry signal.
- Throughput was CPU-bound, because each rollout started its own tool server, so the inference GPU mostly waited.
  The InfraGym toolset is now one shared server per env worker (`env.taskset.tools`). Gold replays give identical worlds at
  any concurrency, and throughput went from about 43 to 125 train episodes/min, now limited by inference. A 30-step pilot
  costs about $20 per arm. Smoke spend: about $8.
- **A3 (2026-12-15): configured, not run.** The env never sees the training step, so λ cannot reach the reward
  function. `configs/rl/a3-annealed.toml` has two train sources on the same tasks: `infragym-train` (`outcome`) and
  `infragym-train-blend` (`outcome_plus_partial_gated`, R_outcome + partial_gated). λ is the blend source's share of
  groups. Advantages are reward minus the group mean, so the expected advantage is A_outcome + λ·A_partial_gated, as for
  R_outcome + λ·partial_gated, with more variance. `scripts/anneal.py` moves the two live `ratio`s through the
  orchestrator's control API, linearly from λ = 1 at step 1 to 0 at the last step; `rl_modal.py` runs it beside A3.
  Updates apply from the step after next, so groups already in flight keep their old source for up to `max_staleness`
  steps. The two sources sample tasks separately, so A3's task order differs from the other arms'.
  Checked with tests against a fake control API, prime-rl's own live-config diff (only the two ratios change), and a
  Modal dry run.
- **Budget (2026-12-15): cap raised from $15 to about $100** for the A3 smoke test and the four 30-step pilots (about
  $85).
- **Pilots (2026-12-15): partly done, about $75 of the $100 spent.** A2 ran all 30 steps; A0, A1 and A3 were
  cancelled by Modal at steps 19, 15 and 21, with no checkpoints. No arm's training outcome rises clearly; partial
  credit cuts zero-variance groups from 50% to 5%. Containers cost about $11/hr, not $8. See `docs/m4-grpo-smoke.md`.
- **Pilot analysis by family (2026-12-15):** the flat average hides opposite reward hacks. A0 (outcome) learns to
  declare tasks infeasible: `infeasible` success goes 0.44 → 0.71, and `serve_slo` declarations go 0.54 → 0.83. A2
  (`partial_gated`) learns never to declare: feasible families improve (`batch_job` 0.18 → 0.40, `finetune_job`
  0.18 → 0.31, val `batch_job` 0.45 → 0.72), and `infeasible` falls 0.42 → 0.12. `sandbox_eval` is capped by
  `max_turns` (70–75% truncated). Before M5: fix the turn budget (done 2026-12-16: 48 turns, 24,576 tokens),
  report per-family and infeasible-detection metrics, and plan 100–150 steps per run (about $400–600 for A0–A3 ×
  3 seeds). See `docs/m4-pilot-analysis.md`.
- **A3 smoke (2026-12-15): scheduler works on a live run** (`smoke-a3b`, 3 steps). It needed the run's admin token, which
  `rl_modal.py` now sets. Both updates were applied at the intended steps, but the trained λ trails the schedule by
  about 2 steps, because batches are filled from rollouts dispatched earlier. See `docs/m4-grpo-smoke.md`.
