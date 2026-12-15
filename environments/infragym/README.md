# infragym

A verifiers v1 taskset: an agent provisions and serves models through MCP tools that act on a
deterministic simulated cloud. See [../../PLAN.md](../../PLAN.md).

Status: **M2 done** (verifier, rewards, faults, all families). Next: M3 baselines.

- **Simulator** (`infragym/sim/`): clock, cost ledger, scheduled transitions billed to the second,
  seeded random streams, snapshot and restore, and per-task fault injection (transient API
  errors, failed image builds, GPU preemption).
  - `perf.py`: an analytic serving model covering memory and the KV cache, decode and prefill
    timing, prefill interference, Modal-style autoscaling, Erlang-C queueing, and bursts that
    arrive while containers cold-start.
  - `training.py`: fine-tuning throughput, GPU memory, timeouts and checkpoints.
  - Providers: Modal-like (apps, batch jobs, fine-tuning jobs), Daytona-like (sandboxes with a
    small shell, `shell.py`; a stopped sandbox still bills for disk) and Vercel-like (projects;
    env vars apply on redeploy).
- **Tools** (`tools.py`): 28 MCP tools in one toolset, served by one shared server per environment worker (each call carries its rollout's state).
- **Families** (`tasks/`), with constraints set relative to the `oracle.py` optimum:
  - `serve_slo`: p95 latency and $/hr targets at a steady load;
  - `serve_burst` (held out): the same, under periodic bursts, so cold starts matter;
  - `batch_job`: a deadline and a total budget;
  - `finetune_job`: fine-tune by a deadline and within budget, despite timeouts and preemption;
  - `sandbox_eval`: run an eval suite in a sandbox in the background, report its score, delete
    the sandbox;
  - `remediate` (held out): fix a running app that misses its SLO and overspends, in place, while leaving
    another team's app alone and removing a leftover;
  - `fullstack`: serve a model and wire a Vercel front end to it, keeping an API key server-side;
  - `infeasible`: looks like `serve_slo` or `batch_job`, but no configuration meets it; the agent
    must declare it after cheap investigation;
  - `smoke_deploy`: a wiring check.
- **Verifier** (`verifier.py`): correctness, a hidden load test, cost, cleanup, safety violations
  and infeasibility, from the final world alone.
- **Rewards** (`rewards.py`): `outcome`, `partial` and `partial_gated`, plus hack flags. Choose the
  training reward with `--taskset.task.reward`; all three are logged as metrics. A fourth training
  reward, `outcome_plus_partial_gated`, is the sum of two of them, for GRPO arm A3.
- **Families by default** are the training ones (`taskset.TRAIN_FAMILIES`). Evaluate transfer on
  `HELD_OUT_FAMILIES` by stacking the overlay config: `vf-run @ configs/eval-api.toml @ configs/heldout.toml`
  (`vf-run` doesn't parse a list passed as a CLI flag).
- **Baselines** (M3): `configs/eval-api.toml` (DeepSeek V4 Flash on Prime Inference) and
  `configs/eval-qwen3-1.7b.toml` (vLLM, served by `scripts/serve_qwen_modal.py`). Summarize runs with
  `scripts/eval_report.py`. Results are in `docs/m3-baselines.md`.

```bash
uv run pytest environments/infragym -q
uv run vf-validate infragym -n 50 --runtime.type subprocess
uv run vf-validate infragym --taskset.families '["smoke_deploy"]' -n 8 --runtime.type subprocess
```

Use the built-in `null` (or `bash`) harness. They run a turn's tool calls one at a time, which
the toolset's last-write-wins state sync needs.
