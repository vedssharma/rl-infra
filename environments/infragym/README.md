# infragym

A verifiers v1 taskset: an agent provisions and serves models through MCP tools that act on a
deterministic simulated cloud. See [../../PLAN.md](../../PLAN.md).

Status: **M1**.

- **Simulator** (`infragym/sim/`): clock, cost ledger, scheduled transitions billed to the second,
  seeded random streams, snapshot and restore.
  - `perf.py`: an analytic serving model covering memory and the KV cache, decode and prefill
    timing, prefill interference, Modal-style autoscaling and Erlang-C queueing.
  - Providers: Modal-like (apps, batch jobs), Daytona-like (sandboxes; a stopped sandbox still
    bills for disk) and Vercel-like (projects; env vars apply on redeploy).
- **Tools** (`tools.py`): 25 MCP tools in one task-scoped toolset, including `cloud_load_test`,
  which adds seeded measurement noise.
- **Families** (`tasks/`):
  - `serve_slo`: p95 latency and $/hr targets at a steady load;
  - `batch_job`: a deadline and a total budget;
  - `smoke_deploy`: a wiring check.

  Constraints are set relative to the `oracle.py` optimum, and about a third of tasks remove the
  optimal GPU type.
- **Scoring** (`scoring.py`): deterministic per-family checks on the final world. The M2 verifier
  and the reward variants build on these.

```bash
uv run pytest environments/infragym -q
uv run vf-validate infragym -n 24 --runtime.type subprocess
uv run vf-validate infragym --taskset.families '["smoke_deploy"]' -n 8 --runtime.type subprocess
```

Use the built-in `null` (or `bash`) harness. They run a turn's tool calls one at a time, which
the toolset's last-write-wins state sync needs.
