# infragym

A verifiers v1 taskset: an agent provisions and serves models through MCP tools that act on a
deterministic simulated cloud. See [../../PLAN.md](../../PLAN.md).

Status: **M0**. The simulator core (clock, cost ledger, seeded random streams, snapshot and
restore) and a Modal-like provider, wired up as a task-scoped toolset with one wiring family,
`smoke_deploy`. Scoring is a placeholder until the M2 verifier.

```bash
uv run pytest environments/infragym -q
uv run vf-validate infragym -n 8
```
