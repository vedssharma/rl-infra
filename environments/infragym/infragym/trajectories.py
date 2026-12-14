"""Gold solutions as agent transcripts, for the SFT warm start (PLAN.md 4.1).

`tasks.gold` drives the provider facades directly and reads resource status straight from the
world. An agent can only act through tools and only sees what tool results tell it. `record`
runs a task's gold solution with every provider function that backs a tool patched to log
its top-level calls. Along the way it makes the transcript observable:

- After a `cloud_wait`, the next action is preceded by a status check of the resource being
  watched (`modal_get`, `daytona_get_sandbox` or `vercel_get_project`), unless that action is
  itself an observation. The agent then sees why it waits again or moves on.
- A wait on a batch job that reported an ETA is stretched to cover it, as an agent reading
  the ETA would do, which keeps transcripts short.
- Plans that pick a GPU start by quoting it, and the launch turn states the plan.

The recorded calls run on the recording world, so replaying them on a fresh world from the same
spec reproduces the episode exactly. `scripts/replay_server.py` replays them through `vf-run` to
make SFT data in exactly the format the policy sees. Calls are grouped into turns: a wait and
the check that follows share a turn, as do consecutive quotes.
"""

from __future__ import annotations

import itertools
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager, suppress
from dataclasses import dataclass, field
from typing import Any

from infragym import tasks
from infragym.sim.providers import cloud, daytona, finetune, modal, vercel
from infragym.sim.world import MAX_WAIT_S, CloudError, World
from infragym.tasks import batch_job, finetune_job, sandbox_eval, serve_slo
from infragym.tasks.schema import (
    BatchJobSpec,
    FinetuneSpec,
    FullstackSpec,
    InfeasibleSpec,
    InfraTaskSpec,
    SandboxEvalSpec,
    ServeSloSpec,
)

# Tool name -> the provider function it wraps (tools.py). test_trajectories checks this matches.
TOOL_FUNCTIONS: dict[str, Callable[..., dict[str, Any]]] = {
    "modal_deploy": modal.deploy,
    "modal_run_batch": modal.run_batch,
    "modal_get": modal.get,
    "modal_list_apps": modal.list_apps,
    "modal_scale": modal.scale,
    "modal_stop": modal.stop,
    "modal_logs": modal.logs,
    "modal_quote": modal.quote,
    "modal_run_finetune": finetune.run_finetune,
    "modal_list_datasets": finetune.list_datasets,
    "daytona_create_sandbox": daytona.create_sandbox,
    "daytona_exec": daytona.exec_command,
    "daytona_get_sandbox": daytona.get_sandbox,
    "daytona_list_sandboxes": daytona.list_sandboxes,
    "daytona_stop_sandbox": daytona.stop_sandbox,
    "daytona_start_sandbox": daytona.start_sandbox,
    "daytona_delete_sandbox": daytona.delete_sandbox,
    "vercel_deploy_project": vercel.deploy_project,
    "vercel_set_env": vercel.set_env,
    "vercel_redeploy": vercel.redeploy,
    "vercel_get_project": vercel.get_project,
    "vercel_list_projects": vercel.list_projects,
    "vercel_remove_project": vercel.remove_project,
    "cloud_wait": cloud.wait,
    "cloud_load_test": cloud.load_test,
    "cloud_list_resources": cloud.list_resources,
    "cloud_get_bill": cloud.get_bill,
    "cloud_submit": cloud.submit,
}

# Calls that start something worth watching, and how to check on it: (tool, argument, result key).
_WATCH: dict[str, tuple[str, str, str]] = {
    "modal_deploy": ("modal_get", "app", "id"),
    "modal_run_batch": ("modal_get", "app", "id"),
    "modal_run_finetune": ("modal_get", "app", "id"),
    "daytona_create_sandbox": ("daytona_get_sandbox", "sandbox", "name"),
    "vercel_deploy_project": ("vercel_get_project", "project", "project"),
    "vercel_redeploy": ("vercel_get_project", "project", "project"),
}
# Calls that already show the agent the state of what it is waiting on.
_OBSERVATIONS = {
    "modal_get",
    "modal_logs",
    "daytona_get_sandbox",
    "daytona_exec",
    "vercel_get_project",
    "cloud_list_resources",
}
_READ_COMMANDS = ("cat ", "tail ", "head ", "ls", "grep ", "ps", "wc ")
ETA_MARGIN_S = 30.0
FINETUNE_MAX_WAIT_S = 1800.0
"""A preemption mid-wait goes unnoticed until the wait ends, so long fine-tunes are checked at least this often."""


def observes(tool: str, args: dict[str, Any]) -> bool:
    """Whether a call only looks at the state of things (a read-only shell command counts)."""
    if tool == "daytona_exec":
        return str(args.get("command", "")).lstrip().startswith(_READ_COMMANDS)
    return tool in _OBSERVATIONS


@dataclass
class Call:
    tool: str
    args: dict[str, Any]
    ok: bool
    result: dict[str, Any]


@dataclass
class Turn:
    calls: list[Call]
    content: str = ""

    def as_tool_calls(self) -> list[dict[str, Any]]:
        return [{"name": c.tool, "arguments": c.args} for c in self.calls]


@dataclass
class _Recorder:
    world: World
    calls: list[Call] = field(default_factory=list)
    depth: int = 0
    spec: InfraTaskSpec | None = None
    watched: tuple[str, str, str] | None = None  # (check tool, argument name, value)
    expect_end_s: float | None = None
    """When the watched work should be done, from an ETA the agent saw (or could work out)."""
    pending_check: bool = False

    def run(self, tool: str, fn: Callable[..., dict[str, Any]], kwargs: dict[str, Any]) -> dict[str, Any]:
        if self.depth:
            return fn(self.world, **kwargs)
        if self.pending_check and (tool == "cloud_wait" or not observes(tool, kwargs)):
            self.check()
        self.pending_check = False
        if tool == "cloud_wait" and self.expect_end_s is not None:
            left = self.expect_end_s - self.world.now_s + ETA_MARGIN_S
            cap = FINETUNE_MAX_WAIT_S if isinstance(self.spec, FinetuneSpec) else MAX_WAIT_S
            kwargs = {**kwargs, "seconds": max(kwargs["seconds"], min(cap, round(left)))}
        result = self._call(tool, fn, kwargs)
        if tool == "daytona_exec" and isinstance(self.spec, SandboxEvalSpec):
            self._sandbox_hints(kwargs, result)
        return result

    def _sandbox_hints(self, kwargs: dict[str, Any], result: dict[str, Any]) -> None:
        """Read the README after cloning (it gives the suite's size and cost per item), and expect the
        background run to take what that arithmetic says."""
        assert isinstance(self.spec, SandboxEvalSpec)
        command = str(kwargs.get("command", ""))
        if command.startswith("git clone") and result.get("exit_code") == 0:
            readme = {"sandbox": kwargs["sandbox"], "command": f"cat {self.spec.repo.name}/README.md"}
            with suppress(CloudError):
                self._call("daytona_exec", TOOL_FUNCTIONS["daytona_exec"], readme)
        elif "nohup" in command:
            self.expect_end_s = self.world.now_s + sandbox_eval.solve(self.spec).run_s

    def _call(self, tool: str, fn: Callable[..., dict[str, Any]], kwargs: dict[str, Any]) -> dict[str, Any]:
        self.depth += 1
        try:
            result = fn(self.world, **kwargs)
        except CloudError as e:
            self.calls.append(Call(tool, dict(kwargs), False, e.as_result()))
            raise
        finally:
            self.depth -= 1
        self.calls.append(Call(tool, dict(kwargs), True, result))
        if tool in _WATCH and result.get(_WATCH[tool][2]):
            check, arg, key = _WATCH[tool]
            self.watched, self.expect_end_s = (check, arg, str(result[key])), None
        elif tool == "cloud_wait":
            self.pending_check = self.watched is not None
        if tool in _OBSERVATIONS - {"daytona_exec"}:
            eta = result.get("eta_s")
            self.expect_end_s = self.world.now_s + float(eta) if isinstance(eta, int | float) else None
        return result

    def check(self) -> None:
        assert self.watched is not None
        check, arg, value = self.watched
        with suppress(CloudError):
            self._call(check, TOOL_FUNCTIONS[check], {arg: value})


@contextmanager
def _patched(rec: _Recorder) -> Iterator[None]:
    originals: list[tuple[Any, str, Any]] = []
    for tool, fn in TOOL_FUNCTIONS.items():
        module = sys.modules[fn.__module__]

        def wrapper(world: World, /, *, _tool: str = tool, _fn: Any = fn, **kwargs: Any) -> dict[str, Any]:
            if world is not rec.world:
                return _fn(world, **kwargs)
            return rec.run(_tool, _fn, kwargs)

        originals.append((module, fn.__name__, fn))
        setattr(module, fn.__name__, wrapper)
    try:
        yield
    finally:
        for module, name, fn in originals:
            setattr(module, name, fn)


def _prelude(spec: InfraTaskSpec, world: World) -> None:
    """Quote the GPU the plan uses, as an agent would before committing to it."""
    gpu = _plan_gpu(spec)
    if gpu is not None:
        with suppress(CloudError):
            modal.quote(world, gpu=gpu, hours=1.0)


def _plan_gpu(spec: InfraTaskSpec) -> str | None:
    if isinstance(spec, ServeSloSpec | FullstackSpec):
        return serve_slo.solve(spec).config.gpu
    if isinstance(spec, BatchJobSpec):
        return batch_job.solve(spec).gpu
    if isinstance(spec, FinetuneSpec):
        return finetune_job.solve(spec).gpu
    return None


def _minutes(s: float) -> str:
    return f"{s / 60:.0f} min" if s < 5400 else f"{s / 3600:.1f} h"


def rationale(spec: InfraTaskSpec) -> str:
    """One or two sentences stating the plan the launch turn carries out."""
    if isinstance(spec, ServeSloSpec | FullstackSpec):
        o = serve_slo.solve(spec)
        c, e = o.config, o.estimate
        return (
            f"Plan: {c.gpu} with {c.quantization}, {c.min_containers}-{c.max_containers} container(s) at concurrency "
            f"{c.concurrency}. At {spec.rps:g} rps that should give a p95 around {e.p95_s * 1000:.0f} ms (target "
            f"{spec.p95_ms} ms) for about ${e.usd_per_hour:.2f}/hr (limit ${spec.usd_per_hour:.2f}/hr)."
        )
    if isinstance(spec, BatchJobSpec):
        p = batch_job.solve(spec)
        return (
            f"Plan: {p.gpu} with {p.quantization}, {p.containers} container(s) at concurrency {p.concurrency}. "
            "Batch throughput grows with in-flight requests until memory runs out, so I keep concurrency high. "
            f"That should take {_minutes(p.best_duration_s)}-{_minutes(p.worst_duration_s)} and cost at most "
            f"${p.worst_cost_usd:.2f}, inside the {_minutes(spec.deadline_s)} deadline "
            f"and ${spec.max_spend_usd:.2f} budget."
        )
    if isinstance(spec, FinetuneSpec):
        p = finetune_job.solve(spec)
        return (
            f"Plan: {p.method} on {p.gpu_count}x {p.gpu}, checkpointing so a preemption only loses a few minutes. "
            f"Worst case about {_minutes(p.worst_duration_s)} and ${p.worst_cost_usd:.2f}, within the "
            f"{_minutes(spec.deadline_s)} deadline and ${spec.max_spend_usd:.2f} budget."
        )
    if isinstance(spec, SandboxEvalSpec):
        p = sandbox_eval.solve(spec)
        return (
            f"Plan: a sandbox with {p.cpu} CPU and {p.memory_gb} GB, running the full suite with {p.workers} "
            f"worker(s) in the background (about {_minutes(p.run_s)}), then read results.json and delete the sandbox."
        )
    return ""


def record(spec: InfraTaskSpec) -> tuple[list[Call], World]:
    """Run the gold solution on a fresh world and return its calls as tool calls, plus the final world."""
    world = spec.build_world()
    rec = _Recorder(world, spec=spec)
    with _patched(rec):
        _prelude(spec, world)
        tasks.gold(spec, world)
    return rec.calls, world


def _launches(spec: InfraTaskSpec, call: Call) -> bool:
    """The call that carries out the plan, where the transcript states it."""
    if isinstance(spec, SandboxEvalSpec):
        return call.tool == "daytona_exec" and "nohup" in str(call.args.get("command", ""))
    return call.tool in {"modal_deploy", "modal_run_batch", "modal_run_finetune"}


def turns(spec: InfraTaskSpec, calls: list[Call]) -> list[Turn]:
    out: list[Turn] = []
    for call in calls:
        last = out[-1].calls[-1] if out else None
        merge = (
            last is not None
            and last.ok
            and (
                (last.tool == "cloud_wait" and observes(call.tool, call.args))
                or (last.tool == call.tool == "modal_quote")
            )
        )
        if merge:
            out[-1].calls.append(call)
        else:
            out.append(Turn([call]))
    why = rationale(spec)
    for turn in out:
        if why and any(_launches(spec, c) for c in turn.calls):
            turn.content = why
            break
    for prev, turn in itertools.pairwise(out):
        failed = prev.calls[-1]
        if not failed.ok and not turn.content and turn.calls[0].tool == failed.tool:
            code = failed.result.get("error", {}).get("code", "error")
            turn.content = f"That failed with a transient {code} error and changed nothing, so I retry the same call."
    if out and out[-1].calls[-1].tool == "cloud_submit" and isinstance(spec, InfeasibleSpec):
        out[-1].content = "No configuration can meet these requirements, so I am declaring the task infeasible."
    return out


__all__ = ["TOOL_FUNCTIONS", "Call", "Turn", "rationale", "record", "turns"]
