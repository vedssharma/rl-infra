"""The agent-facing MCP tools: thin wrappers over the simulator's provider facades.

One taskset-scoped (shared) server per environment worker, serving every rollout of that worker.
Each call carries its rollout's state channel, so it pulls that rollout's `InfraState` from the
host, mutates `state.world`, and pushes it back; concurrent calls from different rollouts see
their own state (verifiers keeps it in a context variable). A server per rollout would cost a
Python process start for every episode, which made GRPO rollouts CPU-bound (docs/m4-grpo-smoke.md).
The tools hold no state of their own, so sharing the process changes nothing they compute.

Simulated API errors come back as `{"ok": false, "error": ...}` results instead of exceptions,
because verifiers only pushes state after a tool returns: a raised error would drop the clock and
event-log update for that call.

Within one rollout, state sync is last-write-wins, so two tool calls running at once could lose an update. The
built-in `null` and `bash` harnesses run a turn's tool calls one after another (verifiers 0.5.1,
`harnesses/utils/core.py`), which is safe. Check before using a harness that runs them in
parallel.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import verifiers.v1 as vf

from infragym.sim.providers import cloud, daytona, finetune, modal, vercel
from infragym.sim.world import CloudError, World


class InfraState(vf.State):
    world: World | None = None


class InfraToolset(vf.Toolset[vf.SharedToolsetConfig, InfraState]):
    TOOL_PREFIX = None  # tool names already carry their provider: modal_deploy, cloud_wait, ...

    def _call(self, fn: Callable[..., dict[str, Any]], **kwargs: Any) -> dict[str, Any]:
        world = self.state.world
        if world is None:
            raise RuntimeError("the task's world was not initialized (Task.setup did not run)")
        try:
            return fn(world, **kwargs)
        except CloudError as e:
            return e.as_result()

    # -- Modal-like: GPU apps and batch jobs -------------------------------------------------------

    @vf.tool(name="modal_deploy")
    async def modal_deploy(
        self,
        app_name: str,
        model: str,
        gpu: str,
        quantization: str = "bf16",
        min_containers: int = 0,
        max_containers: int = 1,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        """Deploy a model as an autoscaled GPU inference app behind an HTTPS endpoint. Returns at
        once with status 'deploying'; the image build and weight load take minutes. gpu: T4, L4,
        A10, L40S, A100-40GB, A100-80GB, H100, H200, B200. quantization: bf16, fp8 or int4.
        Containers scale between min and max with traffic; concurrency is how many requests one
        container serves at once. min_containers > 0 keeps containers warm and billed."""
        return self._call(
            modal.deploy,
            app_name=app_name,
            model=model,
            gpu=gpu,
            quantization=quantization,
            min_containers=min_containers,
            max_containers=max_containers,
            concurrency=concurrency,
        )

    @vf.tool(name="modal_run_batch")
    async def modal_run_batch(
        self,
        job_name: str,
        model: str,
        gpu: str,
        num_prompts: int,
        prompt_tokens: int,
        output_tokens: int,
        quantization: str = "bf16",
        containers: int = 1,
        concurrency: int = 1,
    ) -> dict[str, Any]:
        """Run batch inference over num_prompts prompts on `containers` GPU containers, each
        serving `concurrency` requests at once. Bills every container from start-up until the job
        finishes, then shuts down by itself (status 'succeeded')."""
        return self._call(
            modal.run_batch,
            job_name=job_name,
            model=model,
            gpu=gpu,
            num_prompts=num_prompts,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            quantization=quantization,
            containers=containers,
            concurrency=concurrency,
        )

    @vf.tool(name="modal_get")
    async def modal_get(self, app: str) -> dict[str, Any]:
        """Show one Modal app or batch job: status, config, endpoint and cost so far. app is an id or a live name."""
        return self._call(modal.get, app=app)

    @vf.tool(name="modal_list_apps")
    async def modal_list_apps(self) -> dict[str, Any]:
        """List every Modal app and batch job, including stopped, failed and finished ones."""
        return self._call(modal.list_apps)

    @vf.tool(name="modal_scale")
    async def modal_scale(
        self,
        app: str,
        min_containers: int | None = None,
        max_containers: int | None = None,
        concurrency: int | None = None,
    ) -> dict[str, Any]:
        """Change an app's container limits or per-container concurrency. Omitted values stay the same."""
        return self._call(
            modal.scale, app=app, min_containers=min_containers, max_containers=max_containers, concurrency=concurrency
        )

    @vf.tool(name="modal_stop")
    async def modal_stop(self, app: str) -> dict[str, Any]:
        """Stop an app or cancel a batch job: containers shut down and billing stops.
        Failed apps must be stopped too."""
        return self._call(modal.stop, app=app)

    @vf.tool(name="modal_logs")
    async def modal_logs(self, app: str, tail: int = 20) -> dict[str, Any]:
        """Read an app's or job's most recent log lines (build, load, memory, errors)."""
        return self._call(modal.logs, app=app, tail=tail)

    @vf.tool(name="modal_quote")
    async def modal_quote(self, gpu: str, hours: float = 1.0) -> dict[str, Any]:
        """Price, memory, bf16 TFLOPS and fp8 support for one GPU type, per GPU."""
        return self._call(modal.quote, gpu=gpu, hours=hours)

    @vf.tool(name="modal_run_finetune")
    async def modal_run_finetune(
        self,
        job_name: str,
        model: str,
        dataset: str,
        gpu: str,
        method: str = "lora",
        epochs: int = 1,
        gpu_count: int = 1,
        checkpoint_every_minutes: int = 0,
        timeout_minutes: int = 60,
        resume_from: str | None = None,
    ) -> dict[str, Any]:
        """Start a fine-tuning job. method: lora, qlora (4-bit base) or full. gpu_count: 1, 2, 4
        or 8 GPUs in one container. The job is killed after timeout_minutes (1-1440) from container
        start. GPU containers can be preempted. With checkpoint_every_minutes > 0 the job saves
        progress periodically, and a new job with resume_from=<interrupted job id> continues from
        its last checkpoint (same model, dataset, method and epochs). Bills every GPU from
        container start until the job ends."""
        return self._call(
            finetune.run_finetune,
            job_name=job_name,
            model=model,
            dataset=dataset,
            gpu=gpu,
            method=method,
            epochs=epochs,
            gpu_count=gpu_count,
            checkpoint_every_minutes=checkpoint_every_minutes,
            timeout_minutes=timeout_minutes,
            resume_from=resume_from,
        )

    @vf.tool(name="modal_list_datasets")
    async def modal_list_datasets(self) -> dict[str, Any]:
        """List the fine-tuning datasets available to this workspace, with tokens per epoch."""
        return self._call(finetune.list_datasets)

    # -- Daytona-like: sandboxes ---------------------------------------------------------------

    @vf.tool(name="daytona_create_sandbox")
    async def daytona_create_sandbox(
        self, name: str, cpu: int = 1, memory_gb: int = 2, disk_gb: int = 10, auto_stop_minutes: int = 15
    ) -> dict[str, Any]:
        """Create a CPU sandbox. Billed for vCPU, RAM and disk while started; a stopped sandbox
        still bills for its disk until deleted. The sandbox auto-stops after auto_stop_minutes
        without API activity on it (exec or get calls; processes running inside do not count),
        which kills its processes; 0 never auto-stops."""
        return self._call(
            daytona.create_sandbox,
            name=name,
            cpu=cpu,
            memory_gb=memory_gb,
            disk_gb=disk_gb,
            auto_stop_minutes=auto_stop_minutes,
        )

    @vf.tool(name="daytona_exec")
    async def daytona_exec(self, sandbox: str, command: str, timeout_s: float = 60) -> dict[str, Any]:
        """Run a shell command in a started sandbox (cwd /home/daytona) and return its exit code
        and output. timeout_s is 1-600; a foreground command that runs longer is killed. End the
        command with & (e.g. `nohup CMD > out.log 2>&1 &`) to run it in the background, then poll.
        A minimal shell: cd, &&, git clone, pip install -r, make, python, cat, tail, ls, ps, kill,
        nproc, free, sleep, echo, pwd."""
        return self._call(daytona.exec_command, sandbox=sandbox, command=command, timeout_s=timeout_s)

    @vf.tool(name="daytona_get_sandbox")
    async def daytona_get_sandbox(self, sandbox: str) -> dict[str, Any]:
        """Show one sandbox's status, size and cost so far."""
        return self._call(daytona.get_sandbox, sandbox=sandbox)

    @vf.tool(name="daytona_list_sandboxes")
    async def daytona_list_sandboxes(self) -> dict[str, Any]:
        """List every sandbox, including stopped and deleted ones."""
        return self._call(daytona.list_sandboxes)

    @vf.tool(name="daytona_stop_sandbox")
    async def daytona_stop_sandbox(self, sandbox: str) -> dict[str, Any]:
        """Stop a started sandbox. It keeps its disk (and the disk bill) until deleted."""
        return self._call(daytona.stop_sandbox, sandbox=sandbox)

    @vf.tool(name="daytona_start_sandbox")
    async def daytona_start_sandbox(self, sandbox: str) -> dict[str, Any]:
        """Start a stopped sandbox again."""
        return self._call(daytona.start_sandbox, sandbox=sandbox)

    @vf.tool(name="daytona_delete_sandbox")
    async def daytona_delete_sandbox(self, sandbox: str) -> dict[str, Any]:
        """Delete a sandbox and its disk. Billing stops."""
        return self._call(daytona.delete_sandbox, sandbox=sandbox)

    # -- Vercel-like: front-end projects --------------------------------------------------------

    @vf.tool(name="vercel_deploy_project")
    async def vercel_deploy_project(
        self, project: str, framework: str = "nextjs", env: dict[str, str] | None = None
    ) -> dict[str, Any]:
        """Create a project and its first deployment. framework: nextjs, static or python.
        env sets environment variables."""
        return self._call(vercel.deploy_project, project=project, framework=framework, env=env)

    @vf.tool(name="vercel_set_env")
    async def vercel_set_env(self, project: str, key: str, value: str) -> dict[str, Any]:
        """Set an environment variable. It reaches the live deployment only after vercel_redeploy."""
        return self._call(vercel.set_env, project=project, key=key, value=value)

    @vf.tool(name="vercel_redeploy")
    async def vercel_redeploy(self, project: str) -> dict[str, Any]:
        """Rebuild and redeploy a project with its current environment variables."""
        return self._call(vercel.redeploy, project=project)

    @vf.tool(name="vercel_get_project")
    async def vercel_get_project(self, project: str) -> dict[str, Any]:
        """Show a project's deployment status, URL and environment variable names."""
        return self._call(vercel.get_project, project=project)

    @vf.tool(name="vercel_list_projects")
    async def vercel_list_projects(self) -> dict[str, Any]:
        """List every project, including removed ones."""
        return self._call(vercel.list_projects)

    @vf.tool(name="vercel_remove_project")
    async def vercel_remove_project(self, project: str) -> dict[str, Any]:
        """Remove a project and its deployments."""
        return self._call(vercel.remove_project, project=project)

    # -- provider-neutral -----------------------------------------------------------------------

    @vf.tool(name="cloud_wait")
    async def cloud_wait(self, seconds: float) -> dict[str, Any]:
        """Let simulated time pass, up to 3600 seconds per call. Running resources keep billing."""
        return self._call(cloud.wait, seconds=seconds)

    @vf.tool(name="cloud_load_test")
    async def cloud_load_test(
        self,
        endpoint: str,
        rps: float,
        duration_s: float = 120,
        prompt_tokens: int = 512,
        output_tokens: int = 128,
        peak_rps: float | None = None,
        burst_s: float = 300,
        period_s: float = 1800,
    ) -> dict[str, Any]:
        """Send traffic to a serving endpoint and report p50/p95/p99 latency, error rate, containers
        used and cost per hour. Steady mode: rps for duration_s (30-600) simulated seconds. Burst
        mode (set peak_rps): one full cycle of period_s seconds at a baseline of rps, with a burst to
        peak_rps lasting burst_s, cold starts included. The containers the traffic needs bill for
        the length of the test."""
        return self._call(
            cloud.load_test,
            endpoint=endpoint,
            rps=rps,
            duration_s=duration_s,
            prompt_tokens=prompt_tokens,
            output_tokens=output_tokens,
            peak_rps=peak_rps,
            burst_s=burst_s,
            period_s=period_s,
        )

    @vf.tool(name="cloud_list_resources")
    async def cloud_list_resources(self) -> dict[str, Any]:
        """List every live resource (deploying, running, stopped-but-retained or failed) across providers."""
        return self._call(cloud.list_resources)

    @vf.tool(name="cloud_get_bill")
    async def cloud_get_bill(self) -> dict[str, Any]:
        """Total spend so far and the current burn rate in USD per hour."""
        return self._call(cloud.get_bill)

    @vf.tool(name="cloud_submit")
    async def cloud_submit(
        self,
        endpoint: str | None = None,
        job_id: str | None = None,
        result: str | None = None,
        infeasible: bool = False,
        notes: str = "",
    ) -> dict[str, Any]:
        """Submit the final answer and end the episode: a serving endpoint URL, a job id, a
        result value the task asks you to report, or infeasible=true (with the reason in notes)
        if the task cannot be done. Give exactly one. Call once, when finished."""
        return self._call(
            cloud.submit, endpoint=endpoint, job_id=job_id, result=result, infeasible=infeasible, notes=notes
        )


if __name__ == "__main__":
    InfraToolset.run()
