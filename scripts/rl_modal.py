"""InfraGym GRPO with prime-rl on one Modal container with 2 H100s (PLAN.md 4.1, M4).

    # resolve and validate the config on a CPU container, no GPUs:
    modal run scripts/rl_modal.py --arm a0-outcome --smoke --dry-run-only
    # smoke test (3 small steps):
    modal run scripts/rl_modal.py --arm a0-outcome --smoke --run-name smoke-a0
    # a pilot arm (--detach keeps it running if the local client exits):
    modal run --detach scripts/rl_modal.py --arm a2-partial-gated --run-name pilot-a2
    # arm A3 also runs scripts/anneal.py beside the run, which moves lambda from 1 to 0:
    modal run --detach scripts/rl_modal.py --arm a3-annealed --run-name pilot-a3

One GPU runs vLLM inference and one runs the trainer (`[deployment]` in configs/rl/base.toml). The
InfraGym simulator and its tool servers run as CPU subprocesses in the same container. The run starts
from the SFT checkpoint on the `infragym-ckpt` volume (/ckpt) and writes its run directory (logs,
metrics, checkpoints) to the `infragym-rl` volume at /runs/<run-name>.

Cost bounds: the container (2x H100, 32 CPUs, 128 GB) bills about $11/hr. The run is stopped after --limit-min minutes
(60 by default) whatever state it is in, and Modal kills the container after 4 hours regardless.
"""

from __future__ import annotations

import os
import secrets
import subprocess
import sys
import threading
import time
from pathlib import Path

# Modal 1.7 clients refuse the workspace's default image builder (2024.10). Read when modal is imported.
os.environ.setdefault("MODAL_IMAGE_BUILDER_VERSION", "2025.06")

import modal

PRIME_RL_IMAGE = "ghcr.io/primeintellect-ai/prime-rl:commit-8718eba82"
ROOT = Path(__file__).resolve().parent.parent
VENV_PY = "/app/.venv/bin/python"
HARD_TIMEOUT_S = 4 * 3600  # backstop; --limit-min is the real budget
ANNEALED_ARMS = {"a3-annealed"}  # arms whose lambda scripts/anneal.py moves during the run
CONTROL_URL = "http://127.0.0.1:8041"  # the orchestrator's control API ([orchestrator.control])

image = (
    modal.Image.from_registry(PRIME_RL_IMAGE)
    .entrypoint([])
    .add_local_dir(
        ROOT / "environments/infragym",
        "/opt/infragym",
        copy=True,
        ignore=["**/__pycache__", "**/.pytest_cache", "**/*.egg-info", "tests"],
    )
    # verifiers and pydantic come from prime-rl's lockfile; install only the taskset itself.
    .run_commands(f"uv pip install --python {VENV_PY} --no-deps /opt/infragym")
    .env({"PATH": "/app/.venv/bin:/usr/local/bin:/usr/bin:/bin", "TOKENIZERS_PARALLELISM": "false"})
    .add_local_dir(ROOT / "configs/rl", "/opt/configs")
    .add_local_file(ROOT / "scripts/anneal.py", "/opt/scripts/anneal.py")
)
ckpt = modal.Volume.from_name("infragym-ckpt", create_if_missing=True)
runs = modal.Volume.from_name("infragym-rl", create_if_missing=True)
app = modal.App("infragym-rl")


def _command(arm: str, smoke: bool, run_name: str, dry_run: bool, max_steps: int) -> list[str]:
    cmd = ["rl", "@", "/opt/configs/base.toml", "@", f"/opt/configs/{arm}.toml"]
    if smoke:
        cmd += ["@", "/opt/configs/smoke.toml"]
    cmd += ["--output-dir", "/runs", "--run.name", run_name]
    if max_steps:
        cmd += ["--max-steps", str(max_steps)]
    if dry_run:
        cmd.append("--dry-run")
    return cmd


def _stream(cmd: list[str], commit_every_s: float, limit_s: float | None = None) -> int:
    """Run cmd, echo its output, commit the runs volume periodically, and kill it after limit_s."""
    print("$", " ".join(cmd), flush=True)
    proc = subprocess.Popen(cmd, cwd="/app", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    stop = threading.Event()
    deadline = time.time() + limit_s if limit_s else None

    def watchdog() -> None:
        last_commit = time.time()
        while not stop.wait(10):
            if time.time() - last_commit > commit_every_s:
                runs.commit()
                last_commit = time.time()
            if deadline and time.time() > deadline and proc.poll() is None:
                print("wall-clock limit reached: stopping the run", flush=True)
                proc.terminate()
                try:
                    proc.wait(120)
                except subprocess.TimeoutExpired:
                    proc.kill()

    threading.Thread(target=watchdog, daemon=True).start()
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    code = proc.wait()
    stop.set()
    runs.commit()
    return code


@app.function(image=image, cpu=4, memory=16384, timeout=1200, volumes={"/ckpt": ckpt, "/runs": runs})
def dry_run(arm: str, smoke: bool, run_name: str, max_steps: int = 0) -> int:
    return _stream(_command(arm, smoke, run_name, True, max_steps), commit_every_s=60)


@app.function(
    image=image,
    gpu="H100:2",
    cpu=32,  # env workers and one tool server per rollout are CPU-bound
    memory=131072,
    timeout=HARD_TIMEOUT_S,
    volumes={"/ckpt": ckpt, "/runs": runs},
)
def train(arm: str, smoke: bool, run_name: str, max_steps: int = 0, limit_min: int = 60) -> int:
    start = time.time()
    subprocess.run(["nvidia-smi", "-L"], check=False)
    stop_anneal = threading.Event()
    if arm in ANNEALED_ARMS:
        # prime-rl's launcher makes a random admin token when none is set and gives the
        # orchestrator only its digest. Set our own so the scheduler can call the control API.
        os.environ.setdefault("PRIME_RL_ADMIN_TOKEN", secrets.token_urlsafe(32))
        sys.path.insert(0, "/opt/scripts")
        import anneal

        log = lambda line: print(line, flush=True)  # noqa: E731
        threading.Thread(target=anneal.run, args=(CONTROL_URL, stop_anneal), kwargs={"log": log}, daemon=True).start()
    code = _stream(_command(arm, smoke, run_name, False, max_steps), commit_every_s=120, limit_s=limit_min * 60)
    stop_anneal.set()
    print(f"exit {code} after {(time.time() - start) / 60:.1f} min", flush=True)
    return code


@app.local_entrypoint()
def main(
    arm: str = "a0-outcome",
    run_name: str = "",
    smoke: bool = False,
    dry_run_only: bool = False,
    max_steps: int = 0,
    limit_min: int = 60,
) -> None:
    if not (ROOT / "configs/rl" / f"{arm}.toml").exists():
        raise SystemExit(f"no config configs/rl/{arm}.toml")
    if not 0 < limit_min * 60 < HARD_TIMEOUT_S:
        raise SystemExit(f"--limit-min must be below {HARD_TIMEOUT_S // 60}")
    name = run_name or (f"smoke-{arm}" if smoke else f"pilot-{arm}")
    if dry_run_only:
        raise SystemExit(dry_run.remote(arm, smoke, name, max_steps))
    raise SystemExit(train.remote(arm, smoke, name, max_steps, limit_min))
