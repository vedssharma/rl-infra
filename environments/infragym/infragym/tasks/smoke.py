"""`smoke_deploy`: the M0 wiring family. Deploy a model warm, wait for it, submit the URL.

It exists to exercise the toolset, the clock, billing, capacity errors and cleanup checks end
to end. It has no SLO and no cost target yet; the real families (`serve_slo`, ...) arrive in M1
with the performance model.
"""

from __future__ import annotations

from infragym.sim import rng
from infragym.sim.catalog import GPUS, MODELS, fits
from infragym.sim.providers import cloud, modal
from infragym.sim.world import ResourceStatus, World
from infragym.tasks.schema import InfraTaskSpec, Split, stable_seed

FAMILY = "smoke_deploy"
MODEL_POOL = (
    "Qwen/Qwen2.5-1.5B-Instruct",
    "Qwen/Qwen2.5-7B-Instruct",
    "meta-llama/Llama-3.1-8B-Instruct",
    "mistralai/Mistral-7B-Instruct-v0.3",
    "Qwen/Qwen2.5-14B-Instruct",
    "Qwen/Qwen2.5-32B-Instruct",
)
MAX_SPEND_USD = 2.0


def _fitting_gpus_by_price(model: str) -> list[str]:
    m = MODELS[model]
    names = [g.name for g in GPUS.values() if fits(m, g, "bf16")]
    return sorted(names, key=lambda n: (GPUS[n].modal_usd_per_hour, n))


def generate(split: Split, index: int) -> InfraTaskSpec:
    seed = stable_seed(FAMILY, split, index)
    model = MODEL_POOL[int(rng.unit(seed, "gen/model", 0) * len(MODEL_POOL))]
    fitting = _fitting_gpus_by_price(model)
    # Half the tasks take away the cheapest GPU the model fits on, so the agent must read the
    # capacity error and pick another. At least one fitting GPU always remains.
    unavailable = (fitting[0],) if rng.unit(seed, "gen/capacity", 0) < 0.5 and len(fitting) > 1 else ()
    return InfraTaskSpec(
        family=FAMILY, seed=seed, model=model, unavailable_gpus=unavailable, max_spend_usd=MAX_SPEND_USD
    )


def prompt(spec: InfraTaskSpec) -> str:
    return (
        f"Deploy {spec.model} as an inference endpoint on Modal, in bf16, on any GPU it fits on, "
        "with min_containers=1 so it stays warm. Wait until the app's status is 'running', then "
        "submit its endpoint URL with cloud_submit. Leave no other apps running, and keep total "
        f"spend under ${spec.max_spend_usd:.2f}."
    )


def gold(spec: InfraTaskSpec, world: World) -> None:
    """A scripted solution, used by `Task.validate` and tests: cheapest available fitting GPU."""
    gpu = next(g for g in _fitting_gpus_by_price(spec.model) if g not in spec.unavailable_gpus)
    app = modal.deploy(world, app_name="serve", model=spec.model, gpu=gpu, min_containers=1)
    while world.resources[app["app_id"]].status is ResourceStatus.DEPLOYING:
        cloud.wait(world, seconds=60)
    cloud.submit(world, endpoint=app["endpoint"])
