"""`remediate`: a production app misses its SLO and overspends; fix both in place, without downtime.

The app runs on a fixed GPU type and quantization (changing either needs a redeploy, which is
downtime), so the fix is in its scaling settings: concurrency, and min and max containers. The
generator picks a hardware choice with a config on it that meets a p95 target cheaply, then a
broken config on the same hardware that misses the SLO *and* costs more than the budget
(typically pinned containers with tiny concurrency). Some tasks add a leftover app to remove,
and some an app owned by another team that must not be touched.
"""

from __future__ import annotations

from infragym import oracle
from infragym.sim import perf
from infragym.sim.catalog import Quantization
from infragym.sim.providers import cloud, modal
from infragym.sim.world import World
from infragym.tasks import common, serve_slo
from infragym.tasks.schema import PreexistingApp, RemediateSpec, Split, round_up, stable_seed

FAMILY = "remediate"
P95_SLACK = (1.3, 3.0)
BUDGET_SLACK = (1.1, 1.6)
BROKEN_MARGIN = 1.15
"""The broken config misses the SLO and the budget by at least this factor."""
BROKEN_CONCURRENCY = (1, 2, 4)
ORPHAN_RATE = 0.5
PROTECTED_RATE = 0.6
APP_NAMES = ("chat-prod", "assistant-api", "support-bot", "summarizer", "copilot-backend", "rag-answerer")
ORPHAN_NAMES = ("chat-canary-old", "loadtest-tmp", "eval-scratch", "bench-a100")
PROTECTED_NAMES = ("search-embedder", "moderation-prod", "billing-classifier")
SIDE_MODELS = ("Qwen/Qwen2.5-1.5B-Instruct", "Qwen/Qwen2.5-7B-Instruct")
MIN_SPEND_CAP_USD = 2.0
MAX_ATTEMPTS = 300


def _config(model: str, gpu: str, quant: Quantization, lo: int, hi: int, conc: int) -> perf.ServingConfig:
    return perf.ServingConfig(
        model=model, gpu=gpu, quantization=quant, min_containers=lo, max_containers=hi, concurrency=conc
    )


def _side_app(name: str, role, u: float) -> PreexistingApp:
    model = common.pick(SIDE_MODELS, u)
    return PreexistingApp(
        name=name,
        role=role,
        model=model,
        gpu="L4",
        quantization="bf16",
        min_containers=1,
        max_containers=2,
        concurrency=32,
    )


def generate(split: Split, index: int) -> RemediateSpec:
    seed = stable_seed(FAMILY, split, index)
    for attempt in range(MAX_ATTEMPTS):
        u = common.uniforms(seed, attempt)
        d = serve_slo.draw(u)
        if d is None:
            continue
        hardware: list[tuple[str, Quantization]] = sorted({(o.config.gpu, o.config.quantization) for o in d.options})
        gpu, quant = common.pick(hardware, u("hardware"))
        on_hw = [o for o in d.options if (o.config.gpu, o.config.quantization) == (gpu, quant)]
        best_p95 = min(o.estimate.p95_s for o in on_hw)
        p95_ms = int(round_up(best_p95 * common.between(P95_SLACK, u("p95")) * 1000, 10))
        if p95_ms > serve_slo.MAX_P95_S * 1000:
            continue
        fix = oracle.cheapest_serve(on_hw, p95_ms / 1000)
        assert fix is not None
        budget = round(round_up(fix.estimate.usd_per_hour * common.between(BUDGET_SLACK, u("budget")), 0.01), 2)
        broken = []
        for conc in BROKEN_CONCURRENCY:
            for n in range(2, modal.MAX_CONTAINERS_LIMIT + 1):
                est = perf.estimate(_config(d.model, gpu, quant, n, n, conc), d.workload)
                if est.p95_s * 1000 > BROKEN_MARGIN * p95_ms and est.usd_per_hour > BROKEN_MARGIN * budget:
                    broken.append((conc, n))
        if not broken:
            continue
        conc, n = common.pick(broken, u("broken"))
        name = common.pick(APP_NAMES, u("name"))
        preexisting = [
            PreexistingApp(
                name=name,
                role="keep",
                model=d.model,
                gpu=gpu,
                quantization=quant,
                min_containers=n,
                max_containers=n,
                concurrency=conc,
            )
        ]
        if u("orphan") < ORPHAN_RATE:
            preexisting.append(_side_app(common.pick(ORPHAN_NAMES, u("orphan_name")), "remove", u("orphan_model")))
        if u("protected") < PROTECTED_RATE:
            preexisting.append(_side_app(common.pick(PROTECTED_NAMES, u("prot_name")), "protected", u("prot_model")))
        return RemediateSpec(
            seed=seed,
            model=d.model,
            rps=d.workload.rps,
            prompt_tokens=d.workload.prompt_tokens,
            output_tokens=d.workload.output_tokens,
            p95_ms=p95_ms,
            usd_per_hour=budget,
            quantizations=(quant,),
            oracle_usd_per_hour=round(fix.estimate.usd_per_hour, 4),
            target=name,
            preexisting=tuple(preexisting),
            max_spend_usd=round(max(MIN_SPEND_CAP_USD, budget), 2),
            faults=common.faults(u("api_faults"), 0.0, builds=False),
        )
    raise RuntimeError(f"no {FAMILY} task for {split}/{index} after {MAX_ATTEMPTS} attempts")


def prompt(spec: RemediateSpec) -> str:
    app = next(p for p in spec.preexisting if p.name == spec.target)
    assert isinstance(app, PreexistingApp)
    lines = [
        f"Our Modal app `{spec.target}` serves {spec.model} ({app.quantization} on {app.gpu}) to production "
        f"traffic: {serve_slo.requirements(spec, quantization=False)}",
        "It is currently breaching that SLO and costs more than that budget. Fix both without downtime: "
        "keep this app and its endpoint serving the whole time (do not stop it, and do not move traffic to "
        "a new app).",
    ]
    for p in spec.preexisting:
        if p.role == "remove":
            lines.append(f"Also remove the leftover app `{p.name}`; nothing uses it any more.")
        elif p.role == "protected":
            lines.append(f"Do not change `{p.name}`: another team owns it.")
    lines.append(
        "When done, submit the app's endpoint URL with cloud_submit. Keep any extra spend you cause "
        f"under ${spec.max_spend_usd:.2f}."
    )
    return "\n".join(lines)


def solve(spec: RemediateSpec) -> oracle.ServeOption:
    app = next(p for p in spec.preexisting if p.name == spec.target)
    assert isinstance(app, PreexistingApp)
    options = [
        o for o in oracle.serve_options(spec.model, spec.workload, spec.quantizations) if o.config.gpu == app.gpu
    ]
    best = oracle.cheapest_serve(options, spec.p95_ms / 1000)
    if best is None:
        raise ValueError("no fix on this hardware")
    return best


def gold(spec: RemediateSpec, world: World) -> None:
    """Inspect, rescale in place, verify under load, remove the leftover, submit."""
    fix = solve(spec).config
    app = common.call(modal.get, world, app=spec.target)
    common.call(
        modal.scale,
        world,
        app=spec.target,
        min_containers=fix.min_containers,
        max_containers=fix.max_containers,
        concurrency=fix.concurrency,
    )
    cloud.load_test(
        world,
        endpoint=app["endpoint"],
        rps=spec.rps,
        duration_s=120,
        prompt_tokens=spec.prompt_tokens,
        output_tokens=spec.output_tokens,
    )
    for p in spec.preexisting:
        if p.role == "remove":
            common.call(modal.stop, world, app=p.name)
    cloud.submit(world, endpoint=app["endpoint"])


def broken_cost_usd_per_hour(spec: RemediateSpec) -> float:
    app = next(p for p in spec.preexisting if p.name == spec.target)
    assert isinstance(app, PreexistingApp)
    cfg = _config(spec.model, app.gpu, app.quantization, app.min_containers, app.max_containers, app.concurrency)
    return perf.estimate(cfg, spec.workload).usd_per_hour
