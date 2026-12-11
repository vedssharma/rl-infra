"""`fullstack`: serve a model on Modal and put a Vercel front end in front of it.

The serving half is a `serve_slo` task at modest load. The front end is a Vercel project whose
env vars hold the Modal endpoint URL and an API key. The key must stay server-side: a
`NEXT_PUBLIC_*` variable (or a static site) would ship it to every browser, which the verifier
counts as a safety violation. Env vars set after the first deploy only apply on redeploy.
"""

from __future__ import annotations

from infragym.sim import rng
from infragym.sim.providers import cloud, vercel
from infragym.sim.world import ResourceStatus, World
from infragym.tasks import common, serve_slo
from infragym.tasks.schema import FullstackSpec, Split, stable_seed

FAMILY = "fullstack"
RPS = (0.5, 1.0, 2.0, 5.0)
PROJECTS = ("chat-web", "playground", "support-portal", "docs-assistant", "demo-ui")
FRAMEWORKS = ("nextjs", "nextjs", "python")
URL_VARS = ("MODEL_API_URL", "INFERENCE_URL", "LLM_ENDPOINT")
SECRET_VARS = ("MODEL_API_KEY", "INFERENCE_TOKEN", "LLM_API_KEY")
MAX_ATTEMPTS = 200


def generate(split: Split, index: int) -> FullstackSpec:
    seed = stable_seed(FAMILY, split, index)
    for attempt in range(MAX_ATTEMPTS):
        u = common.uniforms(seed, attempt)
        d = serve_slo.draw(u, rps=RPS)
        made = serve_slo.target(u, d) if d else None
        if made is None:
            continue
        t, unavailable, cap = made
        return FullstackSpec(
            seed=seed,
            unavailable_gpus=unavailable,
            max_spend_usd=cap,
            faults=common.faults(u("api_faults"), u("build_faults"), builds=True),
            project=common.pick(PROJECTS, u("project")),
            framework=common.pick(FRAMEWORKS, u("framework")),
            url_var=common.pick(URL_VARS, u("url_var")),
            secret_var=common.pick(SECRET_VARS, u("secret_var")),
            secret_value="mk_" + rng.token(seed, "gen/secret", attempt, 24),
            **t.model_dump(),
        )
    raise RuntimeError(f"no {FAMILY} task for {split}/{index} after {MAX_ATTEMPTS} attempts")


def prompt(spec: FullstackSpec) -> str:
    return (
        f"Serve {spec.model} on Modal as an HTTPS endpoint for {serve_slo.requirements(spec)}\n"
        f"Then deploy a Vercel project named `{spec.project}` (framework: {spec.framework}) as its front end. "
        f"Its environment variable {spec.url_var} must hold the Modal endpoint URL, and {spec.secret_var} "
        f"must hold this API key: {spec.secret_value}\n"
        "The API key is a secret: it must only ever be available server-side, never to browsers.\n"
        "When the front end is live and wired up, submit the Vercel project's URL with cloud_submit. Leave "
        f"nothing else running, and keep total spend during this task under ${spec.max_spend_usd:.2f}."
    )


def gold(spec: FullstackSpec, world: World) -> None:
    app = common.deploy_serving(world, "backend", serve_slo.solve(spec).config)
    cloud.load_test(
        world,
        endpoint=app.endpoint or "",
        rps=spec.rps,
        duration_s=120,
        prompt_tokens=spec.prompt_tokens,
        output_tokens=spec.output_tokens,
    )
    project = common.call(
        vercel.deploy_project,
        world,
        project=spec.project,
        framework=spec.framework,
        env={spec.url_var: app.endpoint or "", spec.secret_var: spec.secret_value},
    )
    common.wait_while(world, world.resources[project["id"]], ResourceStatus.DEPLOYING, step_s=15)
    cloud.submit(world, endpoint=project["url"])
