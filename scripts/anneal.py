"""Arm A3: anneal lambda from 1 to 0 over training through prime-rl's control API (PLAN.md 4.2).

A3 trains on R_outcome + lambda * partial_gated. The env never sees the training step, so lambda
cannot reach the reward function. Instead the arm has two train sources on the same tasks:
`infragym-train` trains on `outcome` and `infragym-train-blend` on `outcome_plus_partial_gated`
(R_outcome + partial_gated). A share lambda of groups is drawn from the blend source. Each group
comes from one source, and a GRPO advantage is the reward minus its group's mean, so the expected
advantage is A_outcome + lambda * A_partial_gated: the same as the lambda-weighted reward, with
more variance.

Source `ratio` is a live field of the orchestrator config. This scheduler runs beside the run,
polls the orchestrator's control API (`[orchestrator.control]`) and submits the new ratios
whenever lambda changes. An update queued after step k ships applies from step k + 2: the
orchestrator applies updates right after shipping a step, before dispatching the next one, and
the update for step k + 1 was settled when step k shipped. Groups already in flight keep their
source, so lambda lags the schedule by up to `max_staleness` steps. Stdlib only, so it runs with
any Python in the training container.
"""

from __future__ import annotations

import copy
import json
import math
import os
import threading
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any

OUTCOME_SOURCE = "infragym-train"
BLEND_SOURCE = "infragym-train-blend"
MIN_RATIO = 1e-6
"""prime-rl requires ratio > 0, so a source that is off keeps this weight: one group in a million."""
APPLY_LAG = 2
"""An update submitted after step k ships applies from step k + APPLY_LAG."""


def lam(step: int, max_steps: int) -> float:
    """Lambda for the groups of training step `step` (1-indexed): 1 at step 1, 0 at the last step,
    linear in between."""
    if max_steps <= 1:
        return 0.0
    return min(1.0, max(0.0, 1.0 - (step - 1) / (max_steps - 1)))


def ratios(lam_: float) -> dict[str, float]:
    return {OUTCOME_SOURCE: max(1.0 - lam_, MIN_RATIO), BLEND_SOURCE: max(lam_, MIN_RATIO)}


def _sources(config: dict[str, Any]) -> dict[str, dict[str, Any]]:
    sources = {source.get("name"): source for source in config["train"]["source"]}
    missing = {OUTCOME_SOURCE, BLEND_SOURCE} - sources.keys()
    if missing:
        raise ValueError(f"the A3 config needs train sources {sorted(missing)}")
    return sources


def with_lambda(config: dict[str, Any], lam_: float) -> dict[str, Any]:
    """A copy of the orchestrator config with the source ratios for `lam_`."""
    new = copy.deepcopy(config)
    for name, source in _sources(new).items():
        if name in (OUTCOME_SOURCE, BLEND_SOURCE):
            source["ratio"] = ratios(lam_)[name]
    return new


def _due_step(snapshot: dict[str, Any]) -> int:
    """The first step an update submitted now would apply to."""
    return (snapshot.get("step") or 0) + APPLY_LAG


def _max_steps(snapshot: dict[str, Any]) -> int:
    max_steps = snapshot["config"].get("max_steps")
    if not max_steps:
        raise ValueError("A3 needs max_steps: lambda anneals to 0 at the last step")
    return int(max_steps)


def next_update(snapshot: dict[str, Any]) -> tuple[int, float] | None:
    """The (step, lambda) to submit given a `GET /v1/config` snapshot, or None if the config
    already has the ratios for that step or the schedule is over."""
    step, max_steps = _due_step(snapshot), _max_steps(snapshot)
    if step > max_steps:
        return None
    lam_ = lam(step, max_steps)
    sources = _sources(snapshot["config"])
    if all(math.isclose(float(sources[name]["ratio"]), ratio, rel_tol=1e-9) for name, ratio in ratios(lam_).items()):
        return None
    return step, lam_


class Client:
    """The orchestrator's control API, `http://127.0.0.1:8041` on a single node."""

    def __init__(self, base_url: str, timeout: float = 30.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout = timeout
        token = os.environ.get("PRIME_RL_ADMIN_TOKEN")
        self.headers = {"Content-Type": "application/json", **({"X-Prime-Admin-Token": token} if token else {})}

    def _call(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = json.dumps(body).encode() if body is not None else None
        request = urllib.request.Request(self.base_url + path, data=data, method=method, headers=self.headers)
        with urllib.request.urlopen(request, timeout=self.timeout) as response:
            return json.loads(response.read())

    def config(self) -> dict[str, Any]:
        return self._call("GET", "/v1/config")

    def update_config(self, config: dict[str, Any]) -> dict[str, Any]:
        return self._call("POST", "/v1/actions", {"type": "update_config", "config": config})


def tick(client: Client, log: Callable[[str], None] = print) -> bool:
    """Submit the next ratio update if one is due. Returns False once the schedule is over."""
    snapshot = client.config()
    if _due_step(snapshot) > _max_steps(snapshot):
        return False
    update = next_update(snapshot)
    if update is None:
        return True
    step, lam_ = update
    try:
        action = client.update_config(with_lambda(snapshot["config"], lam_))
    except urllib.error.HTTPError as error:
        if error.code == 409:  # an update is still queued, or the config moved: try again next poll
            return True
        raise
    log(f"[anneal] lambda {lam_:.3f} from step {step} (step {snapshot.get('step')} shipped), action {action.get('id')}")
    return True


def run(base_url: str, stop: threading.Event, poll_s: float = 5.0, log: Callable[[str], None] = print) -> None:
    """Poll until the schedule is over or `stop` is set. The control API comes up with the
    orchestrator, so connection errors are retried quietly; HTTP errors are logged and retried."""
    client = Client(base_url)
    while not stop.wait(poll_s):
        try:
            if not tick(client, log):
                log("[anneal] schedule done")
                return
        except urllib.error.HTTPError as error:
            log(f"[anneal] control API error {error.code}: {error.read().decode(errors='replace')[:500]}")
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        except (KeyError, ValueError) as error:
            log(f"[anneal] cannot schedule, stopping: {error!r}")
            return
