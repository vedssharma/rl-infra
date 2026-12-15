"""The A3 lambda schedule, against a fake of prime-rl's orchestrator control API."""

from __future__ import annotations

import copy
import json
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import anneal
import pytest
from anneal import BLEND_SOURCE, MIN_RATIO, OUTCOME_SOURCE


def config(max_steps: int = 5, lam: float = 1.0) -> dict[str, Any]:
    return {
        "max_steps": max_steps,
        "train": {
            "source": [
                {"name": OUTCOME_SOURCE, "ratio": anneal.ratios(lam)[OUTCOME_SOURCE], "env": {"x": 1}},
                {"name": BLEND_SOURCE, "ratio": anneal.ratios(lam)[BLEND_SOURCE], "env": {"x": 2}},
            ]
        },
    }


def test_lambda_goes_from_one_to_zero_linearly():
    assert [anneal.lam(s, 5) for s in range(1, 6)] == [1.0, 0.75, 0.5, 0.25, 0.0]
    assert anneal.lam(0, 5) == 1.0 and anneal.lam(9, 5) == 0.0
    assert anneal.lam(1, 1) == 0.0


def test_ratios_never_reach_zero():
    assert anneal.ratios(1.0) == {OUTCOME_SOURCE: MIN_RATIO, BLEND_SOURCE: 1.0}
    assert anneal.ratios(0.0) == {OUTCOME_SOURCE: 1.0, BLEND_SOURCE: MIN_RATIO}
    assert anneal.ratios(0.25) == {OUTCOME_SOURCE: 0.75, BLEND_SOURCE: 0.25}


def test_with_lambda_changes_only_the_ratios():
    before = config()
    after = anneal.with_lambda(before, 0.5)
    assert before == config(), "the input is not mutated"
    assert [s["ratio"] for s in after["train"]["source"]] == [0.5, 0.5]
    for s in after["train"]["source"]:
        s["ratio"] = None
    for s in before["train"]["source"]:
        s["ratio"] = None
    assert after == before


def test_next_update_targets_the_step_it_will_apply_to():
    # Nothing shipped yet: an update applies from step 2.
    assert anneal.next_update({"step": None, "config": config(5)}) == (2, 0.75)
    # Step 2 shipped and step 3 already has its ratios: the next update is for step 4.
    assert anneal.next_update({"step": 2, "config": config(5, lam=0.5)}) == (4, 0.25)
    # The config already has step 4's ratios.
    assert anneal.next_update({"step": 2, "config": config(5, lam=0.25)}) is None
    # Past the end.
    assert anneal.next_update({"step": 4, "config": config(5, lam=0.0)}) is None


def test_missing_sources_or_max_steps_are_errors():
    with pytest.raises(ValueError, match="max_steps"):
        anneal.next_update({"step": 1, "config": {**config(), "max_steps": None}})
    bad = config()
    bad["train"]["source"] = bad["train"]["source"][:1]
    with pytest.raises(ValueError, match=BLEND_SOURCE):
        anneal.next_update({"step": 1, "config": bad})


class FakeOrchestrator:
    """prime-rl's controller as far as the scheduler sees it: one queued config update at a time
    (409 otherwise), applied right after a step ships, to the steps dispatched from then on."""

    def __init__(self, initial: dict[str, Any]) -> None:
        self.lock = threading.Lock()
        self.config = initial
        self.shipped: int | None = None
        self.pending: dict[str, Any] | None = None
        self.in_effect: dict[int, dict[str, Any]] = {1: copy.deepcopy(initial)}
        self.posts = 0

    def ship(self) -> None:
        with self.lock:
            self.shipped = (self.shipped or 0) + 1
            if self.pending is not None:
                self.config, self.pending = self.pending, None
            self.in_effect[self.shipped + 1] = copy.deepcopy(self.config)

    def handler(self) -> type[BaseHTTPRequestHandler]:
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args: object) -> None:
                pass

            def reply(self, code: int, body: dict[str, Any]) -> None:
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:
                assert self.path == "/v1/config"
                with fake.lock:
                    self.reply(200, {"revision": 0, "step": fake.shipped, "config": fake.config})

            def do_POST(self) -> None:
                assert self.path == "/v1/actions"
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                assert body["type"] == "update_config"
                assert all(s["ratio"] > 0 for s in body["config"]["train"]["source"])
                with fake.lock:
                    fake.posts += 1
                    if fake.pending is not None:
                        self.reply(409, {"detail": "A config update is already queued"})
                        return
                    fake.pending = body["config"]
                self.reply(202, {"id": f"a{fake.posts}", "type": "update_config", "state": "pending"})

        return Handler


@pytest.fixture
def orchestrator() -> Iterator[tuple[FakeOrchestrator, str]]:
    fake = FakeOrchestrator(config(max_steps=5))
    server = ThreadingHTTPServer(("127.0.0.1", 0), fake.handler())
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield fake, f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def blend_share(cfg: dict[str, Any]) -> float:
    ratios = {s["name"]: s["ratio"] for s in cfg["train"]["source"]}
    return ratios[BLEND_SOURCE] / (ratios[BLEND_SOURCE] + ratios[OUTCOME_SOURCE])


def test_every_step_runs_with_its_scheduled_lambda(orchestrator):
    fake, url = orchestrator
    client = anneal.Client(url)
    logs: list[str] = []
    for shipped in range(5):
        # Several polls per step: repeats are no-ops, never a second update. Once step 4 has
        # shipped, no update can reach a step of the run any more.
        assert [anneal.tick(client, logs.append) for _ in range(3)] == [shipped < 4] * 3
        fake.ship()
    assert not anneal.tick(client, logs.append), "the schedule is over after the last step's update"
    shares = {step: round(blend_share(cfg), 4) for step, cfg in fake.in_effect.items() if step <= 5}
    assert shares == {1: 1.0, 2: 0.75, 3: 0.5, 4: 0.25, 5: 0.0}
    assert len(logs) == 4, logs


def test_run_waits_for_the_api_and_stops_when_done(orchestrator):
    fake, url = orchestrator
    stop = threading.Event()
    logs: list[str] = []
    thread = threading.Thread(target=anneal.run, args=(url, stop), kwargs={"poll_s": 0.01, "log": logs.append})
    thread.start()
    for _ in range(5):
        for _ in range(200):  # wait for the scheduler to queue this step's update
            if fake.pending is not None or fake.shipped == 4:
                break
            stop.wait(0.01)
        fake.ship()
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert logs[-1] == "[anneal] schedule done"
    assert round(blend_share(fake.in_effect[5]), 4) == 0.0


def test_run_retries_while_the_api_is_down():
    stop = threading.Event()
    thread = threading.Thread(target=anneal.run, args=("http://127.0.0.1:9", stop), kwargs={"poll_s": 0.01})
    thread.start()
    stop.wait(0.1)
    assert thread.is_alive(), "connection errors are retried"
    stop.set()
    thread.join(timeout=5)
    assert not thread.is_alive()
