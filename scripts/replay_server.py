"""A scripted "model" that replays InfraGym gold transcripts through vf-run.

An OpenAI-compatible /chat/completions endpoint. It finds the task by its prompt (the first
user message), counts the assistant turns so far, and answers with the next scripted turn's
text and tool calls. It also checks every tool result the environment returned against the
result recorded when the script was made, so a replay that drifts from the recording shows up
in the log as DIVERGED.

    uv run python scripts/make_sft_data.py scripts --split train --num-tasks 1200 -o gold.jsonl
    uv run python scripts/replay_server.py gold.jsonl --port 8765
    uv run vf-run @ configs/sft-gold.toml ...

Standard library only; one thread per request.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


def _norm(value: Any) -> Any:
    return json.loads(json.dumps(value))


class Replay:
    def __init__(self, path: str) -> None:
        self.scripts: dict[str, dict[str, Any]] = {}
        with open(path) as f:
            for line in f:
                row = json.loads(line)
                self.scripts[row["prompt"]] = row
        self.lock = threading.Lock()
        self.diverged: set[str] = set()
        self.served = 0

    def respond(self, body: dict[str, Any]) -> dict[str, Any]:
        messages = body.get("messages", [])
        prompt = next((m["content"] for m in messages if m.get("role") == "user"), None)
        if isinstance(prompt, list):  # content parts
            prompt = "".join(p.get("text", "") for p in prompt if isinstance(p, dict))
        row = self.scripts.get(prompt or "")
        if row is None:
            raise KeyError("no script for this prompt")
        self._check(row, messages)
        turn_index = sum(1 for m in messages if m.get("role") == "assistant")
        turns = row["turns"]
        if turn_index >= len(turns):
            message: dict[str, Any] = {"role": "assistant", "content": "Done."}
            finish = "stop"
        else:
            turn = turns[turn_index]
            calls = [
                {
                    "id": f"call_{turn_index}_{k}",
                    "type": "function",
                    "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                }
                for k, c in enumerate(turn["tool_calls"])
            ]
            message = {"role": "assistant", "content": turn["content"] or None, "tool_calls": calls}
            finish = "tool_calls"
        with self.lock:
            self.served += 1
        return {
            "id": f"replay-{time.time_ns()}",
            "object": "chat.completion",
            "created": int(time.time()),
            "model": body.get("model", "replay"),
            "choices": [{"index": 0, "message": message, "finish_reason": finish}],
            "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0},
        }

    def _check(self, row: dict[str, Any], messages: list[dict[str, Any]]) -> None:
        got = [m for m in messages if m.get("role") == "tool"]
        want = [c["result"] for t in row["turns"] for c in t["tool_calls"]]
        for k, m in enumerate(got):
            try:
                content = json.loads(m["content"]) if isinstance(m["content"], str) else m["content"]
            except json.JSONDecodeError:
                content = m["content"]
            if k >= len(want) or _norm(content) != _norm(want[k]):
                with self.lock:
                    if row["id"] not in self.diverged:
                        self.diverged.add(row["id"])
                        print(f"DIVERGED {row['id']} at tool result {k}", file=sys.stderr, flush=True)
                return


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("scripts", help="JSONL from `make_sft_data.py scripts`")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    replay = Replay(args.scripts)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self) -> None:
            if not self.path.rstrip("/").endswith("/chat/completions"):
                self.send_error(404)
                return
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))))
            try:
                payload, status = replay.respond(body), 200
            except KeyError as e:
                payload, status = {"error": {"message": str(e)}}, 400
            if status == 200 and body.get("stream"):
                self._stream(payload)
                return
            data = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def _stream(self, payload: dict[str, Any]) -> None:
            """The same answer as server-sent chat.completion.chunk events."""
            choice = payload["choices"][0]
            message = choice["message"]
            delta: dict[str, Any] = {"role": "assistant", "content": message.get("content")}
            if message.get("tool_calls"):
                delta["tool_calls"] = [{"index": k, **c} for k, c in enumerate(message["tool_calls"])]
            base = {k: payload[k] for k in ("id", "created", "model")} | {"object": "chat.completion.chunk"}
            events = [
                base | {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                base | {"choices": [{"index": 0, "delta": {}, "finish_reason": choice["finish_reason"]}]},
                base | {"choices": [], "usage": payload["usage"]},
            ]
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            for event in events:
                self.wfile.write(f"data: {json.dumps(event)}\n\n".encode())
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            self.close_connection = True

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"replaying {len(replay.scripts)} scripts on http://127.0.0.1:{args.port}/v1", flush=True)
    try:
        server.serve_forever()
    finally:
        print(f"served {replay.served} turns; {len(replay.diverged)} script(s) diverged", flush=True)


if __name__ == "__main__":
    main()
