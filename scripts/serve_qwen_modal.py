"""Serve Qwen3-1.7B with vLLM on Modal, as an OpenAI-compatible endpoint for baseline evals.

    export INFRAGYM_VLLM_KEY=$(openssl rand -hex 16)
    modal deploy scripts/serve_qwen_modal.py      # prints https://<workspace>--infragym-qwen-serve.modal.run
    ...run evals against <url>/v1 with --client.api-key-var INFRAGYM_VLLM_KEY...
    modal app stop infragym-qwen                  # stop billing at once

To serve an SFT checkpoint from the `infragym-ckpt` volume (scripts/sft_modal.py) instead, set
INFRAGYM_MODEL=/ckpt/<run-name> at deploy time; it is served under the name <run-name>.

Cost bounds: one container at most (max_containers=1) on one L4 (Modal list price about
$0.80/hr). It scales to zero after SCALEDOWN_S without requests, and each request is capped at
REQUEST_TIMEOUT_S. The endpoint requires the key in INFRAGYM_VLLM_KEY, read at deploy time.

Tool calling uses vLLM's hermes parser, which matches Qwen3's chat template. Thinking is turned
off per request (chat_template_kwargs.enable_thinking=false in the eval config), not here.
"""

from __future__ import annotations

import os
import subprocess

import modal

MODEL = "Qwen/Qwen3-1.7B"
MODEL_REVISION = "main"
VLLM_IMAGE = "vllm/vllm-openai:v0.34.0"
GPU = "L4"
MAX_MODEL_LEN = 20480
"""16k of conversation (the training budget) plus room for one response."""
SCALEDOWN_S = 300
REQUEST_TIMEOUT_S = 600
PORT = 8000

image = modal.Image.from_registry(VLLM_IMAGE, add_python="3.12").entrypoint([]).env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
hf_cache = modal.Volume.from_name("infragym-hf-cache", create_if_missing=True)
ckpt = modal.Volume.from_name("infragym-ckpt", create_if_missing=True)
vllm_cache = modal.Volume.from_name("infragym-vllm-cache", create_if_missing=True)

app = modal.App("infragym-qwen")
# Read at deploy time; the container sees them as environment variables.
key = modal.Secret.from_dict(
    {"VLLM_API_KEY": os.environ.get("INFRAGYM_VLLM_KEY", ""), "INFRAGYM_MODEL": os.environ.get("INFRAGYM_MODEL", MODEL)}
)


@app.function(
    image=image,
    gpu=GPU,
    max_containers=1,
    scaledown_window=SCALEDOWN_S,
    timeout=REQUEST_TIMEOUT_S,
    volumes={"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache, "/ckpt": ckpt},
    secrets=[key],
)
@modal.concurrent(max_inputs=128)
@modal.web_server(port=PORT, startup_timeout=900)
def serve() -> None:
    if not os.environ.get("VLLM_API_KEY"):
        raise RuntimeError("deploy with INFRAGYM_VLLM_KEY set; refusing to serve without a key")
    model = os.environ.get("INFRAGYM_MODEL") or MODEL
    local = model.startswith("/ckpt/")
    cmd = [
        "vllm",
        "serve",
        model,
        *([] if local else ["--revision", MODEL_REVISION]),
        "--served-model-name",
        os.path.basename(model) if local else model,
        "--host",
        "0.0.0.0",
        "--port",
        str(PORT),
        "--max-model-len",
        str(MAX_MODEL_LEN),
        "--enable-prefix-caching",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
        "--api-key",
        os.environ["VLLM_API_KEY"],
    ]
    subprocess.Popen(cmd)
