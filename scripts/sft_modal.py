"""SFT warm start of Qwen3-1.7B on InfraGym gold transcripts, on one Modal H100 (PLAN.md 4.1).

    modal run scripts/sft_modal.py --data data/sft/infragym-gold.jsonl --run-name sft-gold-v1
    # a short run that keeps early checkpoints, to pick a weaker warm start:
    modal run scripts/sft_modal.py --data ... --run-name sft-weak --max-steps 24 --save-steps 6,10,16 --constant-lr

Full fine-tune with fp32 master weights and bf16 autocast, AdamW, cosine schedule. Loss only on
assistant turns (`sft_render.py`). Each transcript gets one form per epoch, with or without the
empty think blocks in its history, at random. 3% of transcripts are held out for a validation loss.
The checkpoint goes to the `infragym-ckpt` volume at /ckpt/<run-name>.
`serve_qwen_modal.py` serves it with INFRAGYM_MODEL=/ckpt/<run-name>.

Cost bounds: one H100 (Modal list price about $3.95/hr), and the function times out after
TIMEOUT_S. About 1.2k transcripts x 3 epochs take roughly 20-30 minutes.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from pathlib import Path

import modal

BASE_MODEL = "Qwen/Qwen3-1.7B"
GPU = "H100"
TIMEOUT_S = 2 * 3600

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", "transformers==4.57.1", "accelerate", "jinja2", "hf_transfer")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
    .add_local_file(Path(__file__).with_name("sft_render.py"), "/root/sft_render.py")
)
hf_cache = modal.Volume.from_name("infragym-hf-cache", create_if_missing=True)
ckpt = modal.Volume.from_name("infragym-ckpt", create_if_missing=True)
app = modal.App("infragym-sft")


@app.function(
    image=image,
    gpu=GPU,
    timeout=TIMEOUT_S,
    volumes={"/root/.cache/huggingface": hf_cache, "/ckpt": ckpt},
)
def train(
    rows: list[dict],
    run_name: str,
    epochs: int = 3,
    lr: float = 1e-5,
    seqs_per_step: int = 16,
    max_tokens_per_micro: int = 24_000,
    max_len: int = 12_288,
    seed: int = 0,
    max_steps: int = 0,
    save_steps: tuple[int, ...] = (),
    constant_lr: bool = False,
) -> dict:
    """Train; save the final model to /ckpt/<run_name>, and each step in save_steps to /ckpt/<run_name>-s<step>.

    max_steps > 0 stops early. constant_lr holds lr after a 2-step warmup instead of a cosine decay,
    so a checkpoint saved at step k is the model trained for k steps at that lr (for picking a weak
    warm start)."""
    import sys

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    sys.path.insert(0, "/root")
    from sft_render import render

    rng = random.Random(seed)
    torch.manual_seed(seed)
    tok = AutoTokenizer.from_pretrained(BASE_MODEL)
    model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32, attn_implementation="sdpa")
    model.to("cuda")
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False

    rows = list(rows)
    rng.shuffle(rows)
    n_val = max(8, len(rows) * 3 // 100)
    val_rows, train_rows = rows[:n_val], rows[n_val:]

    def encode(row: dict, think: bool) -> tuple[list[int], list[int]]:
        ids, mask = render(tok, row, think)
        return ids[:max_len], mask[:max_len]

    # Both forms of every transcript, tokenized once.
    forms = {(i, t): encode(r, t) for i, r in enumerate(train_rows) for t in (False, True)}
    val = [encode(r, False) for r in val_rows] + [encode(r, True) for r in val_rows]
    steps_per_epoch = math.ceil(len(train_rows) / seqs_per_step)
    total_steps = steps_per_epoch * epochs
    if max_steps:
        total_steps = min(total_steps, max_steps)
    warmup = 2 if constant_lr else max(1, total_steps // 20)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0, eps=1e-8)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (
            min(1.0, (s + 1) / warmup)
            * (1.0 if constant_lr else 0.5 * (1 + math.cos(math.pi * min(1.0, s / total_steps))))
        ),
    )

    def save(out: str, extra: dict) -> None:
        """bf16 weights for serving; the fp32 training copy stays as it is."""
        model.config.use_cache, model.config.torch_dtype = True, torch.bfloat16
        state = {k: v.to(torch.bfloat16) for k, v in model.state_dict().items()}
        model.save_pretrained(out, state_dict=state, safe_serialization=True)
        model.config.use_cache, model.config.torch_dtype = False, torch.float32
        tok.save_pretrained(out)
        meta = {"lr": lr, "seqs_per_step": seqs_per_step, "base": BASE_MODEL, "constant_lr": constant_lr}
        with open(os.path.join(out, "sft_history.json"), "w") as f:
            json.dump(history | meta | extra, f)
        ckpt.commit()

    def micro_batches(seqs: list[tuple[list[int], list[int]]]):
        seqs = sorted(seqs, key=lambda x: len(x[0]))
        batch: list[tuple[list[int], list[int]]] = []
        for s in seqs:
            if batch and (len(batch) + 1) * max(len(s[0]), len(batch[-1][0])) > max_tokens_per_micro:
                yield batch
                batch = []
            batch.append(s)
        if batch:
            yield batch

    def tensors(batch):
        n = max(len(ids) for ids, _ in batch)
        ids = torch.full((len(batch), n), tok.pad_token_id, dtype=torch.long)
        labels = torch.full((len(batch), n), -100, dtype=torch.long)
        attn = torch.zeros((len(batch), n), dtype=torch.long)
        for k, (x, m) in enumerate(batch):
            ids[k, : len(x)] = torch.tensor(x)
            attn[k, : len(x)] = 1
            labels[k, : len(x)] = torch.tensor([t if keep else -100 for t, keep in zip(x, m, strict=True)])
        return ids.cuda(), labels.cuda(), attn.cuda()

    def loss_sum(batch) -> tuple[torch.Tensor, int]:
        # Project only the positions that predict a target token: about 400 per transcript, so the
        # (tokens x 152k vocab) logits never exist for the long prompt.
        ids, labels, attn = tensors(batch)
        targets = labels[:, 1:]
        keep = targets != -100
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = model.model(input_ids=ids, attention_mask=attn).last_hidden_state[:, :-1][keep]
            logits = model.lm_head(hidden).float()
        loss = torch.nn.functional.cross_entropy(logits, targets[keep], reduction="sum")
        return loss, int(keep.sum())

    @torch.no_grad()
    def validate() -> float:
        model.eval()
        total, count = 0.0, 0
        for b in micro_batches(val):
            loss, n = loss_sum(b)
            total, count = total + loss.item(), count + n
        model.train()
        return total / max(count, 1)

    history = {"val_loss": [validate()], "train_loss": []}
    print(f"train {len(train_rows)}, val {len(val_rows)} transcripts; {total_steps} steps")
    print(f"val loss before training {history['val_loss'][0]:.4f}")
    model.train()
    step, t0 = 0, time.time()
    saved = []
    for epoch in range(epochs):
        if step >= total_steps:
            break
        order = list(range(len(train_rows)))
        rng.shuffle(order)
        for start in range(0, len(order), seqs_per_step):
            seqs = [forms[(i, rng.random() < 0.5)] for i in order[start : start + seqs_per_step]]
            n_target = sum(sum(m[1:]) for _, m in seqs)
            total = 0.0
            for b in micro_batches(seqs):
                loss, _ = loss_sum(b)
                (loss / n_target).backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            history["train_loss"].append(total / n_target)
            if step % 10 == 0 or step == total_steps or step in save_steps:
                lr_now = sched.get_last_lr()[0]
                print(f"step {step}/{total_steps} loss {total / n_target:.4f} lr {lr_now:.2e} {time.time() - t0:.0f}s")
            if step in save_steps:
                val_loss = validate()
                print(f"step {step}: val loss {val_loss:.4f}; saving")
                save(f"/ckpt/{run_name}-s{step}", {"step": step, "step_val_loss": val_loss})
                saved.append({"step": step, "val_loss": val_loss})
            if step >= total_steps:
                break
        history["val_loss"].append(validate())
        print(f"epoch {epoch + 1}: val loss {history['val_loss'][-1]:.4f}")

    out = f"/ckpt/{run_name}"
    save(out, {"epochs": epochs, "steps": step})
    return {
        "path": out,
        "steps": step,
        "seconds": round(time.time() - t0),
        "saved": saved,
        **{k: v[-1] for k, v in history.items()},
    }


@app.local_entrypoint()
def main(
    data: str,
    run_name: str,
    epochs: int = 3,
    lr: float = 1e-5,
    limit: int = 0,
    max_steps: int = 0,
    save_steps: str = "",
    constant_lr: bool = False,
) -> None:
    with open(data) as f:
        rows = [json.loads(line) for line in f]
    if limit:
        rows = rows[:limit]
    print(f"{len(rows)} transcripts from {data}")
    steps = tuple(int(x) for x in save_steps.split(",") if x)
    result = train.remote(
        rows, run_name, epochs=epochs, lr=lr, max_steps=max_steps, save_steps=steps, constant_lr=constant_lr
    )
    print(result)
