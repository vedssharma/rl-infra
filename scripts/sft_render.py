"""Tokenize InfraGym SFT rows for Qwen3 in non-thinking mode, with a loss mask on assistant turns.

At inference the policy writes each turn after a generation prompt that ends in an empty think
block (`<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n`, from enable_thinking=false). What the
earlier turns look like depends on who renders the history:

- a chat-completions server (vLLM, our evals) re-renders it with the chat template, which drops
  the empty think block from every assistant turn but the last;
- a token-level RL trainer usually extends the token sequence, so the think blocks it gave the
  model stay in the history.

`render(..., think_in_history=...)` produces either form. Training on a mix of both keeps the warm
start from depending on one. The loss covers each assistant turn's text, tool calls and
`<|im_end|>`, never the think block (part of the prompt at inference) or anything else.
"""

from __future__ import annotations

import json
from typing import Any

THINK = "<think>\n\n</think>\n\n"
START = "<|im_start|>assistant\n"
END = "<|im_end|>"


def _messages(row: dict[str, Any]) -> list[dict[str, Any]]:
    msgs = []
    for m in row["messages"]:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {**c, "function": {**c["function"], "arguments": json.loads(c["function"]["arguments"])}}
                for c in m["tool_calls"]
            ]
        msgs.append(m)
    while msgs and msgs[-1]["role"] != "assistant":  # nothing to learn after the last turn
        msgs.pop()
    return msgs


def render_text(tokenizer: Any, row: dict[str, Any], think_in_history: bool) -> tuple[str, list[tuple[int, int]]]:
    """The conversation as the model sees it, and the character spans the loss covers."""
    text = tokenizer.apply_chat_template(_messages(row), tools=row["tools"], tokenize=False, enable_thinking=False)
    starts = []
    i = text.find(START)
    while i != -1:
        starts.append(i)
        i = text.find(START, i + len(START))
    out, spans, pos = [], [], 0
    for k, s in enumerate(starts):
        body = s + len(START)
        out.append(text[pos:body])
        if text.startswith("<think>", body):  # the template's own think block (last turn): rebuild it below
            body = text.index("</think>", body) + len("</think>")
            while text.startswith("\n", body):
                body += 1
        if think_in_history or k == len(starts) - 1:
            out.append(THINK)
        end = text.index(END, body) + len(END)
        begin = sum(len(x) for x in out)
        out.append(text[body:end])
        spans.append((begin, begin + (end - body)))
        pos = end
    out.append(text[pos:])
    return "".join(out), spans


def render(tokenizer: Any, row: dict[str, Any], think_in_history: bool) -> tuple[list[int], list[int]]:
    """Token ids and a 0/1 loss mask of the same length."""
    text, spans = render_text(tokenizer, row, think_in_history)
    enc = tokenizer(text, return_offsets_mapping=True, add_special_tokens=False)
    mask = []
    for a, b in enc["offset_mapping"]:
        mask.append(int(any(s <= a and b <= e for s, e in spans) and b > a))
    return enc["input_ids"], mask
