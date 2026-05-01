"""
llm.py — Async streaming LLM via Ollama's OpenAI-compatible API.

Uses httpx for async streaming so the first tokens arrive quickly.
The conversation_history passed in should be a list of
{"role": "user"|"assistant", "content": "..."} dicts.
"""

from __future__ import annotations
import json
from typing import AsyncGenerator

import httpx

from config import CONFIG


async def warmup_kv_cache(conversation_history: list[dict]) -> None:
    """
    Send the current conversation prefix to Ollama with num_predict=1 so it
    prefills and caches the KV state for the system prompt + history.

    When the real request arrives moments later with the same prefix plus the
    new user message, Ollama reuses the cached KV and only computes attention
    for the new tokens — cutting TTFT by the prefill time for the history.
    """
    messages = [
        {"role": "system", "content": CONFIG["system_prompt"]},
        *conversation_history,
    ]
    payload = {
        "model": CONFIG["llm_model"],
        "messages": messages,
        "stream": False,
        "keep_alive": -1,
        "chat_template_kwargs": {"enable_thinking": False},
        "options": {"temperature": 0, "num_predict": 1},
    }
    url = f"{CONFIG['llm_base_url']}/v1/chat/completions"
    try:
        async with httpx.AsyncClient(timeout=15.0) as client:
            await client.post(url, json=payload)
    except Exception:
        pass  # Best-effort — never block the main flow


async def stream_llm_response(
    conversation_history: list[dict],
    thinking: bool = False,
) -> AsyncGenerator[str, None]:
    """
    Yield text chunks from the LLM as they arrive.
    The caller accumulates them into the full response string.
    """
    messages = [
        {"role": "system", "content": CONFIG["system_prompt"]},
        *conversation_history,
    ]

    # Gemma 4 thinking suppression: prefill the assistant turn with the
    # skip-thinking token so the model jumps straight to the response channel.
    if not thinking:
        messages.append({
            "role": "assistant",
            "content": "<|channel>thought\n<channel|>",
            "prefix": True,
        })

    payload = {
        "model": CONFIG["llm_model"],
        "messages": messages,
        "stream": True,
        "keep_alive": -1,
        "enable_thinking": thinking,
        "chat_template_kwargs": {"enable_thinking": thinking},
        **({"budget_tokens": CONFIG["thinking_budget"]} if thinking else {}),
        "options": {
            "temperature": CONFIG["llm_temperature"],
            "num_predict": CONFIG["llm_max_tokens"],
        },
    }

    url = f"{CONFIG['llm_base_url']}/v1/chat/completions"

    async with httpx.AsyncClient(timeout=120.0) as client:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()

            async for line in response.aiter_lines():
                if not line.startswith("data: "):
                    continue

                data = line[6:].strip()

                if data == "[DONE]":
                    break

                try:
                    obj = json.loads(data)
                except json.JSONDecodeError:
                    continue

                delta = obj.get("choices", [{}])[0].get("delta", {})
                # reasoning_content = internal thinking tokens (not spoken)
                if delta.get("reasoning_content"):
                    yield ("__thinking__", delta["reasoning_content"])
                elif delta.get("content"):
                    yield ("__content__", delta["content"])
