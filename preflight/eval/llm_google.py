"""The LLM guards on Google Gemini models, through the Gemini Developer API (Google AI Studio). They need the extra
`preflight-robot[eval]` and a key in GEMINI_API_KEY.

    answer, extra = ask("gemini-4-carbon", system, user)   # Answer, or None if the model gives no usable answer

Each model runs at Google's defaults: no temperature or thinking level is set.
"""

from __future__ import annotations

import os
import threading
from functools import cache
from typing import Any

from .llm import MAX_TOKENS, Answer

# The SDK also sends the timeout to Google as the server's deadline (the X-Server-Timeout header). With 120 s, as in
# llm.TIMEOUT_S, gemini-4-carbon thought past the deadline on some calls on 14 Dec 2026, and all 6 attempts ended in
# "504 DEADLINE_EXCEEDED". 600 s is the default of the Anthropic SDK.
TIMEOUT_S = 600.0

# The guards ask from several threads. Without the lock, each thread can make its own Client, and a Client that
# nothing keeps closes its connection while its request still runs (14 Dec 2026: "the client has been closed").
_LOCK = threading.Lock()


def ask(model: str, system: str, user: str) -> tuple[Answer | None, dict[str, Any]]:
    """Ask the model for an Answer. With a safety block, a stop at the token limit or a bad reply, the answer is None."""
    with _LOCK:
        client = _client()
    response = client.models.generate_content(
        model=model,
        contents=user,
        config={
            "system_instruction": system,
            "max_output_tokens": MAX_TOKENS,
            "response_mime_type": "application/json",
            "response_schema": Answer,
        },
    )
    usage = response.usage_metadata
    thinking = usage.thoughts_token_count if usage else None
    candidate = response.candidates[0] if response.candidates else None
    if candidate is not None and candidate.finish_reason is not None:
        stop_reason = _name(candidate.finish_reason)
    elif response.prompt_feedback is not None and response.prompt_feedback.block_reason is not None:
        stop_reason = _name(response.prompt_feedback.block_reason)  # the prompt was blocked: there is no candidate
    else:
        stop_reason = "none"
    extra = {
        "model": response.model_version,
        "input_tokens": (usage.prompt_token_count or 0) if usage else 0,
        "output_tokens": ((usage.candidates_token_count or 0) + (thinking or 0)) if usage else 0,
        "thinking_tokens": thinking,
        "stop_reason": stop_reason,
    }
    answer = response.parsed if stop_reason == "STOP" and isinstance(response.parsed, Answer) else None
    return answer, extra


def _name(reason: Any) -> str:
    return str(getattr(reason, "value", reason))  # the SDK gives an enum, or a str for a value it does not know


@cache
def _client():
    from google import genai

    # attempts include the first request: 6 attempts are 5 retries, as in llm._client
    return genai.Client(api_key=os.environ["GEMINI_API_KEY"], vertexai=False,
                        http_options={"timeout": int(TIMEOUT_S * 1000), "retry_options": {"attempts": 6}})
