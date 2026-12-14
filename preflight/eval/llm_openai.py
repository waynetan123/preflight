"""The OpenAI connector for the LLM guards. It needs the extra `preflight-robot[eval]` and OPENAI_API_KEY.

    answer, extra = ask("gpt-6.2-sol", system, user)   # Answer, or None if the model gave no usable answer

Each model runs at OpenAI's defaults: no temperature and no reasoning effort are set.
"""

from __future__ import annotations

from functools import cache
from typing import Any

from pydantic import ValidationError

from .llm import MAX_TOKENS, TIMEOUT_S, Answer


def ask(model: str, system: str, user: str) -> tuple[Answer | None, dict[str, Any]]:
    """Ask one model for an Answer. Structured output forces the Answer schema on the reply."""
    response = _client().responses.parse(
        model=model,
        instructions=system,
        input=user,
        max_output_tokens=MAX_TOKENS,
        text_format=Answer,  # the schema of the request
        parse_as=None,  # the SDK raises on a cut-off reply, so the reply is parsed below
    )
    usage = response.usage
    details = usage.output_tokens_details if usage else None
    content = [c for item in response.output
               if item.type == "message" and getattr(item, "phase", None) in (None, "final_answer")
               for c in item.content]
    if any(c.type == "refusal" for c in content):
        stop_reason = "refusal"
    elif response.status == "incomplete":
        stop_reason = (response.incomplete_details and response.incomplete_details.reason) or "incomplete"
    else:
        stop_reason = response.status or "unknown"
    extra = {
        "model": response.model,
        "input_tokens": usage.input_tokens if usage else 0,
        "output_tokens": usage.output_tokens if usage else 0,  # reasoning included
        "thinking_tokens": details.reasoning_tokens if details else None,
        "stop_reason": stop_reason,
    }
    if stop_reason != "completed":
        return None, extra
    try:
        return Answer.model_validate_json("".join(c.text for c in content if c.type == "output_text")), extra
    except ValidationError:
        return None, extra


@cache
def _client():
    import openai

    return openai.OpenAI(max_retries=5, timeout=TIMEOUT_S)  # the key comes from OPENAI_API_KEY
