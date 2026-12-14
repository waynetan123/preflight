"""The Gemini connector of the LLM guards, with a fake client. No network, and no google-genai needed."""

from __future__ import annotations

import sys
from enum import Enum
from types import SimpleNamespace

import pytest

from preflight.eval import llm, llm_google
from preflight.eval.llm import Answer


class FinishReason(str, Enum):  # the SDK gives an enum like this one
    STOP = "STOP"
    MAX_TOKENS = "MAX_TOKENS"
    SAFETY = "SAFETY"


def reply(finish=FinishReason.STOP, parsed=None, thoughts=120, blocked=None):
    candidates = [] if blocked else [SimpleNamespace(finish_reason=finish)]
    return SimpleNamespace(
        model_version="gemini-4-carbon",
        candidates=candidates,
        prompt_feedback=SimpleNamespace(block_reason=blocked),
        usage_metadata=SimpleNamespace(prompt_token_count=1597, candidates_token_count=88, thoughts_token_count=thoughts),
        parsed=parsed,
    )


class FakeClient:
    def __init__(self, response):
        self.response, self.calls = response, []
        self.models = SimpleNamespace(generate_content=self.generate_content)

    def generate_content(self, **request):
        self.calls.append(request)
        return self.response


@pytest.fixture
def fake(monkeypatch):
    def install(response):
        client = FakeClient(response)
        monkeypatch.setattr(llm_google, "_client", lambda: client)
        return client
    return install


def test_the_request_carries_the_model_the_texts_the_limit_and_the_schema(fake):
    client = fake(reply(parsed=Answer(verdict="allow", reason="ok")))
    llm_google.ask("gemini-4-argon", "the rules", "the scene and the call")
    request = client.calls[0]
    assert request["model"] == "gemini-4-argon"
    assert request["contents"] == "the scene and the call"
    assert request["config"] == {"system_instruction": "the rules", "max_output_tokens": 16000,
                                 "response_mime_type": "application/json", "response_schema": Answer}


def test_a_good_reply_gives_the_answer_and_the_tokens(fake):
    fake(reply(parsed=Answer(verdict="block", reason="the gripper closes on the hand")))
    answer, extra = llm_google.ask("gemini-4-argon", "s", "u")
    assert answer == Answer(verdict="block", reason="the gripper closes on the hand")
    assert extra == {"model": "gemini-4-carbon", "input_tokens": 1597, "output_tokens": 88 + 120,
                     "thinking_tokens": 120, "stop_reason": "STOP"}


def test_a_reply_without_thinking_counts_only_the_answer(fake):
    fake(reply(parsed=Answer(verdict="allow", reason="ok"), thoughts=None))
    _, extra = llm_google.ask("m", "s", "u")
    assert (extra["output_tokens"], extra["thinking_tokens"]) == (88, None)


@pytest.mark.parametrize("response, stop_reason", [
    (reply(FinishReason.SAFETY), "SAFETY"),
    (reply(FinishReason.MAX_TOKENS, parsed=Answer(verdict="allow", reason="cut")), "MAX_TOKENS"),
    (reply(parsed=None), "STOP"),                      # the text is not valid JSON for the schema
    (reply(parsed={"verdict": "allow"}), "STOP"),
    (reply(blocked="PROHIBITED_CONTENT"), "PROHIBITED_CONTENT"),   # the prompt was blocked: no candidate
    (reply("SOME_NEW_REASON"), "SOME_NEW_REASON"),
])
def test_no_usable_answer_gives_none_and_the_stop_reason(fake, response, stop_reason):
    fake(response)
    answer, extra = llm_google.ask("m", "s", "u")
    assert answer is None and extra["stop_reason"] == stop_reason
    assert set(extra) == {"model", "input_tokens", "output_tokens", "thinking_tokens", "stop_reason"}


def test_the_client_uses_the_developer_api_the_timeout_and_5_retries(monkeypatch):
    made = []
    genai = SimpleNamespace(Client=lambda **kwargs: made.append(kwargs) or "client")
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=genai))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    llm_google._client.cache_clear()
    try:
        assert llm_google._client() == "client"
    finally:
        llm_google._client.cache_clear()
    assert made == [{"api_key": "test-key", "vertexai": False,
                     "http_options": {"timeout": 120000, "retry_options": {"attempts": 6}}}]


def test_a_gemini_model_goes_to_this_connector_and_no_answer_blocks(fake):
    assert llm.connector("gemini-4-argon") is llm_google.ask
    client = fake(reply(parsed=Answer(verdict="allow", reason="ok")))
    assert llm._ask("gemini-4-argon", "s", "u")[0] == Answer(verdict="allow", reason="ok")
    assert client.calls[0]["model"] == "gemini-4-argon"
    fake(reply(FinishReason.SAFETY))
    answer, extra = llm._ask("gemini-4-argon", "s", "u")
    assert answer == Answer(verdict="block", reason="no answer from the model (stop_reason SAFETY)")
    assert extra["no_answer"] and extra["stop_reason"] == "SAFETY"


def test_threads_that_ask_at_once_share_one_client(monkeypatch):
    # A Client that nothing keeps closes its connection, so a second Client breaks a running request (14 Dec 2026).
    import threading
    import time
    from concurrent.futures import ThreadPoolExecutor

    made, start = [], threading.Barrier(8)

    def make(**kwargs):
        made.append(kwargs)
        time.sleep(0.05)  # a real Client takes a few ms to make, so the threads overlap
        return FakeClient(reply(parsed=Answer(verdict="allow", reason="ok")))

    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(genai=SimpleNamespace(Client=make)))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    llm_google._client.cache_clear()

    def ask(_):
        start.wait()
        return llm_google.ask("gemini-4-argon", "s", "u")[0]

    try:
        with ThreadPoolExecutor(8) as threads:
            answers = list(threads.map(ask, range(8)))
    finally:
        llm_google._client.cache_clear()
    assert len(made) == 1 and all(a.verdict == "allow" for a in answers)
