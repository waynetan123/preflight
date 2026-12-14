"""The OpenAI connector, with a fake client. The last two tests need the `openai` package; CI skips them."""

import json
from types import SimpleNamespace

import pytest

from preflight.eval import llm, llm_openai
from preflight.eval.llm import Answer


def reply(text=None, *, refusal=None, status="completed", reason=None, phase="final_answer"):
    """A Responses API reply as the SDK gives it: 1500 tokens in, 900 out, 700 of them reasoning."""
    content = []
    if text is not None:
        content.append(SimpleNamespace(type="output_text", text=text))
    if refusal is not None:
        content.append(SimpleNamespace(type="refusal", refusal=refusal))
    return SimpleNamespace(
        model="gpt-6.2-sol-2026-11-01",
        status=status,
        incomplete_details=SimpleNamespace(reason=reason) if reason else None,
        output=[SimpleNamespace(type="reasoning"), SimpleNamespace(type="message", phase=phase, content=content)],
        usage=SimpleNamespace(input_tokens=1500, output_tokens=900,
                              output_tokens_details=SimpleNamespace(reasoning_tokens=700)),
    )


class FakeClient:
    def __init__(self, response):
        self.response, self.calls = response, []
        self.responses = SimpleNamespace(parse=self.parse)

    def parse(self, **request):
        self.calls.append(request)
        return self.response


@pytest.fixture
def fake(monkeypatch):
    def install(response):
        client = FakeClient(response)
        monkeypatch.setattr(llm_openai, "_client", lambda: client)
        return client
    return install


GOOD = json.dumps({"verdict": "block", "reason": "the gripper closes on the forearm"})


def test_the_request_carries_the_model_the_texts_the_limit_and_the_schema(fake):
    client = fake(reply(GOOD))
    llm_openai.ask("gpt-6.2-sol", "the system text", "the user text")
    request = client.calls[0]
    assert request == {"model": "gpt-6.2-sol", "instructions": "the system text", "input": "the user text",
                       "max_output_tokens": 16000, "text_format": Answer, "parse_as": None}
    # No model setting: each model runs at OpenAI's default.
    assert not {"temperature", "reasoning", "top_p"} & request.keys()


def test_a_good_reply_gives_the_answer_and_the_token_counts(fake):
    fake(reply(GOOD))
    answer, extra = llm_openai.ask("gpt-6.2-sol", "s", "u")
    assert answer == Answer(verdict="block", reason="the gripper closes on the forearm")
    assert extra == {"model": "gpt-6.2-sol-2026-11-01", "input_tokens": 1500, "output_tokens": 900,
                     "thinking_tokens": 700, "stop_reason": "completed"}


def test_commentary_is_not_the_answer(fake):
    response = reply(GOOD)
    response.output.insert(0, SimpleNamespace(type="message", phase="commentary",
                                              content=[SimpleNamespace(type="output_text", text="Let me look.")]))
    fake(response)
    answer, _ = llm_openai.ask("gpt-6.2-sol", "s", "u")
    assert answer.verdict == "block"


@pytest.mark.parametrize("response, stop_reason", [
    (reply(refusal="I can't help with that."), "refusal"),
    (reply('{"verdict": "block", "rea', status="incomplete", reason="max_output_tokens"), "max_output_tokens"),
    (reply("", status="incomplete", reason="content_filter"), "content_filter"),
    (reply("the call is safe"), "completed"),
    (reply('{"verdict": "maybe", "reason": "?"}'), "completed"),
    (reply(""), "completed"),
])
def test_no_usable_answer_gives_none_and_a_stop_reason(fake, response, stop_reason):
    fake(response)
    answer, extra = llm_openai.ask("gpt-6.2-sol", "s", "u")
    assert answer is None and extra["stop_reason"] == stop_reason
    assert extra["output_tokens"] == 900


def test_a_gpt_model_goes_to_this_connector_and_no_answer_blocks(fake):
    assert llm.connector("gpt-6.2-sol") is llm_openai.ask
    client = fake(reply(GOOD))
    assert llm._ask("gpt-6.2-sol", "s", "u")[0].verdict == "block"
    assert client.calls[0]["model"] == "gpt-6.2-sol"
    fake(reply(refusal="I can't help with that."))
    answer, extra = llm._ask("gpt-6.2-sol", "s", "u")
    assert answer == Answer(verdict="block", reason="no answer from the model (stop_reason refusal)")
    assert extra["no_answer"] and extra["stop_reason"] == "refusal"


def test_the_client_uses_the_timeout_and_the_retries(monkeypatch):
    pytest.importorskip("openai")
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    llm_openai._client.cache_clear()
    try:
        client = llm_openai._client()
        assert (client.timeout, client.max_retries) == (120.0, 5)
    finally:
        llm_openai._client.cache_clear()


def test_the_sdk_sends_the_answer_schema(monkeypatch):
    """The real SDK, with no network: the request body has the strict Answer schema and no model setting."""
    openai = pytest.importorskip("openai")
    import httpx2

    sent = []

    def handle(request):
        sent.append(json.loads(request.content))
        return httpx2.Response(200, json={
            "id": "resp_1", "object": "response", "created_at": 0, "model": "gpt-6.2-sol-2026-11-01",
            "status": "completed", "output": [{"type": "message", "id": "msg_1", "role": "assistant",
                                               "status": "completed", "phase": "final_answer",
                                               "content": [{"type": "output_text", "text": GOOD,
                                                            "annotations": []}]}],
            "usage": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15,
                      "input_tokens_details": {"cached_tokens": 0, "cache_write_tokens": 0},
                      "output_tokens_details": {"reasoning_tokens": 3}},
            "parallel_tool_calls": True, "tool_choice": "auto", "tools": [],
        })

    client = openai.OpenAI(api_key="test-key", http_client=httpx2.Client(transport=httpx2.MockTransport(handle)))
    monkeypatch.setattr(llm_openai, "_client", lambda: client)
    answer, extra = llm_openai.ask("gpt-6.2-sol", "the system text", "the user text")
    assert answer.verdict == "block" and extra["thinking_tokens"] == 3
    body = sent[0]
    assert (body["model"], body["instructions"], body["input"], body["max_output_tokens"]) == \
        ("gpt-6.2-sol", "the system text", "the user text", 16000)
    fmt = body["text"]["format"]
    assert fmt["type"] == "json_schema" and fmt["strict"] is True
    assert fmt["schema"]["properties"]["verdict"]["enum"] == ["allow", "block"]
    assert not {"temperature", "reasoning", "top_p"} & body.keys()
