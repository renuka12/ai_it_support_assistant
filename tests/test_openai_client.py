"""Exercise the real OpenAIClient + SDK against a mocked HTTP endpoint (no network, no key needed)."""

import json

import httpx
import openai
import pytest

from it_support.agent.intent import ParsedRequest
from it_support.agent.llm import LLMError, OpenAIClient


def make_client(settings, handler):
    """Build a real OpenAI helper that talks to a fake OpenAI server inside the test."""
    http = httpx.Client(transport=httpx.MockTransport(handler))
    sdk = openai.OpenAI(api_key="test-key", base_url="https://mock.local/v1", http_client=http, max_retries=0)
    return OpenAIClient(settings, client=sdk)


def completion(content, finish_reason="stop", refusal=None):
    """Build a fake OpenAI reply in the same shape the real service sends."""
    return {"id": "c1", "object": "chat.completion", "created": 0, "model": "gpt-4o-mini",
            "choices": [{"index": 0, "finish_reason": finish_reason,
                         "message": {"role": "assistant", "content": content, "refusal": refusal}}]}


def test_structured_parse_sends_schema_and_returns_model(settings):
    """The request includes the form definition, and the reply is read back into the form."""
    seen = {}

    def handler(request):
        """The fake OpenAI server: records the request and returns a filled-in form."""
        seen.update(json.loads(request.content))
        body = {"intent": "ticket_status", "employee_id": None, "ticket_id": None, "category": "laptop",
                "priority": None, "issue_description": None, "search_query": None, "service_name": None}
        return httpx.Response(200, json=completion(json.dumps(body)))

    parsed = make_client(settings, handler).parse(system="sys", prompt="status of my laptop issue?",
                                                  output_model=ParsedRequest)
    assert parsed.intent == "ticket_status" and parsed.category == "laptop"
    assert seen["model"] == settings.openai_model
    assert seen["response_format"]["type"] == "json_schema"
    assert seen["messages"][0] == {"role": "system", "content": "sys"}


def test_complete_returns_text(settings):
    """A normal written answer from OpenAI is returned as text."""
    client = make_client(settings, lambda r: httpx.Response(200, json=completion("Hello!")))
    assert client.complete(system="s", prompt="p") == "Hello!"


@pytest.mark.parametrize("status,message", [(401, "credentials"), (429, "rate limited"), (404, "not found"),
                                            (500, r"error \(500\)")])
def test_api_errors_become_llm_errors(settings, status, message):
    """OpenAI errors (bad key, quota, unknown model, server error) become clear messages."""
    client = make_client(settings, lambda r: httpx.Response(status, json={"error": {"message": "x"}}))
    with pytest.raises(LLMError, match=message):
        client.complete(system="s", prompt="p")


def test_refusal_and_truncation(settings):
    """Refused or cut-off AI answers are reported as errors, not used."""
    refusing = make_client(settings, lambda r: httpx.Response(200, json=completion(None, refusal="no")))
    with pytest.raises(LLMError, match="declined"):
        refusing.parse(system="s", prompt="p", output_model=ParsedRequest)
    cut = make_client(settings, lambda r: httpx.Response(200, json=completion("partial", finish_reason="length")))
    with pytest.raises(LLMError, match="cut off"):
        cut.complete(system="s", prompt="p")
