"""Picking the model backend, and the self-hosted client's two fixes.

Why: the agent can now run on a self-hosted llama.cpp server (Bonsai) with
OpenRouter as fallback. These pin which env picks which setup, that the
smaller window shrinks the limits with it, that the model's reasoning is kept
but never sent back, and that system messages are reshaped for Qwen-family
templates, which refuse a system message anywhere but first.
"""
import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

from sudarshana.core import models


@pytest.fixture()
def env(monkeypatch):
    for name in ("USE_OPENROUTER", "USE_SELF_HOSTED", "LLM_CA_CERT", "LLM_CONTEXT_TOKENS",
                 "LLM_REASONING_EFFORT", "LLM_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash")
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-test")
    monkeypatch.setenv("LLM_BASE_URL", "https://127.0.0.1:1/v1")
    monkeypatch.setenv("LLM_API_KEY", "sh-test")
    return monkeypatch


def test_openrouter_alone_is_unchanged(env):
    env.setenv("USE_OPENROUTER", "1")
    m = models.build_models()
    assert type(m.primary).__name__ == "ChatOpenRouter"
    assert m.fallbacks == []
    assert m.primary.profile["max_input_tokens"] == 128_000
    assert (m.summarize_at, m.keep) == (70_000, 8_000)
    assert m.summarizer() is m.primary


def test_self_hosted_first_with_openrouter_fallback(env):
    env.setenv("USE_OPENROUTER", "1")
    env.setenv("USE_SELF_HOSTED", "1")
    m = models.build_models()
    assert isinstance(m.primary, models.self_hosted_class())
    assert [type(f).__name__ for f in m.fallbacks] == ["ChatOpenRouter"]
    # 64K window: limits shrink with it, and the fallback gets the same ones.
    assert m.max_input_tokens == int(65_536 * 0.9)
    assert m.primary.profile["max_input_tokens"] == m.max_input_tokens
    assert m.fallbacks[0].profile["max_input_tokens"] == m.max_input_tokens
    assert m.summarize_at == int(65_536 * 0.6)
    assert m.primary.max_tokens == 65_536 // 4  # capped by the small window
    assert m.primary.max_retries == 0
    assert m.primary.extra_body == {"chat_template_kwargs": {"reasoning_effort": "medium"}}
    assert type(m.summarizer()).__name__ == "RunnableWithFallbacks"


def test_summary_point_follows_a_big_window(env):
    # No 70K ceiling on self-hosted: fewer summaries means fewer full re-reads.
    env.setenv("USE_SELF_HOSTED", "1")
    env.setenv("LLM_CONTEXT_TOKENS", "131072")
    env.setenv("LLM_REASONING_EFFORT", "")
    m = models.build_models()
    assert m.fallbacks == []
    assert m.summarize_at == int(131_072 * 0.6)
    assert m.max_input_tokens == int(131_072 * 0.9)
    assert m.primary.max_tokens == 16_384
    assert m.primary.extra_body is None


def _payload(messages):
    llm = models.self_hosted_class()(model="bonsai", base_url="http://x/v1", api_key="k")
    return llm._get_request_payload(messages)["messages"]


def test_reasoning_is_never_sent_back():
    # Kept on the message for the logs, left out of every request: the prompt
    # stays append-only, so Bonsai never has to re-read past a dropped thought.
    reply = AIMessage("hello", additional_kwargs={"reasoning_content": "they greeted me"})
    out = _payload([HumanMessage("hi"), reply, HumanMessage("again")])
    assert all("reasoning_content" not in d for d in out)
    assert out[1]["content"] == "hello"
    assert reply.additional_kwargs["reasoning_content"] == "they greeted me"


def test_system_messages_only_first():
    out = _payload([
        SystemMessage("prompt"),
        SystemMessage("memory"),
        HumanMessage("old turn"),
        AIMessage("old reply"),
        SystemMessage("Current time: now"),
        HumanMessage("new turn"),
    ])
    assert [d["role"] for d in out] == ["system", "user", "assistant", "user", "user"]
    assert out[0]["content"] == "prompt\n\nmemory"
    assert out[3]["content"] == "[system note]\nCurrent time: now"


def test_reasoning_is_kept_from_the_response():
    llm = models.self_hosted_class()(model="bonsai", base_url="http://x/v1", api_key="k")
    result = llm._create_chat_result({
        "id": "x", "object": "chat.completion", "created": 0, "model": "bonsai",
        "choices": [{"index": 0, "finish_reason": "stop", "message": {
            "role": "assistant", "content": "hi", "reasoning_content": "short thought"}}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })
    msg = result.generations[0].message
    assert msg.content == "hi"
    assert msg.additional_kwargs["reasoning_content"] == "short thought"
