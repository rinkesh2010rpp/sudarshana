"""The chat models the agent runs on.

Two backends, picked by env:

- OpenRouter (USE_OPENROUTER=1, OPENROUTER_MODEL / OPENROUTER_API_KEY).
- A self-hosted OpenAI-compatible server (LLM_BASE_URL, LLM_API_KEY,
  LLM_MODEL, LLM_CA_CERT, LLM_CONTEXT_TOKENS). Today that is Bonsai 2.5 on a
  rented GPU (see bonsai-server/ next to this repo).

USE_SELF_HOSTED=1 makes the self-hosted server the main model; with
USE_OPENROUTER=1 as well, OpenRouter takes any call it fails. With only
USE_OPENROUTER, OpenRouter alone, as before. With neither, the self-hosted
server alone (the old fallback branch).
"""
import functools
import os
import ssl
from dataclasses import dataclass, field
from typing import Any

from sudarshana.core.config import PROJECT_URL

# Reasoning models spend max_tokens on thinking; 4096 ended runs empty.
OPENROUTER_MAX_TOKENS = 32_768
# Summarization compacts the thread here (keeping the last KEEP_TOKENS) on
# OpenRouter alone. The self-hosted server uses 60% of its window instead.
SUMMARIZE_AT_TOKENS = 70_000
KEEP_TOKENS = 8_000

# The self-hosted server's context holds the prompt and the answer together, so
# a smaller window takes a smaller answer cap. The cap counts thinking too:
# Bonsai at medium effort has thought past 8K on hard steps and returned no
# answer at all, so 16K.
SELF_HOSTED_MAX_TOKENS = 16_384
SELF_HOSTED_CONTEXT_TOKENS = 65_536


def _on(name: str) -> bool:
    return bool(os.environ.get(name))


@dataclass
class Models:
    """What build_agent needs: the main model, the ones to try when it fails,
    and the size limits the conversation is kept to."""

    primary: Any
    fallbacks: list = field(default_factory=list)
    # deepagents refuses any call above 95% of this minus the answer cap.
    max_input_tokens: int = 128_000
    summarize_at: int = SUMMARIZE_AT_TOKENS
    keep: int = KEEP_TOKENS

    def summarizer(self):
        """The model summarization calls: the main one, falling back like a
        turn does, so a down server can't fail the compaction mid-turn."""
        if not self.fallbacks:
            return self.primary
        return self.primary.with_fallbacks(self.fallbacks)


def build_models() -> Models:
    openrouter = _openrouter() if _on("USE_OPENROUTER") else None
    if openrouter is not None and not _on("USE_SELF_HOSTED"):
        openrouter.profile = {**(openrouter.profile or {}), "max_input_tokens": 128_000}
        return Models(primary=openrouter)

    context = int(os.environ.get("LLM_CONTEXT_TOKENS", SELF_HOSTED_CONTEXT_TOKENS))
    self_hosted = _self_hosted(max_tokens=min(SELF_HOSTED_MAX_TOKENS, context // 4))
    # Leave headroom under the server's window: our token count is an estimate.
    max_input = int(context * 0.9)
    self_hosted.profile = {**(self_hosted.profile or {}), "max_input_tokens": max_input}
    fallbacks = []
    if openrouter is not None:
        # Same limits as the main model: a fallback mid-thread sees the same
        # conversation, already sized for the smaller window.
        openrouter.profile = {**(openrouter.profile or {}), "max_input_tokens": max_input}
        fallbacks.append(openrouter)
    return Models(
        primary=self_hosted,
        fallbacks=fallbacks,
        max_input_tokens=max_input,
        # 60% of the window leaves room for the next few tool results before
        # deepagents' hard cap. No fixed ceiling: on Bonsai each summary forces
        # a full re-read, so a bigger window means fewer of them. Keep the
        # window within the OpenRouter fallback's (~163K for DeepSeek).
        summarize_at=int(context * 0.6),
    )


def _openrouter():
    # ChatOpenRouter, not ChatOpenAI: it keeps the model's reasoning fields
    # (ChatOpenAI drops them) and sends them back on later calls, which
    # DeepSeek requires whenever tools are present.
    return openrouter_class()(
        model=os.environ["OPENROUTER_MODEL"],
        api_key=os.environ["OPENROUTER_API_KEY"],
        max_tokens=OPENROUTER_MAX_TOKENS,
        # Milliseconds here, unlike ChatOpenAI's seconds (10 minutes).
        timeout=600_000,
        # OpenRouter attribution (HTTP-Referer / X-Title). The defaults are
        # LangChain's, so usage showed as "langchain". Same referer as the
        # Jev calls.
        app_url=PROJECT_URL,
        app_title="sudarshana",
        # No provider pinning: pinning Fireworks cost ~$30/mo. If a cheap host
        # mangles tool calls, add a provider "ignore" / "quantizations" filter
        # rather than an order.
    )


@functools.cache
def openrouter_class():
    # Built on first use so importing this module doesn't import langchain.
    from langchain_openrouter import ChatOpenRouter
    from langchain_openrouter.chat_models import _format_message_content

    class ChatOpenRouterToolImages(ChatOpenRouter):
        """ChatOpenRouter that also converts images in tool results.

        The base class converts image blocks in user messages only. An image
        read_file returned went out unconverted: older openrouter clients let
        it through and the model never got the image (it guessed instead, as
        on 2026-11-08); newer ones reject it, so one screenshot in the thread
        crashed every turn (2026-12-19). Delete this class once
        https://github.com/langchain-ai/langchain/issues/40435 is fixed.
        """

        def _create_message_dicts(self, messages, stop):
            message_dicts, params = super()._create_message_dicts(messages, stop)
            for d in message_dicts:
                if d["role"] == "tool":
                    d["content"] = _format_message_content(d["content"])
            return message_dicts, params

    return ChatOpenRouterToolImages


def _self_hosted(max_tokens: int):
    import httpx

    # LLM_CA_CERT is the server's own (self-signed) certificate, PEM text. When
    # set, it is the only one trusted for this client: not added to the system
    # list, and not used by any other client in the process.
    # Multi-line in .env, or one line with literal \n: both work.
    pem = os.environ.get("LLM_CA_CERT", "").strip().replace("\\n", "\n")
    verify = ssl.create_default_context(cadata=pem) if pem else True
    # Fail fast when the box is down (connect), wait for long answers (read).
    # Every call pays the connect wait while the box is down, so keep it short.
    timeout = httpx.Timeout(600, connect=5)
    extra_body = {}
    # Bonsai's template takes a thinking level; its default (xhigh) writes
    # ~10x DeepSeek's tokens. medium matched DeepSeek's quality in the 11-30
    # eval. Servers whose template has no such setting ignore it.
    if effort := os.environ.get("LLM_REASONING_EFFORT", "medium").strip():
        extra_body["chat_template_kwargs"] = {"reasoning_effort": effort}
    return self_hosted_class()(
        model=os.environ.get("LLM_MODEL", "bonsai"),
        base_url=os.environ["LLM_BASE_URL"],
        api_key=os.environ.get("LLM_API_KEY", "dummy"),
        max_tokens=max_tokens,
        timeout=timeout,
        # No retry: a failed call goes straight to the fallback model, which
        # covers a blip too; a retry would double the wait on every call
        # while the box is down.
        max_retries=0,
        http_client=httpx.Client(verify=verify, timeout=timeout),
        http_async_client=httpx.AsyncClient(verify=verify, timeout=timeout),
        extra_body=extra_body or None,
    )


@functools.cache
def self_hosted_class():
    # Built on first use so importing this module doesn't import langchain.
    from langchain_core.messages import SystemMessage
    from langchain_openai import ChatOpenAI

    class ChatSelfHosted(ChatOpenAI):
        """ChatOpenAI for a llama.cpp server, with two fixes it needs.

        Reasoning: the server returns the model's thinking as
        `reasoning_content`, which ChatOpenAI drops. Keep it on the message
        (same key ChatOpenRouter uses, so a thread can switch between the two)
        for the logs, but never send it back. Bonsai can only resume a prompt
        from saved checkpoints, so thinking that is dropped later (as standard
        practice does at each new user message) changes the middle of the
        prompt and forces a re-read. Never sending it keeps every prompt
        append-only. In a 12-06 replay of 30 real calls, sending none read
        ~1/3 fewer tokens, wrote ~1/3 fewer, and chose as well as sending all.

        System messages: Qwen-family templates (Bonsai's included) refuse a
        system message anywhere but first. Each turn adds a few (time, roadmap,
        asks) after the thread's history, so the leading ones are merged into
        one and the later ones go as user messages, marked as system notes.
        """

        def _get_request_payload(self, input_, *, stop=None, **kwargs) -> dict:
            payload = super()._get_request_payload(input_, stop=stop, **kwargs)
            messages = self._convert_input(input_).to_messages()
            out = payload.get("messages")
            if out is None or len(out) != len(messages):
                return payload  # not the chat-completions shape we know
            payload["messages"] = _fix_system_messages(out, messages, SystemMessage)
            return payload

        def _create_chat_result(self, response, generation_info=None):
            result = super()._create_chat_result(response, generation_info)
            raw = response if isinstance(response, dict) else response.model_dump()
            for gen, choice in zip(result.generations, raw.get("choices") or []):
                r = (choice.get("message") or {}).get("reasoning_content")
                if r:
                    gen.message.additional_kwargs["reasoning_content"] = r
            return result

    return ChatSelfHosted


def _fix_system_messages(out: list[dict], messages: list, system_cls) -> list[dict]:
    """Merge the leading system messages into one; send later ones as user
    messages marked as system notes."""
    fixed: list[dict] = []
    leading = True
    for msg, d in zip(messages, out):
        if isinstance(msg, system_cls):
            if leading and fixed:
                fixed[0]["content"] = _text(fixed[0]["content"]) + "\n\n" + _text(d["content"])
                continue
            if not leading:
                d = {"role": "user", "content": "[system note]\n" + _text(d["content"])}
        else:
            leading = False
        fixed.append(d)
    return fixed


def _text(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(
        part.get("text", "") if isinstance(part, dict) else str(part) for part in content or []
    )
