"""Sentry setup and helpers for gen_ai (Agent Tracing) spans.

Span ops and attributes follow Sentry's manual agent instrumentation guide:
https://docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/

If SENTRY_DSN is not set, spans are written to a local JSONL file instead so the
agent can be tested offline (see scout/report.py).
"""

from __future__ import annotations

import json
import os
from contextlib import contextmanager
from typing import Any, Iterator

import sentry_sdk
from sentry_sdk.integrations.httpx import HttpxIntegration
from sentry_sdk.transport import Transport

LOCAL_TRACE_FILE = os.environ.get("SCOUT_TRACE_FILE", "traces.jsonl")


class LocalFileTransport(Transport):
    """Writes every span the SDK would send to Sentry into a JSONL file."""

    def capture_envelope(self, envelope: Any) -> None:
        with open(LOCAL_TRACE_FILE, "a", encoding="utf-8") as fh:
            for item in envelope.items:
                payload = item.payload.json
                if item.headers.get("type") == "span" and payload:
                    for span in payload.get("items", []):
                        fh.write(json.dumps(span, default=str) + "\n")


def init_tracing(release: str = "bounty-scout@0.1.0") -> str:
    """Initialise the Sentry SDK. Returns "sentry" or "local"."""
    dsn = os.environ.get("SENTRY_DSN")
    common = dict(
        traces_sample_rate=1.0,
        release=release,
        environment=os.environ.get("SCOUT_ENV", "dev"),
        # We instrument model and tool calls by hand, so the httpx integration
        # would only add noise (every GitHub/LLM request as its own span).
        disabled_integrations=[HttpxIntegration()],
    )
    if dsn:
        sentry_sdk.init(dsn=dsn, **common)
        return "sentry"
    sentry_sdk.init(
        dsn="https://local@o0.ingest.example.invalid/0",
        transport=LocalFileTransport,
        **common,
    )
    return "local"


def to_otel_messages(messages: list[dict]) -> str:
    """Convert OpenAI-style chat messages to Sentry's {role, parts} JSON form.

    System prompts are excluded here (they go in gen_ai.system_instructions).
    """
    out = []
    for m in messages:
        if m["role"] == "system":
            continue
        parts: list[dict] = []
        if m.get("content"):
            parts.append({"type": "text", "content": m["content"]})
        for tc in m.get("tool_calls") or []:
            parts.append(
                {
                    "type": "tool_call",
                    "id": tc["id"],
                    "name": tc["function"]["name"],
                    "arguments": tc["function"]["arguments"],
                }
            )
        if m["role"] == "tool":
            parts = [{"type": "tool_call_response", "id": m.get("tool_call_id"), "result": m.get("content")}]
        out.append({"role": m["role"], "parts": parts})
    return json.dumps(out)


@contextmanager
def agent_span(agent_name: str, model: str, provider: str, tools: list[dict]) -> Iterator[Any]:
    with sentry_sdk.start_span(
        name=f"invoke_agent {agent_name}",
        attributes={
            "sentry.op": "gen_ai.invoke_agent",
            "gen_ai.operation.name": "invoke_agent",
            "gen_ai.agent.name": agent_name,
            "gen_ai.request.model": model,
            "gen_ai.provider.name": provider,
            "gen_ai.tool.definitions": json.dumps(tools),
        },
    ) as span:
        yield span


@contextmanager
def chat_span(model: str, provider: str, system_prompt: str, messages: list[dict], tools: list[dict]) -> Iterator[Any]:
    with sentry_sdk.start_span(
        name=f"chat {model}",
        attributes={
            "sentry.op": "gen_ai.chat",
            "gen_ai.operation.name": "chat",
            "gen_ai.request.model": model,
            "gen_ai.provider.name": provider,
            "gen_ai.system_instructions": system_prompt,
            "gen_ai.input.messages": to_otel_messages(messages),
            "gen_ai.tool.definitions": json.dumps(tools),
        },
    ) as span:
        yield span


def record_chat_result(span: Any, result: dict) -> None:
    """Attach response model, token usage and output messages to a chat span."""
    usage = result.get("usage") or {}
    inp = int(usage.get("prompt_tokens") or 0)
    out = int(usage.get("completion_tokens") or 0)
    span.set_attribute("gen_ai.response.model", result.get("model", ""))
    if result.get("id"):
        span.set_attribute("gen_ai.response.id", result["id"])
    span.set_attribute("gen_ai.usage.input_tokens", inp)
    span.set_attribute("gen_ai.usage.output_tokens", out)
    span.set_attribute("gen_ai.usage.total_tokens", inp + out)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached:  # subset of input tokens, never added to the totals
        span.set_attribute("gen_ai.usage.cache_read.input_tokens", int(cached))
    choice = result["choices"][0]
    span.set_attribute("gen_ai.response.finish_reasons", json.dumps([choice.get("finish_reason")]))
    span.set_attribute("gen_ai.output.messages", to_otel_messages([choice["message"]]))


@contextmanager
def tool_span(tool_name: str, description: str, arguments: dict) -> Iterator[Any]:
    with sentry_sdk.start_span(
        name=f"execute_tool {tool_name}",
        attributes={
            "sentry.op": "gen_ai.execute_tool",
            "gen_ai.operation.name": "execute_tool",
            "gen_ai.tool.name": tool_name,
            "gen_ai.tool.description": description,
            "gen_ai.tool.call.arguments": json.dumps(arguments),
        },
    ) as span:
        yield span


def mark_error(span: Any, error_type: str) -> None:
    span.status = "error"
    span.set_attribute("error.type", error_type)
