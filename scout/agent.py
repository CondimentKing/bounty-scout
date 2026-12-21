"""Bounty Scout: decides whether a GitHub bounty issue is worth attempting.

Two modes, so the traces can be compared:

- naive (v1): raw tool output, no caching, tool exceptions passed back as
  tracebacks, generous step limit.
- lean (v2): trimmed tool output, per-run cache for repeated tool calls,
  structured tool errors, tighter step limit.
"""

from __future__ import annotations

import json
import time
import traceback
import uuid
from typing import Callable

import sentry_sdk

from . import tracing
from .tools import TOOL_SCHEMAS, TOOLS, ToolError, run_tool

SYSTEM_PROMPT = """You are Bounty Scout. Decide if a GitHub bounty issue is worth attempting
for a solo contributor who uses an AI coding assistant.

Use the tools to check: is the issue open and unassigned, how many competing PRs or
claims exist, whether maintainers have told someone to go ahead, and whether the repo's
policy allows AI-assisted contributions.

Then reply with ONLY a JSON object:
{"verdict": "attempt" | "skip", "score": 0-10, "competing_attempts": int,
 "ai_policy": "allowed" | "disclosure required" | "banned" | "unknown", "reasons": [..]}"""

LEAN_RULES = "\nCall each tool at most once with the same arguments. Do not re-fetch data you already have."


def _quiet(line: str) -> None:
    pass


def scout(repo: str, number: int, llm, lean: bool = True, log: Callable[[str], None] = _quiet) -> dict:
    """Run the agent. `log` receives one line per event as it happens (see --verbose)."""
    max_steps = 8 if lean else 15
    system = SYSTEM_PROMPT + (LEAN_RULES if lean else "")
    messages: list[dict] = [
        {"role": "system", "content": system},
        {"role": "user", "content": f"Should I attempt the bounty on {repo}#{number}?"},
    ]
    cache: dict[str, str] = {}
    started = time.monotonic()
    stats = {"steps": 0, "tool_calls": 0, "cache_hits": 0, "tool_errors": 0, "input_tokens": 0, "output_tokens": 0, "tool_output_chars": 0,
             "empty_answers": 0, "llm_request_errors": 0, "tool_use_failed": 0, "output_parse_failed": 0,
             "rate_limit_wait_s": 0.0}

    # No "/" in the id: Sentry's Conversations view failed to load ids containing one.
    conversation_id = f"scout-{repo}-{number}-{uuid.uuid4().hex[:8]}".replace("/", "-")
    sentry_sdk.get_current_scope().set_conversation_id(conversation_id)
    agent_name = "bounty-scout-v2" if lean else "bounty-scout-v1"
    with tracing.agent_span(agent_name, llm.model, llm.provider, TOOL_SCHEMAS) as agent:
        agent.set_attribute("scout.mode", "lean" if lean else "naive")
        agent.set_attribute("scout.target", f"{repo}#{number}")
        answer = None
        for _ in range(max_steps):
            stats["steps"] += 1
            log(f"[step {stats['steps']}] model call: {llm.model}")
            waited = stats["rate_limit_wait_s"]
            t0 = time.monotonic()
            with tracing.chat_span(llm.model, llm.provider, system, messages, TOOL_SCHEMAS) as span:
                try:
                    result = llm.chat(messages, TOOL_SCHEMAS)
                finally:
                    stats["llm_request_errors"] = getattr(llm, "request_errors", 0)
                    stats["tool_use_failed"] = getattr(llm, "tool_use_failed", 0)
                    stats["output_parse_failed"] = getattr(llm, "output_parse_failed", 0)
                    stats["rate_limit_wait_s"] = round(getattr(llm, "rate_limit_wait_s", 0.0), 2)
                    span.set_attribute("scout.llm_request_errors_so_far", stats["llm_request_errors"])
                    span.set_attribute("scout.tool_use_failed_so_far", stats["tool_use_failed"])
                    span.set_attribute("scout.output_parse_failed_so_far", stats["output_parse_failed"])
                tracing.record_chat_result(span, result)
            usage = result.get("usage") or {}
            stats["input_tokens"] += int(usage.get("prompt_tokens") or 0)
            stats["output_tokens"] += int(usage.get("completion_tokens") or 0)
            waited = stats["rate_limit_wait_s"] - waited
            log(
                f"  <- {int(usage.get('prompt_tokens') or 0):,} tokens in, "
                f"{int(usage.get('completion_tokens') or 0):,} out, {time.monotonic() - t0:.2f}s"
                + (f" (including {waited:.0f}s rate-limit wait)" if waited else "")
            )

            msg = result["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            if not calls and not (msg.get("content") or "").strip():
                # Empty final message: ask again once with the same conversation.
                stats["empty_answers"] += 1
                log("  empty answer from the model")
                if stats["empty_answers"] > 1:
                    break
                continue
            messages.append({k: v for k, v in msg.items() if k in ("role", "content", "tool_calls")})
            if not calls:
                answer = msg.get("content")
                break

            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                stats["tool_calls"] += 1
                log(f"  tool call: {name} {json.dumps(args)}")
                hits, errors, t0 = stats["cache_hits"], stats["tool_errors"], time.monotonic()
                key = f"{name}:{json.dumps(args, sort_keys=True)}"
                with tracing.tool_span(name, TOOLS.get(name, (None, "unknown tool"))[1], args) as tspan:
                    if lean and key in cache:
                        stats["cache_hits"] += 1
                        tspan.set_attribute("scout.cache_hit", True)
                        output = cache[key]
                    else:
                        output = _execute(name, args, lean, tspan, stats)
                        if lean:
                            cache[key] = output
                    tspan.set_attribute("gen_ai.tool.call.result", output)
                stats["tool_output_chars"] += len(output)
                note = " (cached)" if stats["cache_hits"] > hits else " (error)" if stats["tool_errors"] > errors else ""
                log(f"  <- {len(output):,} chars, {time.monotonic() - t0:.2f}s{note}")
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": output})

        stats["duration_s"] = round(time.monotonic() - started, 2)
        if answer is None:
            tracing.mark_error(agent, "EmptyAnswer" if stats["empty_answers"] > 1 else "MaxStepsReached")
        for k, v in stats.items():
            agent.set_attribute(f"scout.{k}", v)
        agent.set_attribute("gen_ai.usage.input_tokens", stats["input_tokens"])
        agent.set_attribute("gen_ai.usage.output_tokens", stats["output_tokens"])
        agent.set_attribute("gen_ai.usage.total_tokens", stats["input_tokens"] + stats["output_tokens"])

    return {"answer": _parse(answer), "stats": stats}


def _execute(name: str, args: dict, lean: bool, span, stats: dict) -> str:
    if name not in TOOLS:
        stats["tool_errors"] += 1
        tracing.mark_error(span, "UnknownTool")
        return json.dumps({"error": f"unknown tool {name}"})
    try:
        return run_tool(name, args, lean)
    except ToolError as e:
        stats["tool_errors"] += 1
        tracing.mark_error(span, e.error_type)
        if lean:
            return json.dumps({"error": str(e), "error_type": e.error_type, "retryable": e.retryable})
        return traceback.format_exc()
    except Exception as e:  # bad arguments from the model, network errors, etc.
        stats["tool_errors"] += 1
        tracing.mark_error(span, type(e).__name__)
        if lean:
            return json.dumps({"error": f"{type(e).__name__}: {e}", "retryable": False})
        return traceback.format_exc()


def _parse(answer: str | None):
    if not answer:
        return None
    text = answer.strip()
    if text.startswith("```"):
        text = text.strip("`").split("\n", 1)[-1]
    try:
        return json.loads(text[text.find("{") : text.rfind("}") + 1])
    except (ValueError, json.JSONDecodeError):
        return {"raw": answer}
