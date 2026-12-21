"""Minimal OpenAI-compatible chat client (Groq, OpenRouter, Ollama, OpenAI...).

Defaults target Groq's free tier with an open-weight model. Override with
LLM_BASE_URL, LLM_API_KEY, LLM_MODEL and LLM_PROVIDER.

FakeLLM is a scripted stand-in used for offline tests; it is never used for
the numbers in the write-up.
"""

from __future__ import annotations

import json
import os
import time
from datetime import datetime, timezone

import httpx

MAX_RATE_LIMIT_RETRIES = 2
MAX_BAD_OUTPUT_RETRIES = 1  # per error code, per request
MAX_RETRY_WAIT_S = 120  # a longer wait means a daily limit, so fail instead of hanging


def _error_code(r: httpx.Response) -> str:
    try:
        err = r.json()["error"]
        return str(err.get("code") or err.get("type") or "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return ""


class LLM:
    def __init__(self) -> None:
        self.base_url = os.environ.get("LLM_BASE_URL", "https://api.groq.com/openai/v1")
        self.api_key = os.environ.get("LLM_API_KEY", "")
        self.model = os.environ.get("LLM_MODEL", "openai/gpt-oss-20b")
        self.provider = os.environ.get("LLM_PROVIDER", "groq")
        self.error_log = os.environ.get("SCOUT_ERROR_LOG", "llm_errors.jsonl")
        self.request_errors = 0
        self.tool_use_failed = 0
        self.output_parse_failed = 0
        self.rate_limit_wait_s = 0.0

    def _log_error(self, r: httpx.Response, code: str, will_retry: bool) -> None:
        """Save the provider's full, unmodified error body. Request headers are never logged."""
        entry = {
            "at": datetime.now(timezone.utc).isoformat(),
            "status": r.status_code,
            "code": code,
            "retry_after": r.headers.get("retry-after"),
            "will_retry": will_retry,
            "body": r.text,
        }
        with open(self.error_log, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        rate_limit_retries = 0
        bad_output_retries = {"tool_use_failed": 0, "output_parse_failed": 0}
        while True:
            r = httpx.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}"},
                json={"model": self.model, "messages": messages, "tools": tools, "temperature": 0.2},
                timeout=60,
            )
            if r.status_code < 400:
                return r.json()

            code = _error_code(r)
            self.request_errors += 1
            wait = 0.0
            retry = False
            if r.status_code == 429:
                wait = float(r.headers.get("retry-after", "3"))
                retry = rate_limit_retries < MAX_RATE_LIMIT_RETRIES and wait <= MAX_RETRY_WAIT_S
                rate_limit_retries += 1
            elif r.status_code == 400 and code in bad_output_retries:
                # The model wrote a broken tool call or output the provider couldn't parse.
                # Sampling again often fixes it.
                setattr(self, code, getattr(self, code) + 1)
                retry = bad_output_retries[code] < MAX_BAD_OUTPUT_RETRIES
                bad_output_retries[code] += 1
            # Everything else (including 413 Payload Too Large) is a real result: no retry.
            self._log_error(r, code, retry)
            if not retry:
                r.raise_for_status()
            if wait:
                self.rate_limit_wait_s += wait
                time.sleep(wait)


class FakeLLM:
    """Calls each tool once, then answers. Token counts are rough estimates."""

    model = "fake-model"
    provider = "fake"

    def __init__(self, repo: str, number: int) -> None:
        self.plan = [
            ("get_issue", {"repo": repo, "number": number}),
            ("get_issue_comments", {"repo": repo, "number": number}),
            ("find_competing_prs", {"repo": repo, "number": number}),
            ("get_ai_policy", {"repo": repo}),
        ]
        self.step = 0

    def chat(self, messages: list[dict], tools: list[dict]) -> dict:
        prompt_tokens = sum(len(m.get("content") or "") for m in messages) // 4
        if self.step < len(self.plan):
            name, args = self.plan[self.step]
            self.step += 1
            msg = {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {"id": f"call_{self.step}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}
                ],
            }
            finish = "tool_calls"
        else:
            msg = {"role": "assistant", "content": json.dumps({"verdict": "skip", "score": 0, "reasons": ["fake run"]})}
            finish = "stop"
        return {
            "id": f"fake-{self.step}",
            "model": self.model,
            "choices": [{"message": msg, "finish_reason": finish}],
            "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 20},
        }
