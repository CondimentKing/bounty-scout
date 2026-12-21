"""GitHub tools the agent can call.

Each tool has two output styles:
- naive: returns the raw GitHub API payload (what a first-draft agent usually does)
- lean:  returns only the fields the agent needs, with long text truncated

GitHub's REST API works without a token (60 requests/hour per IP). Set GITHUB_TOKEN
for 5,000/hour.
"""

from __future__ import annotations

import base64
import json
import os
import re
from typing import Any, Callable

import httpx

API = "https://api.github.com"
BODY_LIMIT = 1500
COMMENT_LIMIT = 200
MAX_COMMENTS = 15

AI_POLICY_FILES = ["AI_POLICY.md", "CONTRIBUTING.md", ".github/CONTRIBUTING.md", "docs/CONTRIBUTING.md"]
AI_WORDS = re.compile(r"\b(AI|LLM|ChatGPT|Copilot|Claude|generative|machine[- ]generated|bot)\b", re.I)


class ToolError(Exception):
    def __init__(self, error_type: str, message: str, retryable: bool = False):
        super().__init__(message)
        self.error_type = error_type
        self.retryable = retryable


def _client() -> httpx.Client:
    headers = {"Accept": "application/vnd.github+json", "User-Agent": "bounty-scout"}
    token = os.environ.get("GITHUB_TOKEN")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return httpx.Client(base_url=API, headers=headers, timeout=20)


def _get(path: str, params: dict | None = None) -> Any:
    with _client() as c:
        r = c.get(path, params=params)
    if r.status_code == 403 and r.headers.get("x-ratelimit-remaining") == "0":
        raise ToolError("GitHubRateLimited", "GitHub API rate limit reached; set GITHUB_TOKEN", retryable=False)
    if r.status_code == 404:
        raise ToolError("GitHubNotFound", f"Not found: {path}")
    if r.status_code >= 400:
        raise ToolError(f"GitHubHTTP{r.status_code}", f"GitHub returned {r.status_code} for {path}")
    return r.json()


def _trim(text: str | None, limit: int) -> str:
    text = (text or "").strip()
    return text if len(text) <= limit else text[:limit] + f"... [truncated {len(text) - limit} chars]"


def get_issue(repo: str, number: int, lean: bool = True) -> Any:
    data = _get(f"/repos/{repo}/issues/{number}")
    if not lean:
        return data
    return {
        "title": data.get("title"),
        "state": data.get("state"),
        "labels": [l["name"] for l in data.get("labels", [])],
        "assignees": [a["login"] for a in data.get("assignees", [])],
        "comments": data.get("comments"),
        "created_at": data.get("created_at"),
        "updated_at": data.get("updated_at"),
        "body": _trim(data.get("body"), BODY_LIMIT),
    }


def get_issue_comments(repo: str, number: int, lean: bool = True) -> Any:
    data = _get(f"/repos/{repo}/issues/{number}/comments", {"per_page": 100})
    if not lean:
        return data
    recent = data[-MAX_COMMENTS:]
    return {
        "total": len(data),
        "shown": len(recent),
        "comments": [
            {"author": c["user"]["login"], "at": c["created_at"][:10], "text": _trim(c.get("body"), COMMENT_LIMIT)}
            for c in recent
        ],
    }


def find_competing_prs(repo: str, number: int, lean: bool = True) -> Any:
    data = _get("/search/issues", {"q": f"repo:{repo} is:pr {number}", "per_page": 30})
    if not lean:
        return data
    prs = [
        {"number": p["number"], "state": p["state"], "author": p["user"]["login"], "title": _trim(p["title"], 80)}
        for p in data.get("items", [])
        if f"#{number}" in (p.get("body") or "") or str(number) in p.get("title", "")
    ]
    return {"open": sum(p["state"] == "open" for p in prs), "prs": prs[:10]}


def get_ai_policy(repo: str, lean: bool = True) -> Any:
    found = {}
    for path in AI_POLICY_FILES:
        try:
            data = _get(f"/repos/{repo}/contents/{path}")
        except ToolError as e:
            if e.error_type == "GitHubNotFound":
                continue
            raise
        text = base64.b64decode(data.get("content", "")).decode("utf-8", "replace")
        found[path] = text
    if not lean:
        return found or {"note": "no contributing or AI policy files found"}
    lines = []
    for path, text in found.items():
        for line in text.splitlines():
            if AI_WORDS.search(line):
                lines.append(f"{path}: {_trim(line, 200)}")
    return {"files_checked": list(found), "ai_related_lines": lines[:20] or ["(no AI-related lines found)"]}


TOOLS: dict[str, tuple[Callable[..., Any], str]] = {
    "get_issue": (get_issue, "Get a GitHub issue's title, state, labels, assignees and body."),
    "get_issue_comments": (get_issue_comments, "Get comments on a GitHub issue (who claimed it, maintainer replies)."),
    "find_competing_prs": (find_competing_prs, "Find pull requests that reference the issue (competing attempts)."),
    "get_ai_policy": (get_ai_policy, "Read the repo's contributing/AI policy and return AI-related rules."),
}

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": name,
            "description": desc,
            "parameters": {
                "type": "object",
                "properties": {
                    "repo": {"type": "string", "description": "owner/name"},
                    **({} if name == "get_ai_policy" else {"number": {"type": "integer"}}),
                },
                "required": ["repo"] if name == "get_ai_policy" else ["repo", "number"],
            },
        },
    }
    for name, (_, desc) in TOOLS.items()
]


def run_tool(name: str, args: dict, lean: bool) -> str:
    fn, _ = TOOLS[name]
    return json.dumps(fn(**args, lean=lean), default=str)
