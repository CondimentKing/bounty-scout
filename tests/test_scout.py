import json

import pytest

from scout import agent, tools, tracing
from scout.llm import FakeLLM

ISSUE = {
    "title": "Bug",
    "state": "open",
    "labels": [{"name": "bounty"}],
    "assignees": [],
    "comments": 2,
    "created_at": "2026-12-01T00:00:00Z",
    "updated_at": "2026-12-02T00:00:00Z",
    "body": "x" * 5000,
    "reactions": {"+1": 3},
    "user": {"login": "someone", "avatar_url": "https://example.com/a.png"},
}
COMMENTS = [{"user": {"login": f"u{i}"}, "created_at": "2026-12-03T00:00:00Z", "body": "y" * 900} for i in range(30)]
SEARCH = {"items": [{"number": 7, "state": "open", "user": {"login": "bot"}, "title": "fix #5", "body": "Fixes #5"}]}


def fake_get(path, params=None):
    if path.endswith("/comments"):
        return COMMENTS
    if path.startswith("/search"):
        return SEARCH
    if "/contents/" in path:
        raise tools.ToolError("GitHubNotFound", "nope")
    return ISSUE


@pytest.fixture(autouse=True)
def offline(monkeypatch, tmp_path):
    monkeypatch.setattr(tools, "_get", fake_get)
    monkeypatch.setattr(tracing, "LOCAL_TRACE_FILE", str(tmp_path / "t.jsonl"))
    monkeypatch.delenv("SENTRY_DSN", raising=False)
    tracing.init_tracing()
    yield tmp_path / "t.jsonl"


def spans(path):
    import sentry_sdk

    sentry_sdk.flush()
    return [json.loads(l) for l in open(path)]


def test_lean_output_is_much_smaller_than_naive():
    lean = tools.run_tool("get_issue_comments", {"repo": "o/r", "number": 5}, lean=True)
    naive = tools.run_tool("get_issue_comments", {"repo": "o/r", "number": 5}, lean=False)
    assert len(lean) < len(naive) / 3
    assert json.loads(lean)["shown"] == tools.MAX_COMMENTS
    assert "truncated" in json.loads(tools.run_tool("get_issue", {"repo": "o/r", "number": 5}, True))["body"]


def test_competing_prs_counted():
    out = json.loads(tools.run_tool("find_competing_prs", {"repo": "o/r", "number": 5}, True))
    assert out["open"] == 1


def test_lean_cache_hits_repeated_calls():
    llm = FakeLLM("o/r", 5)
    llm.plan.insert(1, llm.plan[0])  # model asks for the same issue twice
    result = agent.scout("o/r", 5, llm, lean=True)
    assert result["stats"]["cache_hits"] == 1


def test_naive_mode_does_not_cache():
    llm = FakeLLM("o/r", 5)
    llm.plan.insert(1, llm.plan[0])
    result = agent.scout("o/r", 5, llm, lean=False)
    assert result["stats"]["cache_hits"] == 0


def test_spans_have_agent_tracing_attributes(offline):
    agent.scout("o/r", 5, FakeLLM("o/r", 5), lean=True)
    ss = spans(offline)
    ops = {s["attributes"]["sentry.op"]["value"] for s in ss}
    assert {"gen_ai.invoke_agent", "gen_ai.chat", "gen_ai.execute_tool"} <= ops
    chat = next(s for s in ss if s["attributes"]["sentry.op"]["value"] == "gen_ai.chat")
    for key in ["gen_ai.request.model", "gen_ai.response.model", "gen_ai.usage.input_tokens",
                "gen_ai.usage.output_tokens", "gen_ai.input.messages", "gen_ai.conversation.id"]:
        assert key in chat["attributes"], key
    conversation_id = chat["attributes"]["gen_ai.conversation.id"]["value"]
    assert conversation_id.startswith("scout-o-r-5-") and "/" not in conversation_id
    tool = next(s for s in ss if s["attributes"]["sentry.op"]["value"] == "gen_ai.execute_tool")
    for key in ["gen_ai.tool.name", "gen_ai.tool.call.arguments", "gen_ai.tool.call.result"]:
        assert key in tool["attributes"], key


def test_tool_errors_are_structured_in_lean_and_marked_on_span(offline, monkeypatch):
    def boom(path, params=None):
        raise tools.ToolError("GitHubRateLimited", "rate limit", retryable=False)

    monkeypatch.setattr(tools, "_get", boom)
    result = agent.scout("o/r", 5, FakeLLM("o/r", 5), lean=True)
    assert result["stats"]["tool_errors"] == 4
    errs = [s for s in spans(offline) if s["status"] == "error"]
    assert errs and errs[0]["attributes"]["error.type"]["value"] == "GitHubRateLimited"
    assert json.loads(errs[0]["attributes"]["gen_ai.tool.call.result"]["value"])["error_type"] == "GitHubRateLimited"


def test_parse_handles_code_fences():
    assert agent._parse('```json\n{"verdict": "skip"}\n```') == {"verdict": "skip"}


def _llm_with(monkeypatch, tmp_path, responses):
    """Real LLM client with canned HTTP responses; returns (llm, sleeps, error log reader)."""
    import httpx

    from scout import llm as llm_mod

    queue = [httpx.Response(s, headers=h, json=b, request=httpx.Request("POST", "http://test")) for s, h, b in responses]
    sleeps = []
    log = tmp_path / "errors.jsonl"
    monkeypatch.setenv("SCOUT_ERROR_LOG", str(log))
    monkeypatch.setattr(llm_mod.httpx, "post", lambda *a, **k: queue.pop(0))
    monkeypatch.setattr(llm_mod.time, "sleep", sleeps.append)
    return llm_mod.LLM(), sleeps, lambda: [json.loads(l) for l in log.read_text().splitlines()]


OK = (200, {}, {"choices": [{"message": {"role": "assistant", "content": "{}"}}]})
BROKEN = (400, {}, {"error": {"message": "bad call", "code": "tool_use_failed", "failed_generation": "<oops"}})


@pytest.mark.parametrize("code", ["tool_use_failed", "output_parse_failed"])
def test_bad_output_retried_once_and_full_body_saved(monkeypatch, tmp_path, code):
    body = {"error": {**BROKEN[2]["error"], "code": code}}
    llm, _, log = _llm_with(monkeypatch, tmp_path, [(400, {}, body), OK])
    llm.chat([], [])
    assert getattr(llm, code) == 1
    assert json.loads(log()[0]["body"]) == body


@pytest.mark.parametrize("code", ["tool_use_failed", "output_parse_failed"])
def test_bad_output_twice_fails(monkeypatch, tmp_path, code):
    import httpx

    bad = (400, {}, {"error": {"code": code}})
    llm, _, log = _llm_with(monkeypatch, tmp_path, [bad, bad, OK])
    with pytest.raises(httpx.HTTPStatusError):
        llm.chat([], [])
    assert [e["will_retry"] for e in log()] == [True, False]


@pytest.mark.parametrize("status,code", [(413, "rate_limit_exceeded"), (400, "other")])
def test_413_and_other_400s_are_logged_not_retried(monkeypatch, tmp_path, status, code):
    import httpx

    llm, sleeps, log = _llm_with(monkeypatch, tmp_path, [(status, {}, {"error": {"code": code}}), OK])
    with pytest.raises(httpx.HTTPStatusError):
        llm.chat([], [])
    assert len(log()) == 1 and sleeps == []


def test_rate_limit_waits_and_is_counted(monkeypatch, tmp_path):
    llm, sleeps, log = _llm_with(monkeypatch, tmp_path, [(429, {"retry-after": "7"}, {"error": {}}), OK])
    llm.chat([], [])
    assert sleeps == [7.0] and llm.rate_limit_wait_s == 7.0 and len(log()) == 1


@pytest.mark.parametrize("empties,answered", [(1, True), (2, False)])
def test_empty_answer_retried_once(empties, answered):
    llm = FakeLLM("o/r", 5)
    real, left = llm.chat, [empties]

    def chat(messages, tools_):
        if llm.step == len(llm.plan) and left[0]:
            left[0] -= 1
            return {"choices": [{"message": {"role": "assistant", "content": ""}, "finish_reason": "stop"}]}
        return real(messages, tools_)

    llm.chat = chat
    result = agent.scout("o/r", 5, llm, lean=True)
    assert (result["answer"] is not None) == answered
    assert result["stats"]["empty_answers"] == empties


def test_verbose_log_reports_each_step_without_keys(monkeypatch, capsys):
    monkeypatch.setenv("LLM_API_KEY", "secret-llm")
    monkeypatch.setenv("GITHUB_TOKEN", "secret-gh")
    lines = []
    agent.scout("o/r", 5, FakeLLM("o/r", 5), log=lines.append)
    text = "\n".join(lines)
    assert text.count("model call:") == 5 and text.count("tool call:") == 4
    assert 'get_issue {"repo": "o/r", "number": 5}' in text
    assert "tokens in" in text and "chars" in text and "secret" not in text

    agent.scout("o/r", 5, FakeLLM("o/r", 5))  # off by default
    assert capsys.readouterr().err == ""
