# Bounty Scout

An AI agent that answers one question before you spend an evening on an open-source bounty: **is this issue actually worth attempting?**

It checks whether the issue is still open and unassigned, counts competing pull requests and claims, reads maintainer replies, and looks for an AI-contribution policy. Then it returns a verdict.

**Illustrative example only** (made-up values showing the output format, not a real result):

```json
{"verdict": "skip", "score": 2, "competing_attempts": 6, "ai_policy": "disclosure required",
 "reasons": ["6 open PRs already reference the issue", "maintainer told another contributor to go ahead"]}
```

Every model call and tool call is traced with **Sentry Agent Tracing** (`gen_ai.invoke_agent`, `gen_ai.chat`, `gen_ai.execute_tool` spans with token usage, tool arguments/results and a conversation id).

## Two versions, so the traces can be compared

| | v1 `--naive` | v2 (default) |
|---|---|---|
| Tool output | raw GitHub API JSON | only the fields needed, long text truncated |
| Repeated tool calls | re-fetched every time | cached per run (`scout.cache_hit` on the span) |
| Tool errors | Python traceback sent to the model | short JSON error, span marked `error` with `error.type` |
| Step limit | 15 | 8 |

Model API errors are handled the same way in both versions: rate limits (429) are retried up to twice, a broken tool call (`tool_use_failed`), unparseable output (`output_parse_failed`) or an empty final answer is retried once, and 413 (request too large) is never retried or worked around. `run_all.sh` saves the full provider error body of every failed request in `results/*.llm_errors.jsonl`.

## Run it

Requires Python 3.10+.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then fill in the values
set -a; source .env; set +a

python main.py asyncapi/website#5983           # v2
python main.py asyncapi/website#5983 --naive   # v1
```

- `LLM_API_KEY`: any OpenAI-compatible API. Defaults to Groq's free tier with the open-weight `openai/gpt-oss-20b`. Change `LLM_BASE_URL` / `LLM_MODEL` / `LLM_PROVIDER` for OpenRouter, Ollama, etc.
- `SENTRY_DSN`: from your Sentry project. Without it, spans are written to `traces.jsonl` and you can summarise them with `python -m scout.report`.
- `GITHUB_TOKEN` (optional): raises GitHub's limit from 60 to 5,000 requests/hour.
- `--verbose` prints each model and tool call live (arguments, result size, time, tokens). It goes to stderr, so stdout is still just the JSON result.
- `--fake` runs a scripted model for offline testing (no API key needed). Its token counts are estimates, not real usage.

In Sentry, open **Explore → Agents** (or Dashboards → AI Agents) to see runs, models, tools, and the Conversations view.

## Tests

```bash
pip install pytest && python -m pytest -q
```

## Credits

Span names and attributes follow Sentry's [manual agent instrumentation guide](https://docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/). Built with help from Claude Code (AI-assisted).
