"""Summarise locally captured spans (traces.jsonl) per agent run.

Useful before you have Sentry screenshots, or to double-check the dashboard.
Usage: python -m scout.report [traces.jsonl]
"""

from __future__ import annotations

import collections
import json
import sys


def attr(span: dict, key: str, default=None):
    return span.get("attributes", {}).get(key, {}).get("value", default)


def main(path: str = "traces.jsonl") -> None:
    spans = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    by_trace = collections.defaultdict(list)
    for s in spans:
        by_trace[s["trace_id"]].append(s)

    for trace_id, items in by_trace.items():
        agent = next((s for s in items if attr(s, "sentry.op") == "gen_ai.invoke_agent"), None)
        if not agent:
            continue
        chats = [s for s in items if attr(s, "sentry.op") == "gen_ai.chat"]
        tools = [s for s in items if attr(s, "sentry.op") == "gen_ai.execute_tool"]
        calls = collections.Counter(
            (attr(t, "gen_ai.tool.name"), attr(t, "gen_ai.tool.call.arguments")) for t in tools
        )
        dupes = sum(n - 1 for n in calls.values() if n > 1)
        result_chars = sum(len(attr(t, "gen_ai.tool.call.result", "") or "") for t in tools)
        duration = agent["end_timestamp"] - agent["start_timestamp"]
        print(f"{attr(agent, 'gen_ai.agent.name')}  {attr(agent, 'scout.target')}  trace={trace_id[:8]}")
        print(f"  duration        {duration:.1f}s")
        print(f"  model calls     {len(chats)}")
        print(f"  tool calls      {len(tools)} (duplicates: {dupes}, errors: {sum(t['status'] == 'error' for t in tools)})")
        print(f"  tool output     {result_chars:,} chars sent back to the model")
        print(f"  tokens          in={attr(agent, 'gen_ai.usage.input_tokens', 0):,} out={attr(agent, 'gen_ai.usage.output_tokens', 0):,}")
        slowest = max(chats + tools, key=lambda s: s["end_timestamp"] - s["start_timestamp"], default=None)
        if slowest:
            print(f"  slowest span    {slowest['name']} ({slowest['end_timestamp'] - slowest['start_timestamp']:.2f}s)")
        print(f"  status          {agent['status']}")
        print()


if __name__ == "__main__":
    main(*sys.argv[1:])
