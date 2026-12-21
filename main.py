"""CLI: python main.py owner/repo#123 [--naive] [--fake] [--verbose]"""

from __future__ import annotations

import argparse
import json
import re
import sys

import sentry_sdk

from scout import tracing
from scout.agent import scout
from scout.llm import LLM, FakeLLM


def main() -> int:
    p = argparse.ArgumentParser(description="Bounty Scout: is this GitHub bounty worth attempting?")
    p.add_argument("target", help="owner/repo#issue, e.g. asyncapi/website#5983")
    p.add_argument("--naive", action="store_true", help="run v1 (raw tool output, no cache)")
    p.add_argument("--fake", action="store_true", help="scripted model, for offline testing only")
    p.add_argument("--verbose", action="store_true", help="print each model and tool call live (to stderr)")
    a = p.parse_args()

    m = re.fullmatch(r"([\w.-]+/[\w.-]+)#(\d+)", a.target)
    if not m:
        p.error("target must look like owner/repo#123")
    repo, number = m.group(1), int(m.group(2))

    sink = tracing.init_tracing()
    llm = FakeLLM(repo, number) if a.fake else LLM()
    if not a.fake and not llm.api_key:
        p.error("set LLM_API_KEY (or use --fake)")

    options = {"log": lambda line: print(line, file=sys.stderr, flush=True)} if a.verbose else {}
    result = scout(repo, number, llm, lean=not a.naive, **options)
    sentry_sdk.flush()
    print(json.dumps(result, indent=2))
    print(f"\n[traces sent to {'Sentry' if sink == 'sentry' else tracing.LOCAL_TRACE_FILE}]", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
