#!/usr/bin/env bash
# One-shot runner for the Sentry challenge write-up.
# Asks for your keys (typed input is hidden and never written to the results),
# runs each target with v1 (--naive) and v2, and writes results/RESULTS.md.
#
#   bash run_all.sh            # real run, traces go to your Sentry project
#   bash run_all.sh "owner/repo#123"   # only these targets
#   SCOUT_RESULTS_DIR=results/x bash run_all.sh   # keep earlier results
#   SCOUT_FAKE=1 bash run_all.sh   # offline test, no keys needed
set -euo pipefail
cd "$(dirname "$0")"

TARGETS=(
  "asyncapi/website#5983"
  "asyncapi/asyncapi-react#1418"
  "paraspell/xcm-tools#2827"
  "Expensify/App#110193"
)
[ $# -eq 0 ] || TARGETS=("$@")
RESULTS_DIR="${SCOUT_RESULTS_DIR:-results}"

if [ ! -d .venv ]; then
  python3 -m venv .venv
fi
# shellcheck disable=SC1091
source .venv/bin/activate
pip install -q -r requirements.txt

FAKE_FLAG=""
if [ "${SCOUT_FAKE:-}" = "1" ]; then
  FAKE_FLAG="--fake"
  export SCOUT_TRACE_FILE=traces.jsonl
else
  [ -f .env ] && { set -a; source .env; set +a; }
  [ -n "${SENTRY_DSN:-}" ]  || read -rp  "Sentry DSN: " SENTRY_DSN
  [ -n "${LLM_API_KEY:-}" ] || { read -rsp "Groq API key (hidden): " LLM_API_KEY; echo; }
  [ -n "${GITHUB_TOKEN:-}" ] || { read -rsp "GitHub token (optional, Enter to skip, hidden): " GITHUB_TOKEN; echo; }
  export SENTRY_DSN LLM_API_KEY GITHUB_TOKEN
fi
export SENTRY_AGENT_HINTS=0

# Groq's free tier limits tokens per minute, so let the window reset between runs.
PAUSE="${SCOUT_PAUSE:-60}"
[ -z "$FAKE_FLAG" ] || PAUSE=0

mkdir -p "$RESULTS_DIR"
OUT="$RESULTS_DIR/RESULTS.md"
{
  echo "# Bounty Scout runs ($(date '+%Y-%m-%d %H:%M %Z'))"
  echo
  echo "Model: ${LLM_MODEL:-openai/gpt-oss-20b} via ${LLM_PROVIDER:-groq}${FAKE_FLAG:+ (FAKE offline run, numbers are not real)}"
  echo
  echo "| Target | Version | Verdict | Steps | Tool calls | Cache hits | Tool errors | Tool output chars | Input tokens | Output tokens | Seconds | Rate-limit wait (s) | Broken tool calls | Unparseable outputs | Empty answers |"
  echo "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"
} > "$OUT"

first=1
for target in "${TARGETS[@]}"; do
  for mode in naive lean; do
    flag=""; label="v2"
    if [ "$mode" = naive ]; then flag="--naive"; label="v1"; fi
    safe=$(echo "$target" | tr '/#' '__')
    [ "$first" = 1 ] || sleep "$PAUSE"
    first=0
    # Full provider error bodies for this run (one JSON object per failed request).
    export SCOUT_ERROR_LOG="$RESULTS_DIR/${safe}_${label}.llm_errors.jsonl"
    rm -f "$SCOUT_ERROR_LOG"
    echo ">> $target ($label)"
    if python main.py "$target" $flag $FAKE_FLAG > "$RESULTS_DIR/${safe}_${label}.json" 2> "$RESULTS_DIR/${safe}_${label}.err"; then
      python - "$target" "$label" "$RESULTS_DIR/${safe}_${label}.json" >> "$OUT" <<'PY'
import json, sys
target, label, path = sys.argv[1:]
r = json.load(open(path)); s = r["stats"]; a = r.get("answer") or {}
verdict = a.get("verdict", "?") if a else "NO ANSWER"
print(f"| {target} | {label} | {verdict} | {s['steps']} | {s['tool_calls']} | {s['cache_hits']} | {s['tool_errors']} "
      f"| {s['tool_output_chars']:,} | {s['input_tokens']:,} | {s['output_tokens']:,} | {s.get('duration_s', '?')} "
      f"| {s['rate_limit_wait_s']} | {s['tool_use_failed']} | {s['output_parse_failed']} | {s['empty_answers']} |")
PY
    else
      python - "$target" "$label" "$SCOUT_ERROR_LOG" "$RESULTS_DIR/${safe}_${label}.err" >> "$OUT" <<'PY'
import json, os, sys
target, label, log, err = sys.argv[1:]
errors = [json.loads(l) for l in open(log)] if os.path.exists(log) else []
broken = sum(e["code"] == "tool_use_failed" for e in errors)
unparsed = sum(e["code"] == "output_parse_failed" for e in errors)
last = errors[-1] if errors else None
why = f"HTTP {last['status']} {last['code']}".strip() + f", see {log}" if last and not last["will_retry"] else f"see {err}"
print(f"| {target} | {label} | FAILED ({why}) | | | | | | | | | | {broken} | {unparsed} | |")
PY
    fi
  done
done

echo
echo "Done. Copy everything below this line and paste it to Claude:"
echo "------------------------------------------------------------"
cat "$OUT"
for f in "$RESULTS_DIR"/*.json; do [ -s "$f" ] || continue; echo; echo "### $f"; python -c "import json,sys;print(json.dumps(json.load(open(sys.argv[1]))['answer'],indent=1)[:800])" "$f"; done
