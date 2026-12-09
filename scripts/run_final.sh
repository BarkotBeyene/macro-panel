#!/usr/bin/env bash
# Final runs (Milestone III). Needs Ollama running; run inside tmux.
#   bash scripts/run_final.sh --stage agents --episodes all --seed 1 --run-id r1-main
#   bash scripts/run_final.sh --stage faithfulness --source-run r1-main --run-id r2-faith
#   bash scripts/run_final.sh --stage resume --run-id r1-main
# Protect server outputs on every Mac -> server sync:
#   rsync -av --exclude-from=.server-exclude --exclude results/final/ ./ <user>@<server>:~/fall2026-genai-team5/
# R0: both model nowcasts should cover all 33 episodes:
#   python -c "from src.agents.evidence import load_model_nowcasts as l; print(l().groupby('system')['episode'].nunique())"
# Count final redecisions without a usable forecast (they retain the saved forecast):
#   grep -c REDECIDE_PARSE_FAIL logs/r0-faith-*.log || true
set -Eeuo pipefail
cd "$(dirname "$0")/.."
[ -f .venv/bin/activate ] && source .venv/bin/activate
export MACRO_LLM_BACKEND="${MACRO_LLM_BACKEND:-openai}"
export MACRO_LLM_MODEL="${MACRO_LLM_MODEL:-llama3.1:8b}"
export MACRO_LLM_URL="${MACRO_LLM_URL:-http://localhost:11434/v1}"
WORKERS="${WORKERS:-4}"; REPEATS="${REPEATS:-3}"; NOISE_RUNS="${NOISE_RUNS:-5}"; ARGS="$*"
STAGE=agents EPISODES=all SEED=1 MV_TEMPS="" RUN_ID="" LIMIT="" SOURCE="" VARIANT="saved scrubbed"
SYSTEMS="panel single_agent majority_vote"; EVAL_SYSTEMS="panel single_agent"
while [ $# -gt 0 ]; do
  [ $# -ge 2 ] || { echo "flag $1 needs a value" >&2; exit 2; }
  case "$1" in
    --stage) STAGE="$2";; --episodes) EPISODES="$2";; --seed) SEED="$2";; --mv-temps) MV_TEMPS="$2";;
    --run-id) RUN_ID="$2";; --limit) LIMIT="$2";; --systems) SYSTEMS="${2//,/ }";;
    --source-run) SOURCE="$2";; --variant) VARIANT="${2//,/ }";;
    *) echo "unknown flag $1" >&2; exit 2;;
  esac
  shift 2
done
case "$RUN_ID" in
  ""|.|..|*[!a-zA-Z0-9._-]*) echo "--run-id must be a nonempty name containing only letters, digits, '.', '_' or '-'" >&2; exit 2;;
esac
case "$SOURCE" in
  .|..|*[!a-zA-Z0-9._-]*) echo "--source-run must name a run in results/final" >&2; exit 2;;
esac
OUT="results/final/$RUN_ID"
if [ "$STAGE" != resume ] && [ -e "$OUT" ]; then
  echo "$OUT exists: use a new --run-id (or --stage resume for agents)" >&2
  exit 2
fi
if [ "$STAGE" = resume ]; then
  [ -f "$OUT/run.json" ] && [ -f "$OUT/manifest.json" ] || { echo "no run to resume at $OUT" >&2; exit 2; }
  MACRO_LLM_BACKEND="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["backend"])' "$OUT/run.json")"
  MACRO_LLM_MODEL="$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["model"])' "$OUT/run.json")"
  SAVED_URL="$(python -c 'import json,sys; print(json.load(open(sys.argv[1])).get("url") or "")' "$OUT/run.json")"
  if [ -n "$SAVED_URL" ]; then MACRO_LLM_URL="$SAVED_URL"; fi
  export MACRO_LLM_BACKEND MACRO_LLM_MODEL MACRO_LLM_URL
fi

COMMIT="$(git rev-parse HEAD 2>/dev/null || cat COMMIT 2>/dev/null || echo unknown)"
DIGEST=none
if [ "$MACRO_LLM_BACKEND" = openai ]; then
  OLLAMA_URL="${MACRO_LLM_URL%/}"; OLLAMA_URL="${OLLAMA_URL%/v1}"
  DIGEST="$(curl -fsS "$OLLAMA_URL/api/tags" | python -c 'import json,sys,os; m=os.environ["MACRO_LLM_MODEL"]; print(next((x["digest"] for x in json.load(sys.stdin)["models"] if x["name"]==m),"unknown"))' || echo unknown)"
fi
if [ "$MACRO_LLM_BACKEND" != fake ]; then
  [ "$COMMIT" != unknown ] || { echo "no commit: run 'git rev-parse HEAD > COMMIT' before rsync" >&2; exit 2; }
  [ "$DIGEST" != unknown ] || { echo "no Ollama digest for $MACRO_LLM_MODEL: is ollama serve running?" >&2; exit 2; }
fi

check_complete() {
  python - "$1" <<'EOF'
import collections
import json
import sys

d = sys.argv[1]
with open(f"{d}/run.json") as f:
    meta = json.load(f)
with open(f"{d}/runs.jsonl") as f:
    recs = [json.loads(line) for line in f if line.strip()]
keys = collections.Counter((r["system"], r["episode"]) for r in recs)
want = {(s, e) for s in meta["systems"] for e in meta["episodes"]}
missing = want - set(keys)
dupes = [k for k, n in keys.items() if n > 1]
failed = sum(r.get("decision_failed", False) for r in recs)
print(f"{d}: {len(want & set(keys))}/{len(want)} records, {len(dupes)} duplicates, {failed} failed decisions")
sys.exit(1 if missing or dupes else 0)
EOF
}

manifest() {
  STEP="$1" STATUS="${2:-}" OUT="$OUT" RUN_ID="$RUN_ID" STAGE="$STAGE" ARGS="$ARGS" COMMIT="$COMMIT" \
  DIGEST="$DIGEST" SEED="$SEED" SOURCE="$SOURCE" VARIANT="$VARIANT" REPEATS="$REPEATS" \
  NOISE_RUNS="$NOISE_RUNS" EVAL_SYSTEMS="$EVAL_SYSTEMS" WORKERS="$WORKERS" python - <<'EOF'
import datetime
import glob
import hashlib
import json
import os
import pathlib

from src.agents.config import BUDGET, MAX_BUY_TURNS, PROMPT_VERSION

e = os.environ
out = pathlib.Path(e["OUT"])
p = out / "manifest.json"
m = json.loads(p.read_text()) if p.exists() else {}
now = datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")
if e["STEP"] == "start":
    if e["STAGE"] == "resume":
        m.setdefault("resumes", []).append({"start_utc": now, "git_commit": e["COMMIT"]})
        m["status"] = "running"
    else:
        m.update(run_id=e["RUN_ID"], stage=e["STAGE"], command=e["ARGS"], git_commit=e["COMMIT"],
                 prompt_version=PROMPT_VERSION, max_buy_turns=MAX_BUY_TURNS, budget=BUDGET,
                 backend=e["MACRO_LLM_BACKEND"], model=e["MACRO_LLM_MODEL"], url=e["MACRO_LLM_URL"],
                 ollama_digest=e["DIGEST"], workers=int(e["WORKERS"]), seed=int(e["SEED"]),
                 start_utc=now, status="running")
        m["nowcast_files"] = {f: hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
                              for f in sorted(glob.glob("results/forecasts/*-baselines/runs.jsonl"))}
        if e["STAGE"] == "faithfulness":
            m.update(source_run=e["SOURCE"], evaluated_systems=e["EVAL_SYSTEMS"].split(),
                     variants=e["VARIANT"].split(), repeats=int(e["REPEATS"]), noise_runs=int(e["NOISE_RUNS"]))
else:
    srcs = [out / "run.json"] + ([pathlib.Path("results/final", e["SOURCE"], "run.json")] if e["SOURCE"] else [])
    for f in srcs:
        if f.is_file():
            meta = json.loads(f.read_text())
            key = "source_systems" if e["STAGE"] == "faithfulness" else "systems"
            m.update(episodes=meta["episodes"], **{key: meta["systems"]},
                     mv_temperatures=meta.get("mv_temperatures"),
                     evidence_table_sha256=meta.get("evidence_table_sha256"),
                     episodes_sha256=meta.get("episodes_sha256"))
            break
    m.update(end_utc=now, status=e["STATUS"])
    if e["STAGE"] == "resume":
        m["resumes"][-1].update(end_utc=now, status=e["STATUS"])
p.write_text(json.dumps(m, indent=2))
EOF
}

mkdir -p "$OUT" logs
manifest start
trap 'manifest end failed' ERR
if [ "$STAGE" = agents ]; then
  EP="$EPISODES"; [ "$EP" = dev ] && EP=pilot
  read -r -a SYSTEM_ARGS <<< "$SYSTEMS"
  AGENT_ARGS=(--systems "${SYSTEM_ARGS[@]}" --episodes "$EP" --seed "$SEED" --workers "$WORKERS" --out-dir "$OUT")
  [ -n "$LIMIT" ] && AGENT_ARGS+=(--limit "$LIMIT")
  [ -n "$MV_TEMPS" ] && AGENT_ARGS+=(--mv-temps "$MV_TEMPS")
  python -m src.agents.orchestrator "${AGENT_ARGS[@]}"
  check_complete "$OUT"
elif [ "$STAGE" = faithfulness ]; then
  SRC="results/final/$SOURCE"
  [ -n "$SOURCE" ] && [ -f "$SRC/runs.jsonl" ] || { echo "--source-run must name a finished run in results/final" >&2; false; }
  check_complete "$SRC"
  SRC_MANIFEST="$SRC/manifest.json" DIGEST="$DIGEST" python - <<'EOF'
import json
import os
import sys

from src.agents.config import PROMPT_VERSION

with open(os.environ["SRC_MANIFEST"]) as f:
    m = json.load(f)
cur = {"backend": os.environ["MACRO_LLM_BACKEND"], "model": os.environ["MACRO_LLM_MODEL"],
       "ollama_digest": os.environ["DIGEST"], "prompt_version": PROMPT_VERSION}
bad = {k: (m.get(k), v) for k, v in cur.items() if m.get(k) != v}
sys.exit(f"R2 settings differ from the source run: {bad}" if bad else 0)
EOF
  PIDS=()
  read -r -a VARIANT_ARGS <<< "$VARIANT"
  for SYS in $EVAL_SYSTEMS; do
    python -m src.evaluation.faithfulness "$SRC" --decide src.agents.chair:redecide --systems "$SYS" \
        --repeats "$REPEATS" --variants "${VARIANT_ARGS[@]}" --noise-runs "$NOISE_RUNS" --out "$OUT/$SYS" \
        > "logs/${RUN_ID}-${SYS}.log" 2>&1 &
    PIDS+=("$!")
  done
  FAILED=0
  for pid in "${PIDS[@]}"; do
    if ! wait "$pid"; then
      echo "faithfulness process $pid failed: see logs/${RUN_ID}-*.log" >&2
      FAILED=1
    fi
  done
  [ "$FAILED" -eq 0 ]
  for SYS in $EVAL_SYSTEMS; do
    [ -f "$OUT/$SYS/summary.csv" ] || { echo "faithfulness $SYS failed: see logs/${RUN_ID}-${SYS}.log" >&2; false; }
  done
  python -m src.agents.report "$SRC" --faithfulness "$OUT/panel" "$OUT/single_agent" --out "$OUT/report"
elif [ "$STAGE" = resume ]; then
  python -m src.agents.orchestrator --resume "$OUT" --workers "$WORKERS"
  check_complete "$OUT"
else
  echo "unknown --stage $STAGE" >&2
  false
fi
trap - ERR
manifest end ok
echo "done: $OUT"
