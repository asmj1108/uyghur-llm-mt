#!/bin/bash
# run_exp5_c0s_think.sh - Exp 5 final follow-up: C0S-T, zero-shot thinking
# WITH Rule 4 (the no-preamble directive), on Gemma-4-E4B and Gemma-4-31B.
#
# C0S-T = the exact C0S prompt (common/prompt_variants.py SPECIAL_CONDITIONS
# "C0S" = C0 + "Provide only the final fluent English translation without
# conversational preamble.") + thinking ON + recommended sampling
# (t=0.6, top_p=0.95, top_k=20) + max_tokens=16384 + Gemma '<channel|>'
# thought-channel split. It is the clean static-thinking control: C0-T
# lacked the directive and its unanchored finals reverted to multi-option
# meta-answers on 31B (157/997 in the thesis analysis).
#
# Cells (FLORES dev, 997 sentences; NEW files — existing .results.jsonl files
# are never overwritten):
#   Gemma-4-E4B -> results/gemma-4-e4b-it_c0_strict_thinkrec.results.jsonl
#   Gemma-4-31B -> results/gemma-4-31b-it_c0_strict_thinkrec.results.jsonl
#
# Existing cells scored alongside (read in place, never rewritten):
#   C0S (Exp3 greedy), C3L (Exp3 greedy), C3L-T (Exp5),
#   E4-A / E4-AT (Exp4 big-model study).
#
# Engine args (single 80 GB A100; same VRAM strategy as run_exp5_gemma31.sh
# and run_exp4_bigmodels.sh):
#   Gemma-4-E4B: --max-model-len 24576 --gpu-mem-util 0.90
#   Gemma-4-31B: --max-model-len 24576 --gpu-mem-util 1.0 --max-num-seqs 64
#   (at util 1.0 the default scheduler concurrency inflated vLLM's KV-cache
#    requirement past the 80 GB A100 at 24576; --max-num-seqs 64 is
#    scheduling-only and has no effect on outputs).
#
# Batch-safe: fresh-$TMPDIR safe (pixtral patch + scoring venv bootstrap);
# per-sentence checkpoint resume (a killed run resumes where it stopped);
# a 3-sentence smoke gate per model validates a closed '<channel|>' thought
# block and clean single-line finals before the full 997-sentence run, and
# verifies the C0S no-preamble directive is in the prompt.
#
# Usage:  bash /home/hpc/b279bb/b279bb29/uyghur-llm-mt/experiments/exp5_thinking_static/run_exp5_c0s_think.sh
# Or:     nohup bash /home/hpc/b279bb/b279bb29/uyghur-llm-mt/experiments/exp5_thinking_static/run_exp5_c0s_think.sh \
#             > $TMPDIR/exp5_c0s_think.log 2>&1 &

set -eu

cd "$(dirname "$0")/../../"   # repo root

PY="${TMPDIR:?TMPDIR must be set}/vllm/bin/python"
UV="${TMPDIR}/vllm/bin/uv"
export PATH="${TMPDIR}/vllm/bin:${PATH}"   # vLLM EngineCore needs ninja
export TMPDIR

"$PY" experiments/patches/patch_vllm_pixtral.py

if [ ! -x "${TMPDIR}/scoring/bin/python" ]; then
  echo "[exp5-c0s] creating scoring venv at \$TMPDIR/scoring"
  "$UV" venv "${TMPDIR}/scoring" --python 3.12
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unabel-comet "setuptools<81" 2>/dev/null || \
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unbabel-comet "setuptools<81"
fi
"${TMPDIR}/scoring/bin/python" -c "import comet, sacrebleu; print('[exp5-c0s] scoring env OK')"

RES="experiments/exp5_thinking_static/results"
E4B_MODEL="google/gemma-4-E4B-it"
BIG_MODEL="google/gemma-4-31b-it"
E4B_ARGS=(--max-model-len 24576 --gpu-mem-util 0.90)
BIG_ARGS=(--max-model-len 24576 --gpu-mem-util 1.0 --max-num-seqs 64)

smoke_gate() {
  local model="$1"
  local tag="$2"
  local label="$3"
  shift 3
  local engine_args=("$@")
  local smoke_file="${RES}/${tag}_c0_strict_thinkrec_n3.results.jsonl"

  # Only the C0S-T smoke checkpoint is removed, never a full results file.
  rm -f "$smoke_file"
  echo "[exp5-c0s] ${label} smoke gate: 3 episodes of C0S-T"
  "$PY" -u experiments/exp5_thinking_static/run_exp5.py --phase translate \
      --models "$model" --arms thinkrec --conditions C0S --limit 3 \
      "${engine_args[@]}"

  "$PY" - "$smoke_file" "$label" <<'SMOKE'
import json
import sys

path, label = sys.argv[1], sys.argv[2]
with open(path, encoding="utf-8") as f:
    recs = [json.loads(line) for line in f if line.strip()]

closed = [r for r in recs
          if r.get("answered") and (r.get("reasoning") or "").strip()]

BAD_START = ("**", "#", "Option ", "Here is", "Here are", "Depending on",
             "Based on the analysis", "Based on the context",
             "The translation is", "The sentence translates")


def clean_single(t):
    s = (t or "").strip()
    if not s or "\n" in s or "<channel|>" in s:
        return False
    return not s.startswith(BAD_START)


clean = [r for r in closed if clean_single(r.get("translation"))]
bad_prompt = [r for r in recs
              if "without conversational preamble" not in (r.get("prompt") or "")]
bad_cond = [r for r in recs
            if r.get("condition") != "C0S_thinkrec"
            or not r.get("thinking")]

print(f"[exp5-c0s] {label} C0S-T smoke: {len(recs)} episodes; "
      f"{len(closed)}/{len(recs)} closed a <channel|> thought block; "
      f"{len(clean)}/{len(closed)} clean single-line finals; "
      f"C0S directive missing in {len(bad_prompt)}; bad condition in "
      f"{len(bad_cond)}")

if len(recs) < 3:
    print("[exp5-c0s] !! smoke produced <3 records — aborting before the full run.")
    sys.exit(1)
if bad_prompt:
    print("[exp5-c0s] !! C0S no-preamble directive missing from the prompt — "
          "aborting (check --conditions C0S / COND_SLUG).")
    sys.exit(1)
if bad_cond:
    print("[exp5-c0s] !! smoke records are not C0S_thinkrec — aborting.")
    sys.exit(1)
if len(closed) < 2 or len(clean) < 2:
    print("[exp5-c0s] !! Gemma thinking channel / clean single-line finals NOT "
          "confirmed — aborting before the full run.")
    sys.exit(1)
SMOKE
}

# --- 1. Gemma-4-E4B C0S-T (engine: 24576 @ 0.90) -----------------------------
echo "[exp5-c0s] Gemma-4-E4B engine config: ${E4B_ARGS[*]}"
smoke_gate "$E4B_MODEL" "gemma-4-e4b-it" "Gemma-E4B" "${E4B_ARGS[@]}"
"$PY" -u experiments/exp5_thinking_static/run_exp5.py --phase translate \
    --models "$E4B_MODEL" --arms thinkrec --conditions C0S "${E4B_ARGS[@]}"

# --- 2. Gemma-4-31B C0S-T (engine: 24576 @ 1.0, max-num-seqs 64) ------------
echo "[exp5-c0s] Gemma-4-31B engine config: ${BIG_ARGS[*]}"
smoke_gate "$BIG_MODEL" "gemma-4-31b-it" "Gemma-31B" "${BIG_ARGS[@]}"
"$PY" -u experiments/exp5_thinking_static/run_exp5.py --phase translate \
    --models "$BIG_MODEL" --arms thinkrec --conditions C0S "${BIG_ARGS[@]}"

# --- 3. scoring + analysis (scoring env) -------------------------------------
"${TMPDIR}/scoring/bin/python" -u \
    experiments/exp5_thinking_static/score_exp5_c0s_think.py

echo "[exp5-c0s] done — see experiments/exp5_thinking_static/results/exp5_c0s_think_summary.md"
