#!/bin/bash
# run_devtest_agent.sh - Held-out FLORES-200 devtest (1,012 sentences):
# OPTIONAL agentic block (the expensive part — run only if A100 time allows).
# Self-contained for a batch job (fresh-$TMPDIR safe).
#
# Prerequisite (run LOCALLY on the workstation — needs apertium):
#   cd src && ~/miniforge3/envs/mudt/bin/python run_flores_dev.py \
#       --split devtest --no-translate
#   -> stats/flores_dev/devtest.results.jsonl
#
# Cells (all written to exp3_cross_family/results_devtest/, never to results/):
#   1. Qwen3.5-9B   E4-A   agentic, thinking OFF, greedy, 24 calls / 8 rounds
#                          / 512 tokens (the Exp 4 protocol)
#   2. Gemma-4-31B  E4-AT  agentic, thinking ON, recommended sampling
#                          (t=0.6, top_p=0.95, top_k=20), proportional budget
#                          alpha=1 floor 4, 16k tokens/turn
#   3. Gemma-4-31B  C3L    static lean push, greedy (same prompt as dev C3L)
#   4. Gemma-4-31B  C3L-T  static lean push + thinking (Exp 5 arm T); a
#                          3-sentence smoke gate validates the '<channel|>'
#                          thought-channel split before the full run
#
# Gemma-4-31B engine args follow run_exp4_bigmodels.sh / run_exp5_gemma31.sh
# (--max-model-len 24576 --gpu-mem-util 1.0 --max-num-seqs 64: the 80GB A100
# KV-cache strategy; --max-num-seqs is scheduling-only, no output effect).
#
# Runtime (one 80GB A100, rough): E4-A Qwen-9B ~2-3 h; Gemma-31B C3L ~10 min;
#   C3L-T ~2-4 h (thinking decodes dominate); E4-AT ~4-6 h. All cells
#   checkpoint per record — a killed session resumes where it stopped.
#
# Usage:
#   bash experiments/exp3_cross_family/run_devtest_agent.sh

set -eu

cd "$(dirname "$0")/../../"   # repo root

ANALYSIS="stats/flores_dev/devtest.results.jsonl"
REFS="flores200_dataset/eng_Latn.devtest"
OUT="experiments/exp3_cross_family/results_devtest"

if [ ! -f "$ANALYSIS" ]; then
  echo "[devtest-agent] missing $ANALYSIS — generate it LOCALLY first (needs apertium):"
  echo "  cd src && ~/miniforge3/envs/mudt/bin/python run_flores_dev.py --split devtest --no-translate"
  exit 1
fi

PY="${TMPDIR:?TMPDIR must be set}/vllm/bin/python"
UV="${TMPDIR}/vllm/bin/uv"
export PATH="${TMPDIR}/vllm/bin:${PATH}"   # vLLM EngineCore needs ninja
export TMPDIR

"$PY" experiments/patches/patch_vllm_pixtral.py

if [ ! -x "${TMPDIR}/scoring/bin/python" ]; then
  echo "[devtest-agent] creating scoring venv at \$TMPDIR/scoring"
  "$UV" venv "${TMPDIR}/scoring" --python 3.12
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unbabel-comet "setuptools<81"
fi
"${TMPDIR}/scoring/bin/python" -c "import comet, sacrebleu; print('[devtest-agent] scoring env OK')"

DEV_ARGS=(--analysis-jsonl "$ANALYSIS" --refs "$REFS" --results-dir "$OUT")

# --- 1. Qwen3.5-9B E4-A (greedy, thinking OFF, fixed 24 calls / 8 rounds) -----
"$PY" -u experiments/exp4_agentic_retrieval/run_exp4.py --mode translate \
    --models Qwen/Qwen3.5-9B --conditions E4-A \
    --max-calls 24 --max-rounds 8 --max-tokens 512 \
    "${DEV_ARGS[@]}"

# --- 2. Gemma-4-31B E4-AT (thinking, recommended sampling, proportional) -----
"$PY" -u experiments/exp4_agentic_retrieval/run_exp4.py --mode translate \
    --models google/gemma-4-31b-it --conditions E4-AT \
    --budget-policy proportional --budget-alpha 1.0 --budget-floor 4 \
    --max-calls 24 --max-rounds 8 \
    --max-model-len 24576 --gpu-mem-util 1.0 --max-num-seqs 64 \
    "${DEV_ARGS[@]}"

# --- 3. Gemma-4-31B static push cells: C3L (greedy) and C3L-T (thinking) -----
G31B_ARGS=(--models google/gemma-4-31b-it --conditions C3L
           --analysis "$ANALYSIS" --refs "$REFS" --results-dir "$OUT"
           --max-model-len 24576 --gpu-mem-util 1.0 --max-num-seqs 64)

"$PY" -u experiments/exp3_cross_family/run_devtest.py --arms greedy "${G31B_ARGS[@]}"

# smoke gate for the thinking channel before spending hours on C3L-T
"$PY" -u experiments/exp3_cross_family/run_devtest.py --arms thinkrec \
    --limit 3 "${G31B_ARGS[@]}"

"$PY" - <<'SMOKE'
import json, sys
path = ("experiments/exp3_cross_family/results_devtest/"
        "gemma-4-31b-it_c3_dict_lemma_thinkrec_n3.results.jsonl")
recs = [json.loads(l) for l in open(path, encoding="utf-8")]
ok = [r for r in recs if r.get("answered") and (r.get("reasoning") or "").strip()]
print(f"[devtest-agent] Gemma-31B C3L-T smoke: {len(ok)}/{len(recs)} sentences "
      f"answered with a closed <channel|> thought block")
if len(ok) < 2:
    print("[devtest-agent] !! thinking channel NOT confirmed — aborting before "
          "the full C3L-T run.")
    sys.exit(1)
SMOKE

"$PY" -u experiments/exp3_cross_family/run_devtest.py --arms thinkrec "${G31B_ARGS[@]}"

# --- 4. scoring (every completed devtest cell; n_boot=10000) -----------------
"${TMPDIR}/scoring/bin/python" -u experiments/exp3_cross_family/score_devtest.py \
    --analysis "$ANALYSIS" --results-dir "$OUT" --n-boot 10000

echo "[devtest-agent] done — see $OUT/exp3_devtest_summary.md"
