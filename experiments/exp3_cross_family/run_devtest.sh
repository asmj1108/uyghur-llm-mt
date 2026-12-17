#!/bin/bash
# run_devtest.sh - Held-out FLORES-200 devtest (1,012 sentences): static block.
# Self-contained for a batch job (fresh-$TMPDIR safe). Nothing under
# exp3_cross_family/results/ (the dev cells) is read or written.
#
# STAGE 0 (ANALYSIS) RUNS LOCALLY, NOT ON ALEX — the pipeline needs the
# `apertium` binary (`apertium -d src/apertium-uig uig-tagger`), which exists
# only on the workstation (~/.local/bin/apertium). On the workstation:
#
#   cd src
#   ~/miniforge3/envs/mudt/bin/python run_flores_dev.py \
#       --split devtest --no-translate
#
# -> stats/flores_dev/devtest.results.jsonl (+ devtest.stats.{json,md})
#    ~25 min on the RTX 3080 (measured ~1.3 s/sentence at batch 16).
# This script refuses to start without that file.
#
# STAGES 1-2 (A100 / vLLM env + scoring env) — this script:
#   static block: C0, C0S (C0-strict), C7, C3L  x  {Ministral-3-8B,
#                 Gemma-4-E2B, Qwen3.5-9B}
#                 greedy, thinking OFF, max_tokens=512 (Exp 3 protocol)
#   outputs      exp3_cross_family/results_devtest/
#                  <tag>_c0_baseline.results.jsonl      (<tag>_c0_strict.* ...)
#                  exp3_devtest_metrics.json, exp3_devtest_summary.md
#
# Optional agentic block (Qwen3.5-9B E4-A; Gemma-4-31B C3L / C3L-T / E4-AT)
# lives in run_devtest_agent.sh — run it separately, or pass --with-agent here.
#
# Runtime (one 80GB A100): ~30-45 min for the static block + ~10 min scoring.
#
# Usage:
#   bash experiments/exp3_cross_family/run_devtest.sh
#   bash experiments/exp3_cross_family/run_devtest.sh --with-agent

set -eu

cd "$(dirname "$0")/../../"   # repo root

WITH_AGENT=0
if [ "${1:-}" = "--with-agent" ]; then
  WITH_AGENT=1
fi

ANALYSIS="stats/flores_dev/devtest.results.jsonl"
REFS="flores200_dataset/eng_Latn.devtest"
OUT="experiments/exp3_cross_family/results_devtest"

if [ ! -f "$ANALYSIS" ]; then
  echo "[devtest] missing $ANALYSIS — generate it LOCALLY first (needs apertium):"
  echo "  cd src && ~/miniforge3/envs/mudt/bin/python run_flores_dev.py --split devtest --no-translate"
  exit 1
fi
echo "[devtest] analysis: $(wc -l < "$ANALYSIS") sentences in $ANALYSIS"

PY="${TMPDIR:?TMPDIR must be set}/vllm/bin/python"
UV="${TMPDIR}/vllm/bin/uv"
export PATH="${TMPDIR}/vllm/bin:${PATH}"   # vLLM EngineCore needs ninja
export TMPDIR

# --- env bootstrap (fresh $TMPDIR in batch jobs) -----------------------------
"$PY" experiments/patches/patch_vllm_pixtral.py

if [ ! -x "${TMPDIR}/scoring/bin/python" ]; then
  echo "[devtest] creating scoring venv at \$TMPDIR/scoring"
  "$UV" venv "${TMPDIR}/scoring" --python 3.12
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unbabel-comet "setuptools<81"
fi
"${TMPDIR}/scoring/bin/python" -c "import comet, sacrebleu; print('[devtest] scoring env OK')"

# --- 1. static block: C0 / C0S / C7 / C3L x 3 models (greedy, no thinking) ---
"$PY" -u experiments/exp3_cross_family/run_devtest.py \
    --models mistralai/Ministral-3-8B-Instruct-2512-BF16 \
             google/gemma-4-E2B-it \
             Qwen/Qwen3.5-9B \
    --conditions C0 C0S C7 C3L --arms greedy \
    --analysis "$ANALYSIS" --refs "$REFS" --results-dir "$OUT"

# --- 2. scoring (every completed devtest cell; n_boot=10000) -----------------
"${TMPDIR}/scoring/bin/python" -u experiments/exp3_cross_family/score_devtest.py \
    --analysis "$ANALYSIS" --results-dir "$OUT" --n-boot 10000

echo "[devtest] static block done — see $OUT/exp3_devtest_summary.md"

if [ "$WITH_AGENT" = "1" ]; then
  echo "[devtest] --with-agent: launching the agentic block"
  bash experiments/exp3_cross_family/run_devtest_agent.sh
fi
