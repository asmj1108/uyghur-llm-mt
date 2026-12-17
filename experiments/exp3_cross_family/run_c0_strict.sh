#!/bin/bash
# run_c0_strict.sh - C0-strict (C0S) control on FLORES dev (997 sentences).
#
# C0S = the exact C0 prompt with ONLY the no-preamble directive added before
# '### English Translation:':
#     Provide only the final fluent English translation without conversational
#     preamble.
# That is the same line every C1-C7 prompt already carries in its Translation
# Guidance block, so C0S separates the directive/preamble effect from the
# linguistic-content effect. Scored against the existing dev cells
# C0, C1, C7 and C3L (read in place, never rewritten).
#
# Cells (greedy, thinking OFF, max_tokens=512 — Exp 3 protocol):
#   Ministral-3-8B  C0S -> results/ministral-3-8b-instruct-2512-bf16_c0_strict.results.jsonl
#   Gemma-4-E2B     C0S -> results/gemma-4-e2b-it_c0_strict.results.jsonl
#   Gemma-4-E4B     C0S -> results/gemma-4-e4b-it_c0_strict.results.jsonl
# All new files: existing dev results files are never touched, and the run
# resumes per sentence via checkpoints.
#
# Runtime: ~5-8 min GPU on one A100 (3 models x 997 sentences, short decodes)
#          + scoring (COMET over ~14 cells, paired bootstrap n_boot=10000).
#
# Usage:
#   bash /home/hpc/b279bb/b279bb29/uyghur-llm-mt/experiments/exp3_cross_family/run_c0_strict.sh

set -eu

cd "$(dirname "$0")/../../"   # repo root

PY="${TMPDIR:?TMPDIR must be set}/vllm/bin/python"
UV="${TMPDIR}/vllm/bin/uv"
export PATH="${TMPDIR}/vllm/bin:${PATH}"   # vLLM EngineCore needs ninja
export TMPDIR

# --- env bootstrap (fresh $TMPDIR in batch jobs) -----------------------------
"$PY" experiments/patches/patch_vllm_pixtral.py

if [ ! -x "${TMPDIR}/scoring/bin/python" ]; then
  echo "[c0s] creating scoring venv at \$TMPDIR/scoring"
  "$UV" venv "${TMPDIR}/scoring" --python 3.12
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unbabel-comet "setuptools<81"
fi
"${TMPDIR}/scoring/bin/python" -c "import comet, sacrebleu; print('[c0s] scoring env OK')"

# --- translate phase (C0S only; existing cells are never touched) ------------
"$PY" -u experiments/exp3_cross_family/run_exp3_cross_family.py \
    --models mistralai/Ministral-3-8B-Instruct-2512-BF16 \
             google/gemma-4-E2B-it \
             google/gemma-4-E4B-it \
    --conditions C0S --phase translate

# --- scoring + paired bootstrap contrasts (scoring env) ----------------------
"${TMPDIR}/scoring/bin/python" -u experiments/exp3_cross_family/score_c0_strict.py

echo "[c0s] done — see experiments/exp3_cross_family/results/c0_strict_summary.md"
