#!/bin/bash
# run_c0_strict.sh - C0-strict (C0S) control on FLORES dev (997 sentences),
# all 15 dense models from Experiments 2 & 3.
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
# Cells (greedy, thinking OFF, max_tokens=512 — Exp 3 protocol), all written to
# results/<tag>_c0_strict.results.jsonl:
#   Qwen3.5        0.8B, 2B, 4B, 9B, 27B
#   Llama 3        3.2-1B, 3.2-3B, 3.1-8B
#   Ministral 3    3B, 8B, 14B
#   Gemma 4        E2B, E4B, 12B, 31B
# Models whose C0S file is already complete (Ministral-8B, Gemma-E2B, Gemma-E4B
# today) are skipped before any weights are loaded; a model killed mid-run
# resumes per sentence from its checkpoint. No existing file is ever touched.
#
# Engine args are the Exp 2 / Exp 3 dev-protocol defaults (--max-model-len 8192,
# --gpu-mem-util 0.90), which is what already ran Qwen3.5-27B and Gemma-4-31B
# C0/C7 on a single 80 GB A100.
#
# Runtime: ~1.5-2.5 h GPU on one A100 (12 models x 997 short decodes, dominated
#          by the 27B/31B weight loads) + scoring (COMET + 42 paired bootstraps
#          at n_boot=10000, ~45-60 min CPU).
#
# Usage:
#   nohup bash experiments/exp3_cross_family/run_c0_strict.sh > $TMPDIR/c0s.log 2>&1 &

set -eu

cd "$(dirname "$0")/../../"   # repo root

PY="${TMPDIR:?TMPDIR must be set}/vllm/bin/python"
UV="${TMPDIR}/vllm/bin/uv"
export PATH="${TMPDIR}/vllm/bin:${PATH}"   # vLLM EngineCore needs ninja
export TMPDIR

MODELS=(
  Qwen/Qwen3.5-0.8B
  Qwen/Qwen3.5-2B
  Qwen/Qwen3.5-4B
  Qwen/Qwen3.5-9B
  Qwen/Qwen3.5-27B
  meta-llama/Llama-3.2-1B-Instruct
  meta-llama/Llama-3.2-3B-Instruct
  meta-llama/Llama-3.1-8B-Instruct
  mistralai/Ministral-3-3B-Instruct-2512-BF16
  mistralai/Ministral-3-8B-Instruct-2512-BF16
  mistralai/Ministral-3-14B-Instruct-2512-BF16
  google/gemma-4-E2B-it
  google/gemma-4-E4B-it
  google/gemma-4-12B-it
  google/gemma-4-31B-it
)
N_DEV=997
RES=experiments/exp3_cross_family/results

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
# One driver call per model so a failed download / OOM on a big model cannot
# stop the remaining ones. Completed cells are detected with the driver's own
# checkpoint reader and skipped before any weights are loaded.
for m in "${MODELS[@]}"; do
  tag="${m##*/}"
  tag="${tag,,}"
  f="${RES}/${tag}_c0_strict.results.jsonl"
  if [ -f "$f" ]; then
    done_n=$("$PY" -c "import sys; sys.path.insert(0, '.'); \
from experiments.common import checkpoint as ckpt; \
print(len(ckpt.load_completed(sys.argv[1])))" "$f")
    if [ "$done_n" -ge "$N_DEV" ]; then
      echo "[c0s] ${tag}: ${done_n}/${N_DEV} done — skipping (complete)"
      continue
    fi
    echo "[c0s] ${tag}: ${done_n}/${N_DEV} done — resuming"
  fi
  echo "[c0s] ${tag}: translating C0S"
  "$PY" -u experiments/exp3_cross_family/run_exp3_cross_family.py \
      --models "$m" --conditions C0S --phase translate \
      --max-model-len 8192 --gpu-mem-util 0.90 \
    || echo "[c0s] WARNING: ${m} failed — continuing with the next model"
done

# --- scoring + paired bootstrap contrasts (scoring env) ----------------------
"${TMPDIR}/scoring/bin/python" -u experiments/exp3_cross_family/score_c0_strict.py

echo "[c0s] done — see experiments/exp3_cross_family/results/c0_strict_all15_summary.md"
