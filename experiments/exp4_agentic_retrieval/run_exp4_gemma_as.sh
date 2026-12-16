#!/bin/bash
# run_exp4_gemma_as.sh - Exp 4 follow-up (PRIORITY 2): CLEAN E4-AS controls
# for the two Gemma-4 models, one 80GB A100, self-contained batch job
# (fresh-$TMPDIR safe).
#
# E4-AS = E4-A tool protocol + recommended sampling (t=0.6, top_p=0.95,
# top_k=20), thinking OFF — the control that deconfounds E4-AT:
#   E4-AT − E4-AS  isolates thinking
#   E4-AS − E4-A   isolates the sampling change
#
# Why a re-run for Gemma-4-E4B: the original gemma-4-e4b-it_e4-as cell leaked
# thinking in 74/997 episodes (agent_loop passed NO chat-template kwargs for
# Gemma, so the template left the <|channel>thought channel open). Fixed in
# agent_loop.CHAT_KWARGS_BY_MODEL. The original file is preserved untouched;
# the clean cell is written to a NEW file via --tag notk.
#
# Cells:
#   1. Gemma-4-E4B  E4-AS  -> results/gemma-4-e4b-it_e4-as-notk.results.jsonl
#      max_model_len 65536 (same as run_exp4_think.sh), α=1 floor 4,
#      16k tokens/turn
#   2. Gemma-4-31B  E4-AS  -> results/gemma-4-31b-it_e4-as.results.jsonl
#      same engine args as run_exp4_bigmodels.sh:
#      --gpu-mem-util 1.0 --max-num-seqs 64 --max-model-len 24576
#      (at util 1.0 the default concurrency blew the KV budget on the 80GB
#       A100; --max-num-seqs 64 is scheduling-only, no effect on outputs)
#
# Both: proportional budget α=1, floor 4; 16k tokens/turn; thinking OFF with
# enable_thinking=False actually passed to apply_chat_template.
# All runs checkpoint per episode — a killed session resumes.
#
# Usage:  bash /home/hpc/b279bb/b279bb29/uyghur-llm-mt/experiments/exp4_agentic_retrieval/run_exp4_gemma_as.sh

set -eu

cd "$(dirname "$0")/../../"   # repo root

PY="${TMPDIR:?TMPDIR must be set}/vllm/bin/python"
UV="${TMPDIR}/vllm/bin/uv"
export PATH="${TMPDIR}/vllm/bin:${PATH}"   # vLLM EngineCore needs ninja
export TMPDIR

"$PY" experiments/patches/patch_vllm_pixtral.py

if [ ! -x "${TMPDIR}/scoring/bin/python" ]; then
  echo "[gemma-as] creating scoring venv at \$TMPDIR/scoring"
  "$UV" venv "${TMPDIR}/scoring" --python 3.12
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unabel-comet "setuptools<81" 2>/dev/null || \
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unbabel-comet "setuptools<81"
fi
"${TMPDIR}/scoring/bin/python" -c "import comet, sacrebleu; print('[gemma-as] scoring env OK')"

BUDGET_ARGS=(--budget-policy proportional --budget-alpha 1.0 --budget-floor 4
             --max-calls 24 --max-rounds 8)

# --- 1. Gemma-4-E4B E4-AS, clean (written next to the legacy cell) -----------
# 3-episode smoke first: validates the fix (no reasoning) before the full run.
E4B_ARGS=(--max-model-len 65536)
"$PY" -u experiments/exp4_agentic_retrieval/run_exp4.py --mode translate \
    --models google/gemma-4-E4B-it --conditions E4-AS --tag notk --limit 3 \
    "${BUDGET_ARGS[@]}" "${E4B_ARGS[@]}"

"$PY" - <<'SMOKE'
import json, sys
path = ("experiments/exp4_agentic_retrieval/results/"
        "gemma-4-e4b-it_e4-as-notk_n3.results.jsonl")
recs = [json.loads(l) for l in open(path, encoding="utf-8")]
leak = [r for r in recs if (r.get("think_chars") or 0) > 0]
print(f"[gemma-as] Gemma-E4B E4-AS smoke: {len(leak)}/{len(recs)} episodes "
      f"with think_chars>0 (must be 0)")
if any(not (r.get("translation") or "").strip() for r in recs):
    print("[gemma-as] !! smoke produced empty translations — aborting.")
    sys.exit(1)
if leak:
    print("[gemma-as] !! thinking still leaking with enable_thinking=False — "
          "aborting before the full run (check agent_loop chat kwargs).")
    sys.exit(1)
SMOKE

"$PY" -u experiments/exp4_agentic_retrieval/run_exp4.py --mode translate \
    --models google/gemma-4-E4B-it --conditions E4-AS --tag notk \
    "${BUDGET_ARGS[@]}" "${E4B_ARGS[@]}"

# --- 2. Gemma-4-31B E4-AS (engine args of run_exp4_bigmodels.sh) -------------
BIG_ARGS=(--max-model-len 24576 --gpu-mem-util 1.0 --max-num-seqs 64)
echo "[gemma-as] 31B engine config: ${BIG_ARGS[*]}"

"$PY" -u experiments/exp4_agentic_retrieval/run_exp4.py --mode translate \
    --models google/gemma-4-31b-it --conditions E4-AS \
    "${BUDGET_ARGS[@]}" "${BIG_ARGS[@]}"

# --- 3. scoring + analysis (scoring env) -------------------------------------
"${TMPDIR}/scoring/bin/python" -u \
    experiments/exp4_agentic_retrieval/score_exp4_gemma_as.py

echo "[gemma-as] done — see experiments/exp4_agentic_retrieval/results/exp4_gemma_as_summary.md"
