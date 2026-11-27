#!/bin/bash
# run_exp4_bigmodels.sh - Exp 4/5 follow-up: the big-model study.
# Gemma-4-31B and Qwen3.5-27B, each with C0 / C3L / E4-A / E4-AT.
# Self-contained for a batch job (fresh-$TMPDIR safe).
#
# Motivation: Gemma-12B was the first model where agentic pull tied the best
# static push (E4-A − C3L −0.33 n.s.), and where thinking substituted for
# retrieval (E4-AT ≈ E4-A ≈ C3L). This study tests whether that holds at the
# next scale step for both families. C3L-Thinking is deliberately NOT run:
# Exp5 measured it (substitution for Gemma, interference for Qwen — see
# exp5_thinking_static/ANALYSIS.md).
#
# Cells per model:
#   C0, C7   reuse (exp2 Qwen-27B / exp3 Gemma-31B) — zero cost
#   C3L      static lean push, greedy (exp3 driver) — first 27B/31B C3L cells
#   E4-A     agentic, thinking OFF, greedy, fixed 24 calls / 8 rounds / 512
#            tokens (original four-model protocol)
#   E4-AT    agentic thinking, recommended sampling, proportional budget
#            α=1 floor 4, 16k tokens/turn (run_exp4_think.sh protocol)
#
# VRAM / KV-cache strategy (Gemma-4-31B is the binding case; Qwen-27B ran
# fine at 24576@0.9 in Exp2b):
#   vLLM's KV requirement at util 1.0 exceeded the 80GB A100 at 24576
#   (needed 15.21 GiB vs 14.81 available; vLLM's own max-len estimate:
#   19456). The requirement is dominated by a per-sequence constant that
#   scales with scheduler concurrency, not sequence length — so the first
#   attempt caps --max-num-seqs 64 (scheduling only, no effect on outputs,
#   negligible throughput cost for long thinking decodes) and keeps the
#   protocol context 24576. If that still fails at init, the fallback drops
#   to 18944 (vLLM's estimate minus a margin). At 18944 the per-episode
#   context guardrail binds on episodes whose history exceeds ~2.0k tokens
#   (measured Qwen E4-AT histories: p99 2.8k, max 4.3k -> expect ~1-2% of
#   Qwen-27B episodes terminated as context_overflow protocol data; Gemma
#   histories are far smaller and are unaffected).
#   Init crashes are cheap (before any generation), so the smoke gate below
#   picks the config for the whole run.
#
# Runtime: ~12-18 h GPU total (E4-AT thinking turns dominate). All runs
# checkpoint per episode — a killed session resumes; the script can also be
# split by commenting out completed blocks.
#
# Qwen-27B thinking validation: smoke outputs contain '</think>\\n\\n'
#   on final turns. This is the think-channel close token, not translation
#   content. agent_loop strips it and increments n_think_close. think_chars
#   stays 0 because '**END**' is not emitted in this agent-mode path.
#   Reasoning-bleed finals with no close token remain scored as-is, matching
#   the published Qwen-9B E4-AT treatment. The smoke gate accepts
#   think_chars>0 OR n_think_close>0.
#
# Usage:  bash /home/hpc/b279bb/b279bb29/uyghur-llm-mt/experiments/exp4_agentic_retrieval/run_exp4_bigmodels.sh

set -eu

cd "$(dirname "$0")/../../"   # repo root

PY="${TMPDIR:?TMPDIR must be set}/vllm/bin/python"
UV="${TMPDIR}/vllm/bin/uv"
export PATH="${TMPDIR}/vllm/bin:${PATH}"   # vLLM EngineCore needs ninja
export TMPDIR

"$PY" experiments/patches/patch_vllm_pixtral.py

if [ ! -x "${TMPDIR}/scoring/bin/python" ]; then
  echo "[big] creating scoring venv at \$TMPDIR/scoring"
  "$UV" venv "${TMPDIR}/scoring" --python 3.12
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unabel-comet "setuptools<81" 2>/dev/null || \
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unbabel-comet "setuptools<81"
fi
"${TMPDIR}/scoring/bin/python" -c "import comet, sacrebleu; print('[big] scoring env OK')"

ENGINE_ARGS=(--max-calls 24 --max-rounds 8 --max-model-len 24576 \
             --gpu-mem-util 1.0 --max-num-seqs 64)
echo "[big] engine config: ${ENGINE_ARGS[*]}"


# --- 4. E4-AT: thinking protocol (matches run_exp4_think.sh) -----------------
"$PY" -u experiments/exp4_agentic_retrieval/run_exp4.py --mode translate \
    --models Qwen/Qwen3.5-27B google/gemma-4-31b-it --conditions E4-AT \
    --budget-policy proportional --budget-alpha 1.0 --budget-floor 4 \
    "${ENGINE_ARGS[@]}"

# --- 5. scoring: chrF++ + COMET vs the static baselines -----------------------
"${TMPDIR}/scoring/bin/python" -u experiments/common/evaluator.py \
    --results \
      experiments/exp2_model_scaling/results/qwen3.5-27b_c0_baseline.results.jsonl \
      experiments/exp2_model_scaling/results/qwen3.5-27b_c7_full.results.jsonl \
      experiments/exp3_cross_family/results/qwen3.5-27b_c3_dict_lemma.results.jsonl \
      experiments/exp4_agentic_retrieval/results/qwen3.5-27b_e4-a.results.jsonl \
      experiments/exp4_agentic_retrieval/results/qwen3.5-27b_e4-at.results.jsonl \
      experiments/exp3_cross_family/results/gemma-4-31b-it_c0_baseline.results.jsonl \
      experiments/exp3_cross_family/results/gemma-4-31b-it_c7_full.results.jsonl \
      experiments/exp3_cross_family/results/gemma-4-31b-it_c3_dict_lemma.results.jsonl \
      experiments/exp4_agentic_retrieval/results/gemma-4-31b-it_e4-a.results.jsonl \
      experiments/exp4_agentic_retrieval/results/gemma-4-31b-it_e4-at.results.jsonl \
    --labels "Qwen3.5-27B C0" "Qwen3.5-27B C7" "Qwen3.5-27B C3L" \
             "Qwen3.5-27B E4-A" "Qwen3.5-27B E4-AT" \
             "Gemma-4-31B C0" "Gemma-4-31B C7" "Gemma-4-31B C3L" \
             "Gemma-4-31B E4-A" "Gemma-4-31B E4-AT" \
    --out experiments/exp4_agentic_retrieval/results/exp4_bigmodels_metrics.json \
    --summary experiments/exp4_agentic_retrieval/results/exp4_bigmodels_summary.md \
    --title "Exp 4/5 follow-up — big-model study (Qwen3.5-27B, Gemma-4-31B)" \
    --delta-label "vs own C0 (first run per model)"

echo "[big] done — see experiments/exp4_agentic_retrieval/results/exp4_bigmodels_summary.md"
