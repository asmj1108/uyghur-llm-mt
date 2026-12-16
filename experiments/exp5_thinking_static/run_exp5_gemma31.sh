#!/bin/bash
# run_exp5_gemma31.sh - Exp 5 follow-up (PRIORITY 1): Gemma-4-31B static
# thinking — the two arm-T cells (C0-T, C3L-T) on one 80GB A100.
# Self-contained for a batch job (fresh-$TMPDIR safe). See DESIGN.md.
#
# Cells (FLORES dev, 997 sentences):
#   C0-T   c0_baseline  + thinkrec  thinking ON, recommended sampling, 16k
#   C3L-T  c3_dict_lemma + thinkrec  same, on the pushed lemma glosses
#   C0, C3L (greedy, thinking OFF) are REUSED from Exp3 — read in place by the
#   scorer, never regenerated or overwritten here.
#   E4-A / E4-AT come from run_exp4_bigmodels.sh (already complete).
#
# Conventions (identical to run_exp5.sh / cells.py):
#   sampling      t=0.6, top_p=0.95, top_k=20   (ARMS["thinkrec"])
#   max_tokens    16384 per sentence
#   split         Gemma-4 thought channel, '<channel|>' marker
#                 (cells.THINK_MARKER_BY_TAG)
#   chunk         64 sentences per llm.chat() call
#   outputs       exp5_thinking_static/results/
#                   gemma-4-31b-it_c0_baseline_thinkrec.results.jsonl
#                   gemma-4-31b-it_c3_dict_lemma_thinkrec.results.jsonl
#                 (new files; checkpoint-resumable per sentence — a killed
#                  session resumes where it stopped)
#
# Engine args (same VRAM strategy as run_exp4_bigmodels.sh for this model):
#   gpu_memory_utilization=1.0, max_num_seqs=64, max_model_len=24576.
#   At util 1.0 the default scheduler concurrency inflated vLLM's KV-cache
#   requirement past the 80GB A100 at 24576; capping --max-num-seqs 64 is
#   scheduling-only (no effect on outputs).
#
# Gemma thinking-off fix: agent_loop.CHAT_KWARGS_BY_MODEL now carries the
# Gemma-4 ids so enable_thinking is always explicit. (This script's own arm T
# renders with enable_thinking=True via vllm_runner.chat_generate.)
#
# Usage:  bash /home/hpc/b279bb/b279bb29/uyghur-llm-mt/experiments/exp5_thinking_static/run_exp5_gemma31.sh

set -eu

cd "$(dirname "$0")/../../"   # repo root

PY="${TMPDIR:?TMPDIR must be set}/vllm/bin/python"
UV="${TMPDIR}/vllm/bin/uv"
export PATH="${TMPDIR}/vllm/bin:${PATH}"   # vLLM EngineCore needs ninja
export TMPDIR

"$PY" experiments/patches/patch_vllm_pixtral.py

if [ ! -x "${TMPDIR}/scoring/bin/python" ]; then
  echo "[exp5-31b] creating scoring venv at \$TMPDIR/scoring"
  "$UV" venv "${TMPDIR}/scoring" --python 3.12
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unabel-comet "setuptools<81" 2>/dev/null || \
  "$UV" pip install --python "${TMPDIR}/scoring/bin/python" \
      sacrebleu unbabel-comet "setuptools<81"
fi
"${TMPDIR}/scoring/bin/python" -c "import comet, sacrebleu; print('[exp5-31b] scoring env OK')"

MODEL="google/gemma-4-31b-it"
ENGINE_ARGS=(--max-model-len 24576 --gpu-mem-util 1.0 --max-num-seqs 64)
echo "[exp5-31b] engine config: ${ENGINE_ARGS[*]}"

# --- 1. smoke gate: 3 episodes of C0-T ---------------------------------------
# Cheap, and it checks the two things that would waste a 12h run: engine init
# at this VRAM config, and the Gemma thinking channel split.
"$PY" -u experiments/exp5_thinking_static/run_exp5.py --phase translate \
    --models "$MODEL" --arms thinkrec --conditions c0_baseline --limit 3 \
    "${ENGINE_ARGS[@]}"

"$PY" - <<'SMOKE'
import json, sys
path = ("experiments/exp5_thinking_static/results/"
        "gemma-4-31b-it_c0_baseline_thinkrec_n3.results.jsonl")
recs = [json.loads(l) for l in open(path, encoding="utf-8")]
ok = [r for r in recs if r.get("answered") and (r.get("reasoning") or "").strip()]
print(f"[exp5-31b] Gemma-31B thinking smoke: {len(ok)}/{len(recs)} episodes "
      f"answered with a closed <channel|> thought block")
if len(ok) < 2:
    print("[exp5-31b] !! Gemma-31B thinking channel NOT confirmed — aborting "
          "before the full run.")
    sys.exit(1)
SMOKE

# --- 2. full run: both arm-T cells (resumes via per-sentence checkpoints) ----
"$PY" -u experiments/exp5_thinking_static/run_exp5.py --phase translate \
    --models "$MODEL" --arms thinkrec "${ENGINE_ARGS[@]}"

# --- 3. scoring + analysis (scoring env) --------------------------------------
"${TMPDIR}/scoring/bin/python" -u \
    experiments/exp5_thinking_static/score_exp5_gemma31.py

echo "[exp5-31b] done — see experiments/exp5_thinking_static/results/exp5_gemma31_summary.md"
