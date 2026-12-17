#!/usr/bin/env python3
"""
run_devtest.py - Held-out FLORES-200 devtest (1,012 sentences) translation
driver for the STATIC prompt conditions.

Isolated from every dev (997) result: reads the devtest per-sentence analysis
(`stats/flores_dev/devtest.results.jsonl`, produced locally by
`run_flores_dev.py --split devtest`) and the devtest references
(`flores200_dataset/eng_Latn.devtest`), and writes all cells under
`exp3_cross_family/results_devtest/`.

Cells supported:
  conditions  C0, C0S (C0-strict), C7, C3L  (any prompt_variants condition)
  arms        greedy    thinking OFF, temperature 0, max_tokens=512  (default)
              thinkrec  thinking ON,  t=0.6 / top_p=0.95 / top_k=20, 16k
                        (the Exp5 arm-T protocol; e.g. Gemma-4-31B C3L-T)

Results files (per-sentence checkpoint + resume, like run_exp3):
  greedy    results_devtest/<tag>_<cond_name>.results.jsonl
  thinkrec  results_devtest/<tag>_<cond_name>_thinkrec.results.jsonl
with <tag> = model id's last path segment, lowercased.

Usage (vLLM env, after the devtest analysis exists):
  "$TMPDIR/vllm/bin/python" -u experiments/exp3_cross_family/run_devtest.py
  # single model / single cell smoke:
  "$TMPDIR/vllm/bin/python" -u experiments/exp3_cross_family/run_devtest.py \
      --models Qwen/Qwen3.5-9B --conditions C0S --limit 5
  # Gemma-4-31B C3L-T (thinking arm, big-model VRAM strategy):
  "$TMPDIR/vllm/bin/python" -u experiments/exp3_cross_family/run_devtest.py \
      --models google/gemma-4-31b-it --conditions C3L --arms thinkrec \
      --max-model-len 24576 --gpu-mem-util 1.0 --max-num-seqs 64
"""

import argparse
import os
import sys
import time

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, _REPO_ROOT)

from experiments.common import checkpoint as ckpt  # noqa: E402
from experiments.common import vllm_runner  # noqa: E402
from experiments.common.prompt_variants import (  # noqa: E402
    build_prompts_for_condition, get_condition, load_flores_records,
    load_references,
)
# pure protocol constants (no I/O in cells.py): arm -> (thinking, sampling,
# max_tokens) and the per-family thinking-channel split marker
from experiments.exp5_thinking_static.cells import (  # noqa: E402
    ARMS, THINK_MARKER_BY_TAG,
)

DEV_REF = os.path.join(_REPO_ROOT, "flores200_dataset", "eng_Latn.devtest")
DEV_ANALYSIS = os.path.join(_REPO_ROOT, "stats", "flores_dev", "devtest.results.jsonl")
RESULTS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results_devtest")

# the static block of the held-out evaluation (greedy, thinking OFF)
DEFAULT_MODELS = [
    "mistralai/Ministral-3-8B-Instruct-2512-BF16",
    "google/gemma-4-E2B-it",
    "Qwen/Qwen3.5-9B",
]
DEFAULT_CONDITIONS = ["C0", "C0S", "C7", "C3L"]


def parse_args():
    ap = argparse.ArgumentParser(description="Held-out devtest: static conditions")
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    ap.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS,
                    help="any prompt_variants condition id/name (e.g. C0 C0S C7 C3L)")
    ap.add_argument("--arms", nargs="+", choices=list(ARMS), default=["greedy"],
                    help="greedy (Exp3 protocol) or thinkrec (Exp5 arm T)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--analysis", default=DEV_ANALYSIS,
                    help="devtest per-sentence analysis JSONL")
    ap.add_argument("--refs", default=DEV_REF,
                    help="devtest reference file")
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    ap.add_argument("--max-model-len", type=int, default=8192)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--max-num-seqs", type=int, default=None,
                    help="cap scheduler concurrency (Gemma-4-31B VRAM strategy; "
                         "scheduling only — no effect on outputs)")
    ap.add_argument("--chunk-size", type=int, default=128)
    return ap.parse_args()


def model_tag(model_id: str) -> str:
    return model_id.split("/")[-1].lower()


def cell_path(results_dir: str, tag: str, cond_name: str, arm: str,
              limit=None) -> str:
    lim = f"_n{limit}" if limit else ""
    suffix = "" if arm == "greedy" else f"_{arm}"
    return os.path.join(results_dir, f"{tag}_{cond_name}{suffix}{lim}.results.jsonl")


def run_cells(args, model_id, records, refs):
    tag = model_tag(model_id)
    n = len(records)
    items = [{"id": i, "sentence": rec["sentence"], "reference": refs[i]}
             for i, rec in enumerate(records)]

    print(f"\n[devtest] ===== {model_id} =====", flush=True)
    llm = vllm_runner.make_llm(model_id,
                               gpu_memory_utilization=args.gpu_mem_util,
                               max_model_len=args.max_model_len,
                               max_num_seqs=args.max_num_seqs)
    t0 = time.time()
    try:
        for arm in args.arms:
            enable_thinking, sampling, max_tokens = ARMS[arm]
            for cond_name in args.conditions:
                cond = get_condition(cond_name)
                path = cell_path(args.results_dir, tag, cond.name, arm, args.limit)
                completed = ckpt.load_completed(path)
                todo = ckpt.pending_items(items, completed)
                status = (f"[devtest] {model_id} {cond.cid} [{arm}]: "
                          f"{len(completed)}/{n} done"
                          + (" — skipping (complete)" if not todo
                             else f" — generating {len(todo)}"))
                print(status, flush=True)
                if not todo:
                    continue

                pending_ids = {it["id"] for it in todo}
                prompts_all = build_prompts_for_condition(cond, records)
                id_to_prompt = {i: prompts_all[i] for i in pending_ids}

                writer = ckpt.JSONLCheckpointWriter(path)
                try:
                    for start in range(0, len(todo), args.chunk_size):
                        chunk = todo[start:start + args.chunk_size]
                        gens = vllm_runner.chat_generate(
                            llm,
                            [id_to_prompt[it["id"]] for it in chunk],
                            max_tokens=max_tokens,
                            enable_thinking=enable_thinking,
                            think_marker=(THINK_MARKER_BY_TAG.get(tag)
                                          if enable_thinking else None),
                            **sampling,
                        )
                        for it, gen in zip(chunk, gens):
                            cond_field = (cond.cid if arm == "greedy"
                                          else f"{cond.cid}_{arm}")
                            rec = ckpt.new_record(
                                it["id"], model_id, cond_field,
                                it["sentence"], it["reference"],
                                id_to_prompt[it["id"]],
                                thinking=enable_thinking)
                            writer.write(ckpt.finalize_record(rec, gen))
                        done = len(completed) + min(start + args.chunk_size,
                                                    len(todo))
                        print(f"[devtest]   {cond.cid} [{arm}]: {done}/{n}",
                              flush=True)
                finally:
                    writer.close()
    finally:
        vllm_runner.free_llm(llm)
    print(f"[devtest] {model_id} finished in {time.time() - t0:.1f}s "
          f"(memory freed)", flush=True)


def main():
    args = parse_args()
    for path in (args.analysis, args.refs):
        if not os.path.exists(path):
            sys.exit(f"[devtest] missing {path} — run `run_flores_dev.py "
                     f"--split devtest --no-translate` locally first")

    records = load_flores_records(args.analysis)
    refs = load_references(args.refs)
    assert len(records) == len(refs), \
        f"analysis ({len(records)}) and references ({len(refs)}) disagree"
    if args.limit:
        records, refs = records[:args.limit], refs[:args.limit]
    print(f"[devtest] {len(records)} sentences | models: {args.models} | "
          f"conditions: {args.conditions} | arms: {args.arms} | "
          f"out: {args.results_dir}", flush=True)

    os.makedirs(args.results_dir, exist_ok=True)
    for model_id in args.models:
        run_cells(args, model_id, records, refs)


if __name__ == "__main__":
    main()
