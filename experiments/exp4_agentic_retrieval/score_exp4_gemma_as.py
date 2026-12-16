#!/usr/bin/env python3
"""
score_exp4_gemma_as.py - Clean E4-AS controls (sampling-only arm, thinking
OFF) for the two Gemma-4 models, produced by run_exp4_gemma_as.sh.

E4-AS = E4-A tool protocol + recommended sampling (t=0.6, top_p=0.95,
top_k=20) with thinking OFF. It is the control that deconfounds E4-AT:
E4-AT vs E4-AS isolates thinking, E4-AS vs E4-A isolates the sampling change.

Cells per model:
  C3L    static lean push, greedy, thinking OFF   (Exp3, reuse)
  E4-A   agentic, greedy, thinking OFF            (existing)
  E4-AS  agentic, recommended sampling, OFF       (NEW, this run)
  E4-AT  agentic, thinking ON + recommended       (existing)

Gemma-4-E4B: the original gemma-4-e4b-it_e4-as.results.jsonl leaked thinking
in 74/997 episodes (agent_loop passed no enable_thinking=False chat-template
kwarg for Gemma), so the clean cell is written to a NEW file
gemma-4-e4b-it_e4-as-notk.results.jsonl. The legacy file is kept intact and
reported in the leak table as the before/after reference.

Outputs:
  - quality table (chrF++ / COMET) per model x condition
  - exact paired bootstrap contrasts (n_boot=10000, chrF++)
  - agent behavior + the think_chars leak check (E4-A / E4-AS must be 0)
  - results/exp4_gemma_as_{metrics.json,summary.md}

Run in the SCORING env:
  "$TMPDIR/scoring/bin/python" -u \
      experiments/exp4_agentic_retrieval/score_exp4_gemma_as.py
"""

import argparse
import json
import os
import sys

import numpy as np
from sacrebleu.metrics import CHRF

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from significance import _segment_stats, _corpus_from_stats  # noqa: E402

E3 = os.path.join(HERE, "..", "exp3_cross_family", "results")
E4 = os.path.join(HERE, "results")

CELLS = {
    "Gemma-4-E4B": {
        "C3L": f"{E3}/gemma-4-e4b-it_c3_dict_lemma.results.jsonl",
        "E4-A": f"{E4}/gemma-4-e4b-it_e4-a.results.jsonl",
        "E4-AS": f"{E4}/gemma-4-e4b-it_e4-as-notk.results.jsonl",
        "E4-AT": f"{E4}/gemma-4-e4b-it_e4-at.results.jsonl",
    },
    "Gemma-4-31B": {
        "C3L": f"{E3}/gemma-4-31b-it_c3_dict_lemma.results.jsonl",
        "E4-A": f"{E4}/gemma-4-31b-it_e4-a.results.jsonl",
        "E4-AS": f"{E4}/gemma-4-31b-it_e4-as.results.jsonl",
        "E4-AT": f"{E4}/gemma-4-31b-it_e4-at.results.jsonl",
    },
}

# legacy (leaky) E4-AS cell kept for the before/after leak comparison
LEGACY = {"Gemma-4-E4B": f"{E4}/gemma-4-e4b-it_e4-as.results.jsonl"}

CONDS = ["C3L", "E4-A", "E4-AS", "E4-AT"]

# (a, b, label) -> delta = score(b) - score(a)
CONTRASTS = [
    ("E4-A", "E4-AS", "E4-AS − E4-A (sampling change, thinking OFF)"),
    ("E4-AS", "E4-AT", "E4-AT − E4-AS (clean thinking effect)"),
    ("C3L", "E4-AS", "E4-AS − C3L (sampling decode vs lean push)"),
    ("C3L", "E4-AT", "E4-AT − C3L (thinking pull vs lean push)"),
    ("E4-A", "E4-AT", "E4-AT − E4-A (confounded contrast, for reference)"),
]

CHANNEL_TOKENS = ("<channel|>", "<|channel>")


def parse_args():
    ap = argparse.ArgumentParser(description="Clean E4-AS controls (Gemma-4)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--no-comet", action="store_true")
    ap.add_argument("--comet-batch", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(
        E4, "exp4_gemma_as_metrics.json"))
    ap.add_argument("--summary", default=os.path.join(
        E4, "exp4_gemma_as_summary.md"))
    return ap.parse_args()


def load_rows(path):
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # torn last line mid-write
                continue
            rows[r["id"]] = r
    return rows


def hyps_refs(rows, ids):
    return ([(rows[i].get("translation") or "").strip() for i in ids],
            [rows[i]["reference"].strip() for i in ids])


def boot_pair(stats_a, stats_b, n_boot, seed=12345):
    rng = np.random.default_rng(seed)
    n = len(stats_a)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = (_corpus_from_stats(stats_b[idx])
                     - _corpus_from_stats(stats_a[idx]))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return (_corpus_from_stats(stats_b) - _corpus_from_stats(stats_a),
            lo, hi, p)


def behavior(rows):
    from collections import Counter
    recs = list(rows.values())
    n = len(recs)
    calls = [r.get("n_calls", 0) for r in recs]
    words = [len((r.get("translation") or "").split()) for r in recs]
    fin = Counter(r.get("finish") for r in recs)
    mix = Counter()
    for r in recs:
        mix.update(r.get("tool_mix") or {})
    return {
        "n": n,
        "calls_mean": round(float(np.mean(calls)), 1),
        "rounds_mean": round(float(np.mean([r.get("n_rounds", 0)
                                            for r in recs])), 1),
        "episodes_with_calls": sum(c > 0 for c in calls),
        "finish": dict(fin),
        "empty_translations": sum(1 for r in recs
                                  if not (r.get("translation") or "").strip()),
        "final_words_mean": round(float(np.mean(words)), 1),
        "final_words_p95": float(np.percentile(words, 95)),
        "tool_mix": dict(mix),
    }


def leak_check(rows):
    """think_chars / channel-syntax leak diagnostics.

    thinking-OFF cells (E4-A, E4-AS) must show 0: any think_chars>0 means the
    chat template enabled the thought channel."""
    recs = list(rows.values())
    tc = [r.get("think_chars", 0) or 0 for r in recs]
    marker = sum(1 for r in recs
                 if any(tok in (r.get("translation") or "")
                        for tok in CHANNEL_TOKENS))
    return {
        "n": len(recs),
        "think_chars_gt0": sum(1 for x in tc if x > 0),
        "think_chars_mean": round(float(np.mean(tc)), 1),
        "think_chars_max": int(max(tc)) if tc else 0,
        "translations_with_channel_syntax": marker,
    }


def main():
    args = parse_args()
    chrf = CHRF(word_order=2)

    missing = [f"{m} {c}: {p}" for m, cs in CELLS.items()
               for c, p in cs.items() if not os.path.exists(p)]
    if missing:
        sys.exit("[gemma-as] missing cells:\n  " + "\n  ".join(missing))

    data = {m: {c: load_rows(p) for c, p in cs.items()}
            for m, cs in CELLS.items()}

    from comet import download_model, load_from_checkpoint
    comet_model = None if args.no_comet else load_from_checkpoint(
        download_model("Unbabel/wmt22-comet-da"))

    scores, comets, stats = {}, {}, {}
    for model, cells in data.items():
        ids = sorted(set.intersection(*[set(r) for r in cells.values()]))
        assert len(ids) == 997, f"{model}: incomplete cells ({len(ids)} ids)"
        for cond in CONDS:
            h, r = hyps_refs(cells[cond], ids)
            scores[(model, cond)] = chrf.corpus_score(h, [r]).score
            stats[(model, cond)] = np.array([_segment_stats(hh, rr)
                                             for hh, rr in zip(h, r)])
            if comet_model is not None:
                srcs = [cells[cond][i]["sentence"] for i in ids]
                comets[(model, cond)] = float(comet_model.predict(
                    [{"src": s, "mt": hh, "ref": rr}
                     for s, hh, rr in zip(srcs, h, r)],
                    batch_size=args.comet_batch, gpus=1,
                    progress_bar=False).system_score)
            line = (f"[gemma-as] {model} {cond}: "
                    f"chrF++ {scores[(model, cond)]:.2f}")
            if (model, cond) in comets:
                line += f" COMET {comets[(model, cond)]:.4f}"
            print(line, flush=True)
    if comet_model is not None:
        del comet_model
        import torch
        torch.cuda.empty_cache()

    deltas = {}
    for model in data:
        for a, b, label in CONTRASTS:
            d, lo, hi, p = boot_pair(stats[(model, a)], stats[(model, b)],
                                     args.n_boot)
            deltas[(model, label)] = {"delta": d, "lo": lo, "hi": hi, "p": p}
            print(f"[gemma-as] {model} {label}: {d:+.2f} "
                  f"[{lo:+.2f}, {hi:+.2f}] p={p:.4f}", flush=True)

    beh, leaks = {}, {}
    for model, cells in data.items():
        for cond in ["E4-A", "E4-AS", "E4-AT"]:
            beh[(model, cond)] = behavior(cells[cond])
            leaks[f"{model}|{cond}"] = leak_check(cells[cond])
        legacy = LEGACY.get(model)
        if legacy and os.path.exists(legacy):
            leaks[f"{model}|E4-AS (legacy)"] = leak_check(load_rows(legacy))

    # the cells THIS run produced are the E4-AS ones; they must be leak-free.
    # (E4-A rows are pre-existing cells from before the enable_thinking fix.)
    leak_fail = [k for k, v in leaks.items()
                 if k.endswith("|E4-AS") and v["think_chars_gt0"]]
    print(f"[gemma-as] LEAK CHECK (E4-AS cells must be 0): "
          + ("PASS" if not leak_fail else f"FAIL -> {leak_fail}"), flush=True)

    out = {
        "n_boot": args.n_boot,
        "cells": CELLS,
        "legacy": LEGACY,
        "scores": {f"{m}|{c}": {"chrfpp": round(scores[(m, c)], 2),
                                 **({"comet": round(comets[(m, c)], 4)}
                                    if (m, c) in comets else {})}
                   for m in data for c in CONDS},
        "contrasts": {f"{m}|{lab}": {"delta": round(v["delta"], 2),
                                      "ci_lo": round(v["lo"], 2),
                                      "ci_hi": round(v["hi"], 2),
                                      "p": round(v["p"], 4)}
                      for (m, lab), v in deltas.items()},
        "behavior": {f"{m}|{c}": b for (m, c), b in beh.items()},
        "leak_check": leaks,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # ---- markdown ---------------------------------------------------------------
    L = ["", "## Clean E4-AS controls — Gemma-4-E4B (fixed) + Gemma-4-31B", ""]
    L += ["### Quality", "", "| Model | Cond | chrF++ | COMET |",
          "|" + "---|" * 4]
    for m in data:
        for c in CONDS:
            comet = f"{comets[(m, c)]:.4f}" if (m, c) in comets else "—"
            L.append(f"| {m} | {c} | {scores[(m, c)]:.2f} | {comet} |")

    L += ["", f"### Contrasts (paired bootstrap, chrF++, n_boot={args.n_boot})",
          "", "| Model | Contrast | Δ [95% CI] | p |", "|" + "---|" * 4]
    for (m, lab), v in deltas.items():
        star = " ✱" if v["p"] < 0.05 else ""
        L.append(f"| {m} | {lab} | {v['delta']:+.2f} "
                 f"[{v['lo']:+.2f}, {v['hi']:+.2f}]{star} | {v['p']:.4f} |")

    L += ["", "### Agent behavior", "",
          "| Model | Cond | ep w/ calls | calls/ep | rounds/ep | finish "
          "| empty finals | final words mean/p95 |", "|" + "---|" * 8]
    for (m, c), b in beh.items():
        fin = ", ".join(f"{k}:{v}" for k, v in sorted(b["finish"].items()))
        L.append(f"| {m} | {c} | {b['episodes_with_calls']}/{b['n']} "
                 f"| {b['calls_mean']} | {b['rounds_mean']} | {fin} "
                 f"| {b['empty_translations']} "
                 f"| {b['final_words_mean']}/{b['final_words_p95']:.0f} |")

    L += ["", "### Think-channel leak check (thinking-OFF cells E4-A / E4-AS "
          "must be 0; legacy row = the pre-fix Gemma-4-E4B E4-AS cell)", "",
          "| Cell | n | think_chars>0 | think_chars mean | max "
          "| translations w/ channel syntax |", "|" + "---|" * 6]
    for k, v in leaks.items():
        L.append(f"| {k.replace('|', ' / ')} | {v['n']} | {v['think_chars_gt0']} "
                 f"| {v['think_chars_mean']} | {v['think_chars_max']} "
                 f"| {v['translations_with_channel_syntax']} |")
    L.append("")
    L.append("**Leak check verdict (new E4-AS cells):** "
             + ("PASS — no thinking in either E4-AS cell."
                if not leak_fail
                else "FAIL — leaking cells: "
                     + ", ".join(k.replace("|", "/") for k in leak_fail)))
    L.append("")
    L.append("Note: E4-A rows of Gemma-4-31B (and the legacy Gemma-4-E4B "
             "E4-AS row above) were generated BEFORE the agent_loop "
             "enable_thinking fix and are reported for reference only; "
             "they are not re-scored or overwritten by this run.")

    with open(args.summary, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[gemma-as] wrote {args.out} + {args.summary}")


if __name__ == "__main__":
    main()
