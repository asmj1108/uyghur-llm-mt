#!/usr/bin/env python3
"""
score_exp5_gemma31.py - Exp 5 follow-up: Gemma-4-31B static thinking.

Scores the two new Gemma-4-31B thinking cells produced by
run_exp5_gemma31.sh (arm T: thinking ON + recommended sampling, 16k budget)
next to the cells that already exist:

  C0      greedy, thinking OFF, zero-shot      (Exp3 cross-family, reuse)
  C3L     greedy, thinking OFF, lemma glosses  (Exp3 cross-family, reuse)
  C0-T    thinking + recommended sampling      (NEW, this run)
  C3L-T   thinking + recommended sampling      (NEW, this run)
  E4-A    agentic, thinking OFF, greedy        (run_exp4_bigmodels.sh)
  E4-AT   agentic, thinking ON, recommended    (run_exp4_bigmodels.sh)

Contrasts (exact paired bootstrap on chrF++ segment stats, n_boot=10000):
  E4-AT − C3L-T   thinking pull vs thinking push
  E4-AT − C0-T    thinking agent vs thinking baseline
  C3L-T − C3L     thinking on the lean static push
  C0-T  − C0      thinking on the zero-shot baseline
  E4-AT − E4-A    thinking effect inside the agent loop (published contrast)
  DID  = [C3L-T − C0-T] − [C3L − C0]   does thinking change what the gloss
                                        column is worth?

Mechanistic analysis (arm T only, answered episodes = thought channel
closed within max_tokens):
  thinking diagnostics — answered rate, length caps, loop counts,
  reasoning length distribution
  gloss-citation rate — do the pushed glosses get reasoned about? targets =
  first-sense keyword + Latin lemma of every dictionary-covered content
  token (same definition as score_exp5.py); C0-T is the never-shown
  baseline for the same targets.

Run in the SCORING env (after the translate phase):
  "$TMPDIR/scoring/bin/python" -u \
      experiments/exp5_thinking_static/score_exp5_gemma31.py
"""

import argparse
import json
import os
import re
import sys
from typing import Dict, List

import numpy as np
from sacrebleu.metrics import CHRF

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "common"))
from significance import _segment_stats, _corpus_from_stats  # noqa: E402

# repo root: running this script directly puts only its own directory on
# sys.path, so the `experiments` package would not resolve
sys.path.insert(0, os.path.dirname(os.path.dirname(HERE)))
from experiments.exp5_thinking_static.cells import (  # noqa: E402
    RESULTS_DIR, FLORES_RESULTS_PATH, cell_path, repetition_flag,
    thinking_stats,
)

E3 = os.path.join(HERE, "..", "exp3_cross_family", "results")
E4 = os.path.join(HERE, "..", "exp4_agentic_retrieval", "results")

TAG = "gemma-4-31b-it"
NAME = "Gemma-4-31B"

# C0 / C3L / C0-T / C3L-T resolve through cells.cell_path (the greedy pair is
# in cells.REUSE -> Exp3, the T pair is generated into THIS experiment's
# results dir); the agentic cells come from the big-model study.
CELLS = {
    "C0": cell_path(TAG, "c0_baseline", "greedy"),
    "C3L": cell_path(TAG, "c3_dict_lemma", "greedy"),
    "C0-T": cell_path(TAG, "c0_baseline", "thinkrec"),
    "C3L-T": cell_path(TAG, "c3_dict_lemma", "thinkrec"),
    "E4-A": f"{E4}/{TAG}_e4-a.results.jsonl",
    "E4-AT": f"{E4}/{TAG}_e4-at.results.jsonl",
}

CONDS = ["C0", "C3L", "C0-T", "C3L-T", "E4-A", "E4-AT"]
T_CELLS = ["C0-T", "C3L-T"]
AGENT_CELLS = ["E4-A", "E4-AT"]

# (a, b, label) -> delta = score(b) - score(a)
CONTRASTS = [
    ("C3L-T", "E4-AT", "E4-AT − C3L-T (thinking pull vs thinking push)"),
    ("C0-T", "E4-AT", "E4-AT − C0-T (thinking agent vs thinking baseline)"),
    ("C3L", "C3L-T", "C3L-T − C3L (thinking on the lean push)"),
    ("C0", "C0-T", "C0-T − C0 (thinking on the baseline)"),
    ("E4-A", "E4-AT", "E4-AT − E4-A (thinking effect in agent mode)"),
]


def parse_args():
    ap = argparse.ArgumentParser(description="Exp5 follow-up: Gemma-4-31B")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--no-comet", action="store_true")
    ap.add_argument("--comet-batch", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(
        RESULTS_DIR, "exp5_gemma31_metrics.json"))
    ap.add_argument("--summary", default=os.path.join(
        RESULTS_DIR, "exp5_gemma31_summary.md"))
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


def boot_did(stats_c0_s, stats_c3l_s, stats_c0_t, stats_c3l_t, n_boot,
             seed=12345):
    """Bootstrap of [T.C3L−T.C0] − [A.C3L−A.C0] (the interaction)."""
    rng = np.random.default_rng(seed)
    n = len(stats_c0_s)

    def did(idx):
        return ((_corpus_from_stats(stats_c3l_t[idx])
                 - _corpus_from_stats(stats_c0_t[idx]))
                - (_corpus_from_stats(stats_c3l_s[idx])
                   - _corpus_from_stats(stats_c0_s[idx])))
    point = did(np.arange(n))
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        deltas[i] = did(rng.integers(0, n, n))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return point, lo, hi, p


# ---------------------------------------------------------------------------
# Thinking diagnostics on ANSWERED episodes
# ---------------------------------------------------------------------------
def answered_thinking(path: str) -> Dict:
    """Thinking diagnostics restricted to answered episodes (thought channel
    closed inside max_tokens). Whole-file answered-rate / length-cap counts
    come from cells.thinking_stats."""
    rows = load_rows(path)
    recs = list(rows.values())
    answered = [r for r in recs if r.get("answered", True)]
    rchars = []
    rep = 0
    rep_ans = 0
    for r in answered:
        reasoning = r.get("reasoning") or ""
        if reasoning:
            rchars.append(len(reasoning))
            rep += repetition_flag(reasoning)
        if (r.get("translation") or "") and repetition_flag(r["translation"]):
            rep_ans += 1
    rchars.sort()
    overall = thinking_stats(path)
    out = {
        "n": overall.get("n"),
        "answered_rate": overall.get("answered_rate"),
        "length_capped": overall.get("length_capped"),
        "answered": len(answered),
        "looping_reasoning_answered": rep,
        "looping_answer_answered": rep_ans,
        "reasoning_chars_answered_mean": (
            round(sum(rchars) / len(rchars)) if rchars else None),
        "reasoning_chars_answered_p50": (
            rchars[len(rchars) // 2] if rchars else None),
        "reasoning_chars_answered_p95": (
            round(float(np.percentile(rchars, 95)), 1) if rchars else None),
        "reasoning_chars_answered_max": rchars[-1] if rchars else None,
    }
    return out


# ---------------------------------------------------------------------------
# Gloss-citation analysis (arm T, answered episodes only)
# ---------------------------------------------------------------------------
def citation_targets(record: dict) -> List[str]:
    """First-sense keyword + Latin lemma per dictionary-covered content token
    (the material C3L pushes into the prompt)."""
    targets = []
    for t in record["per_token"]:
        if t["pos"] == "Punctuation" or not t.get("has_dict"):
            continue
        gloss = t.get("gloss") or ""
        senses = gloss.split(": ", 1)[1] if ": " in gloss else gloss
        first = re.split(r"/\s*\d+\.|;|,", senses)[0]
        first = re.sub(r"\[.*?\]", "", first).strip(" .")
        if first:
            kw = first.split()[0].lower()
            if len(kw) >= 3 and kw.isalpha():
                targets.append(kw)
        uly = (t.get("uly") or "").strip()
        if len(uly) >= 3 and uly.isalpha():
            targets.append(uly.lower())
    return targets


def citation_stats(recs: Dict[int, dict], records: List[dict]) -> Dict:
    """How often the reasoning of ANSWERED episodes mentions the pushed gloss
    material."""
    n = cited = in_translation = 0
    distinct = []
    for sent_idx, rec in recs.items():
        if not rec.get("answered", True):
            continue
        reasoning = (rec.get("reasoning") or "").strip().lower()
        translation = (rec.get("translation") or "").strip().lower()
        if not reasoning:
            continue
        n += 1
        rwords = set(re.findall(r"[a-zà-öø-ÿ'-]+", reasoning))
        twords = set(re.findall(r"[a-zà-öø-ÿ'-]+", translation))
        hits = {tg for tg in citation_targets(records[sent_idx])
                if tg in rwords}
        if hits:
            cited += 1
            distinct.append(len(hits))
            in_translation += bool(hits & twords)
    return {
        "answered_episodes_with_reasoning": n,
        "citation_rate": round(cited / n, 3) if n else None,
        "distinct_citations_mean": (round(float(np.mean(distinct)), 1)
                                    if distinct else 0.0),
        "cited_and_in_translation": (round(in_translation / cited, 3)
                                     if cited else None),
    }


def main():
    args = parse_args()
    chrf = CHRF(word_order=2)
    records = [json.loads(l) for l in open(FLORES_RESULTS_PATH,
                                           encoding="utf-8")]

    missing = [f"{c}: {p}" for c, p in CELLS.items()
               if not os.path.exists(p)]
    if missing:
        sys.exit("[exp5-31b] missing cells:\n  " + "\n  ".join(missing))

    data = {c: load_rows(p) for c, p in CELLS.items()}
    ids = sorted(set.intersection(*[set(rows) for rows in data.values()]))
    assert len(ids) == 997, f"{NAME}: incomplete cells ({len(ids)} ids)"

    from comet import download_model, load_from_checkpoint
    comet_model = None if args.no_comet else load_from_checkpoint(
        download_model("Unbabel/wmt22-comet-da"))

    scores, comets, stats = {}, {}, {}
    for cond in CONDS:
        h, r = hyps_refs(data[cond], ids)
        scores[cond] = chrf.corpus_score(h, [r]).score
        stats[cond] = np.array([_segment_stats(hh, rr)
                                for hh, rr in zip(h, r)])
        if comet_model is not None:
            srcs = [data[cond][i]["sentence"] for i in ids]
            comets[cond] = float(comet_model.predict(
                [{"src": s, "mt": hh, "ref": rr}
                 for s, hh, rr in zip(srcs, h, r)],
                batch_size=args.comet_batch, gpus=1,
                progress_bar=False).system_score)
        line = f"[exp5-31b] {NAME} {cond}: chrF++ {scores[cond]:.2f}"
        if cond in comets:
            line += f" COMET {comets[cond]:.4f}"
        print(line, flush=True)
    if comet_model is not None:
        del comet_model
        import torch
        torch.cuda.empty_cache()

    # ---- contrasts -----------------------------------------------------------
    deltas = {}
    for a, b, label in CONTRASTS:
        d, lo, hi, p = boot_pair(stats[a], stats[b], args.n_boot)
        deltas[label] = {"delta": d, "lo": lo, "hi": hi, "p": p}
        print(f"[exp5-31b] {NAME} {label}: {d:+.2f} "
              f"[{lo:+.2f}, {hi:+.2f}] p={p:.4f}", flush=True)
    d, lo, hi, p = boot_did(stats["C0"], stats["C3L"], stats["C0-T"],
                            stats["C3L-T"], args.n_boot)
    deltas["DID [C3L-T−C0-T]−[C3L−C0]"] = {"delta": d, "lo": lo, "hi": hi,
                                           "p": p}
    print(f"[exp5-31b] {NAME} DID [C3L-T−C0-T]−[C3L−C0]: {d:+.2f} "
          f"[{lo:+.2f}, {hi:+.2f}] p={p:.4f}", flush=True)

    # ---- thinking behavior + gloss citations (answered episodes) -------------
    tstats, cites = {}, {}
    for cond in T_CELLS:
        tstats[cond] = answered_thinking(CELLS[cond])
        cites[cond] = citation_stats(data[cond], records)
    print(f"[exp5-31b] thinking+citations: {json.dumps(tstats)}", flush=True)

    # ---- persist ---------------------------------------------------------------
    out = {
        "model": NAME,
        "cells": CELLS,
        "n_boot": args.n_boot,
        "scores": {c: {"chrfpp": round(scores[c], 2),
                       **({"comet": round(comets[c], 4)} if c in comets else {})}
                   for c in CONDS},
        "contrasts": {lab: {"delta": round(v["delta"], 2),
                            "ci_lo": round(v["lo"], 2),
                            "ci_hi": round(v["hi"], 2),
                            "p": round(v["p"], 4)}
                      for lab, v in deltas.items()},
        "thinking_stats_answered": tstats,
        "gloss_citations_answered": cites,
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # ---- markdown ---------------------------------------------------------------
    L = ["", f"## Exp 5 follow-up — {NAME} static thinking (C0-T, C3L-T) "
         "+ agentic cells", ""]
    L += ["| Cond | chrF++ | COMET |", "|" + "---|" * 3]
    for c in CONDS:
        comet = f"{comets[c]:.4f}" if c in comets else "—"
        L.append(f"| {c} | {scores[c]:.2f} | {comet} |")

    L += ["", f"### Contrasts (paired bootstrap, chrF++, n_boot={args.n_boot})",
          "", "| Contrast | Δ [95% CI] | p |", "|" + "---|" * 3]
    for lab, v in deltas.items():
        star = " ✱" if v["p"] < 0.05 else ""
        L.append(f"| {lab} | {v['delta']:+.2f} "
                 f"[{v['lo']:+.2f}, {v['hi']:+.2f}]{star} | {v['p']:.4f} |")

    L += ["", "### Thinking behavior (arm T; answered episodes = thought "
          "channel closed inside max_tokens)", "",
          "| Cond | n | answered | len-capped | loops reason/answer (ans.) "
          "| reasoning chars mean/p50/p95/max (ans.) |",
          "|" + "---|" * 6]
    for c in T_CELLS:
        st = tstats[c]
        L.append(f"| {c} | {st['n']} | {100 * (st['answered_rate'] or 0):.1f}% "
                 f"| {st['length_capped']} "
                 f"| {st['looping_reasoning_answered']}/"
                 f"{st['looping_answer_answered']} "
                 f"| {st['reasoning_chars_answered_mean']}/"
                 f"{st['reasoning_chars_answered_p50']}/"
                 f"{st['reasoning_chars_answered_p95']}/"
                 f"{st['reasoning_chars_answered_max']} |")

    L += ["", "### Gloss citations in reasoning (arm T, answered episodes; "
          "targets = first-sense keyword + Latin lemma of every dict-covered "
          "token)", "",
          "| Cond | answered eps w/ reasoning | citation rate | distinct cites "
          "| cited & in final |", "|" + "---|" * 5]
    for c in T_CELLS:
        ci = cites[c]
        L.append(f"| {c} | {ci['answered_episodes_with_reasoning']} "
                 f"| {ci['citation_rate']} | {ci['distinct_citations_mean']} "
                 f"| {ci['cited_and_in_translation']} |")

    with open(args.summary, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[exp5-31b] wrote {args.out} + {args.summary}")


if __name__ == "__main__":
    main()
