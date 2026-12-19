#!/usr/bin/env python3
"""
score_exp5_c0s_think.py - Exp 5 final follow-up: C0S-T (zero-shot thinking
with Rule 4) on Gemma-4-E4B and Gemma-4-31B.

C0S-T = the exact C0-strict prompt (C0 + the no-preamble directive
"Provide only the final fluent English translation without conversational
preamble.", a.k.a. Rule 4) + thinking ON + recommended sampling
(t=0.6, top_p=0.95, top_k=20, max_tokens=16384, Gemma '<channel|>' split).
It is the clean static-thinking control: C0-T lacked Rule 4 and its
unanchored finals reverted to multi-option meta-answers on 31B.

Scored alongside the existing cells (read in place, never rewritten):
  C0S    greedy, thinking OFF, zero-shot strict   (Exp3 cross-family)
  C3L    greedy, thinking OFF, lemma glosses       (Exp3 cross-family)
  C0S-T  thinking + recommended sampling           (NEW, this run)
  C3L-T  thinking + recommended sampling           (Exp5)
  E4-A   agentic, thinking OFF, greedy             (Exp4 big-model study)
  E4-AT  agentic, thinking ON, recommended         (Exp4 big-model study)

Contrasts (exact paired bootstrap on chrF++ segment stats, n_boot=10000,
seed=12345):
  C0S-T − C0S      thinking effect on the clean baseline
  C3L-T − C0S-T    gloss push under thinking
  C3L-T − C3L      thinking effect on the lean push
  DID  = [C3L-T − C0S-T] − [C3L − C0S]   clean thinking x gloss interaction
  E4-AT − C0S-T    thinking agent vs thinking baseline
  E4-AT − C3L-T    thinking pull vs thinking push

Diagnostics: answered rate, length-caps, repetition loops, reasoning chars,
finals >200 words, multi-option meta-answer count, and answered gloss-citation
rate (reasoning cells only).

Run in the SCORING env (needs sacrebleu + comet):
  "$TMPDIR/scoring/bin/python" -u \
      experiments/exp5_thinking_static/score_exp5_c0s_think.py
  # fast chrF++-only pass:
  "$TMPDIR/scoring/bin/python" -u \
      experiments/exp5_thinking_static/score_exp5_c0s_think.py --no-comet

Outputs:
  results/exp5_c0s_think_metrics.json
  results/exp5_c0s_think_summary.md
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
)

E3 = os.path.join(HERE, "..", "exp3_cross_family", "results")
E4 = os.path.join(HERE, "..", "exp4_agentic_retrieval", "results")

MODELS = [
    ("gemma-4-e4b-it", "Gemma-4-E4B"),
    ("gemma-4-31b-it", "Gemma-4-31B"),
]
MODEL_NAMES = [name for _, name in MODELS]

# C0S/C3L greedy cells resolve to Exp3 via cells.REUSE; C0S-T/C3L-T live in
# this experiment's results dir; the agentic cells come from Exp4 bigmodels.
CELLS = {
    name: {
        "C0S": cell_path(tag, "c0_strict", "greedy"),
        "C3L": cell_path(tag, "c3_dict_lemma", "greedy"),
        "C0S-T": cell_path(tag, "c0_strict", "thinkrec"),
        "C3L-T": cell_path(tag, "c3_dict_lemma", "thinkrec"),
        "E4-A": f"{E4}/{tag}_e4-a.results.jsonl",
        "E4-AT": f"{E4}/{tag}_e4-at.results.jsonl",
    }
    for tag, name in MODELS
}

CONDS = ["C0S", "C0S-T", "C3L", "C3L-T", "E4-A", "E4-AT"]
THINK_CELLS = ["C0S-T", "C3L-T", "E4-AT"]

# (a, b, label) -> delta = score(b) - score(a)
CONTRASTS = [
    ("C0S", "C0S-T", "C0S-T − C0S (thinking on zero-shot strict)"),
    ("C0S-T", "C3L-T", "C3L-T − C0S-T (gloss push under thinking)"),
    ("C3L", "C3L-T", "C3L-T − C3L (thinking on the lean push)"),
    ("C0S-T", "E4-AT", "E4-AT − C0S-T (thinking agent vs thinking baseline)"),
    ("C3L-T", "E4-AT", "E4-AT − C3L-T (thinking pull vs thinking push)"),
]
DID_LABEL = "DID [C3L-T−C0S-T]−[C3L−C0S] (clean thinking×gloss interaction)"


def parse_args():
    ap = argparse.ArgumentParser(
        description="Exp5 follow-up: C0S-T (zero-shot thinking with Rule 4)")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--no-comet", action="store_true")
    ap.add_argument("--comet-batch", type=int, default=64)
    ap.add_argument("--out", default=os.path.join(
        RESULTS_DIR, "exp5_c0s_think_metrics.json"))
    ap.add_argument("--summary", default=os.path.join(
        RESULTS_DIR, "exp5_c0s_think_summary.md"))
    return ap.parse_args()


def load_rows(path: str) -> Dict[int, dict]:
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
            rows[int(r["id"])] = r
    return rows


def hyps_refs(rows: Dict[int, dict], ids: List[int]):
    return ([(rows[i].get("translation") or "").strip() for i in ids],
            [rows[i]["reference"].strip() for i in ids])


def boot_pair(stats_a, stats_b, n_boot: int, seed: int = 12345):
    """Exact paired bootstrap on corpus chrF++ (B - A)."""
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


def boot_did(stats_c0s, stats_c3l, stats_c0s_t, stats_c3l_t, n_boot: int,
             seed: int = 12345):
    """Bootstrap of [C3L-T − C0S-T] − [C3L − C0S] (clean interaction)."""
    rng = np.random.default_rng(seed)
    n = len(stats_c0s)

    def did(idx):
        return ((_corpus_from_stats(stats_c3l_t[idx])
                 - _corpus_from_stats(stats_c0s_t[idx]))
                - (_corpus_from_stats(stats_c3l[idx])
                   - _corpus_from_stats(stats_c0s[idx])))

    point = did(np.arange(n))
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        deltas[i] = did(rng.integers(0, n, n))
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return point, lo, hi, p


# ---------------------------------------------------------------------------
# Thinking diagnostics & register metrics
# ---------------------------------------------------------------------------
_OPTION_RE = re.compile(
    r"\b(?:option|translation|version|variant)\s*[12]\b", re.I)
_META_PREAMBLE_RE = re.compile(
    r"^\s*(?:here\s+(?:is|are)\b[^\n]{0,80}?\b(?:options|ways|translations|"
    r"versions|variants)\b|depending on the\s+(?:desired|context|tone|"
    r"register|audience|level)\b)", re.I)


def is_meta_answer(text: str) -> bool:
    """True for a multi-option / meta-formatted final.

    Matches the C0-T failure mode reported in the thesis (157/997 on 31B):
    the final is not a single translation but a multi-line response, an
    explicit numbered list of options, or a meta preamble introducing
    alternative translations.
    """
    s = (text or "").strip()
    if not s:
        return False
    if "\n" in s:
        return True
    if len({m.group(0).lower() for m in _OPTION_RE.finditer(s)}) >= 2:
        return True
    if _META_PREAMBLE_RE.search(s):
        return True
    return False


def _char_stats(vals: List[int]):
    if not vals:
        return None
    a = sorted(vals)
    return {
        "mean": round(sum(a) / len(a)),
        "p50": a[len(a) // 2],
        "p95": round(float(np.percentile(a, 95)), 1),
        "max": a[-1],
    }


def cell_diagnostics(recs: Dict[int, dict], ids: List[int], cond: str) -> Dict:
    """Whole-cell behavior diagnostics.

    Static-thinking cells use the persisted `reasoning` text (answered
    episodes only, matching score_exp5_gemma31.py); E4-AT has no reasoning
    text and uses the persisted `think_chars`. Length-caps are
    finish_reason=='length' counts for static cells and the sum of
    `n_length_caps` for agentic cells. Loops are repetition_flag counts on
    answered-episode translations / reasoning.
    """
    n = len(ids)
    answered_ids = [i for i in ids if recs[i].get("answered", True)]
    texts = [(recs[i].get("translation") or "").strip() for i in ids]

    is_static = any("finish_reason" in recs[i] for i in ids)
    if is_static:
        length_capped = sum(recs[i].get("finish_reason") == "length"
                            for i in ids)
    else:
        length_capped = sum(int(recs[i].get("n_length_caps") or 0)
                            for i in ids)

    rchars: List[int] = []
    loop_reason_flags: List[bool] = []
    reasoning_source = None
    if is_static and cond in THINK_CELLS:
        for i in answered_ids:
            r = recs[i].get("reasoning") or ""
            if r:
                rchars.append(len(r))
                loop_reason_flags.append(bool(repetition_flag(r)))
        if rchars:
            reasoning_source = "reasoning"
    elif not is_static and cond == "E4-AT":
        rchars = [int(recs[i].get("think_chars") or 0) for i in ids]
        reasoning_source = "think_chars"

    looping_reasoning = (sum(loop_reason_flags)
                         if reasoning_source == "reasoning" else None)
    looping_answer = sum(
        bool(repetition_flag(recs[i].get("translation") or ""))
        for i in answered_ids
        if (recs[i].get("translation") or "").strip())

    cs = _char_stats(rchars)
    return {
        "n": n,
        "answered": len(answered_ids),
        "answered_rate": round(len(answered_ids) / n, 4) if n else None,
        "length_capped": length_capped,
        "looping_reasoning": looping_reasoning,
        "looping_answer": looping_answer,
        "reasoning_chars_source": reasoning_source,
        "reasoning_chars_mean": cs["mean"] if cs else None,
        "reasoning_chars_p50": cs["p50"] if cs else None,
        "reasoning_chars_p95": cs["p95"] if cs else None,
        "reasoning_chars_max": cs["max"] if cs else None,
        "finals_over_200w": sum(len(t.split()) > 200 for t in texts),
        "multiline_finals": sum("\n" in t for t in texts),
        "meta_answers": sum(is_meta_answer(t) for t in texts),
    }


# ---------------------------------------------------------------------------
# Gloss-citation analysis (reasoning cells, answered episodes)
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


def citation_stats(recs: Dict[int, dict], records_by_id: Dict[int, dict],
                   ids: List[int]) -> Dict:
    """How often the reasoning of ANSWERED episodes mentions the pushed gloss
    material (targets are the same as score_exp5.py)."""
    n = cited = in_translation = 0
    distinct = []
    for sent_idx in ids:
        rec = recs[sent_idx]
        if not rec.get("answered", True):
            continue
        reasoning = (rec.get("reasoning") or "").strip().lower()
        translation = (rec.get("translation") or "").strip().lower()
        if not reasoning:
            continue
        n += 1
        rwords = set(re.findall(r"[a-zà-öø-ÿ'-]+", reasoning))
        twords = set(re.findall(r"[a-zà-öø-ÿ'-]+", translation))
        hits = {tg for tg in citation_targets(records_by_id[sent_idx])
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
                                           encoding="utf-8") if l.strip()]
    # FLORES dev analysis is persisted in sentence-id order (list index = id).
    records_by_id = {i: r for i, r in enumerate(records)}

    missing = [f"{name} {cond}: {path}"
               for name, cells in CELLS.items()
               for cond, path in cells.items()
               if not os.path.exists(path)]
    if missing:
        sys.exit("[exp5-c0s] missing cells (run run_exp5_c0s_think.sh first):"
                 "\n  " + "\n  ".join(missing))

    data = {name: {cond: load_rows(path) for cond, path in cells.items()}
            for name, cells in CELLS.items()}
    model_ids = {}
    for name in MODEL_NAMES:
        ids = sorted(set.intersection(*[set(rows) for rows in
                                        data[name].values()]))
        assert len(ids) == 997, f"{name}: incomplete cells ({len(ids)} ids)"
        model_ids[name] = ids

    comet_model = None
    if not args.no_comet:
        from comet import download_model, load_from_checkpoint
        comet_model = load_from_checkpoint(
            download_model("Unbabel/wmt22-comet-da"))

    scores, comets, stats = {}, {}, {}
    for name in MODEL_NAMES:
        ids = model_ids[name]
        for cond in CONDS:
            rows = data[name][cond]
            h, r = hyps_refs(rows, ids)
            scores[(name, cond)] = chrf.corpus_score(h, [r]).score
            stats[(name, cond)] = np.array(
                [_segment_stats(hh, rr) for hh, rr in zip(h, r)])
            if comet_model is not None:
                srcs = [rows[i]["sentence"] for i in ids]
                comets[(name, cond)] = float(comet_model.predict(
                    [{"src": s, "mt": hh, "ref": rr}
                     for s, hh, rr in zip(srcs, h, r)],
                    batch_size=args.comet_batch, gpus=1,
                    progress_bar=False).system_score)
            line = f"[exp5-c0s] {name} {cond}: chrF++ {scores[(name, cond)]:.2f}"
            if (name, cond) in comets:
                line += f" COMET {comets[(name, cond)]:.4f}"
            print(line, flush=True)
    if comet_model is not None:
        del comet_model
        import torch
        torch.cuda.empty_cache()

    # ---- contrasts -----------------------------------------------------------
    contrasts, did = {}, {}
    for name in MODEL_NAMES:
        for a, b, label in CONTRASTS:
            d, lo, hi, p = boot_pair(stats[(name, a)], stats[(name, b)],
                                     args.n_boot)
            contrasts[(name, label)] = {"delta": d, "lo": lo, "hi": hi, "p": p}
            print(f"[exp5-c0s] {name} {label}: {d:+.2f} "
                  f"[{lo:+.2f}, {hi:+.2f}] p={p:.4f}", flush=True)
        d, lo, hi, p = boot_did(stats[(name, "C0S")],
                                stats[(name, "C3L")],
                                stats[(name, "C0S-T")],
                                stats[(name, "C3L-T")], args.n_boot)
        did[name] = {"label": DID_LABEL, "delta": d, "lo": lo, "hi": hi,
                     "p": p}
        print(f"[exp5-c0s] {name} {DID_LABEL}: {d:+.2f} "
              f"[{lo:+.2f}, {hi:+.2f}] p={p:.4f}", flush=True)

    # ---- diagnostics + gloss citations (answered episodes) ------------------
    diags, cites = {}, {}
    for name in MODEL_NAMES:
        ids = model_ids[name]
        for cond in CONDS:
            diags[(name, cond)] = cell_diagnostics(
                data[name][cond], ids, cond)
        for cond in ("C0S-T", "C3L-T"):
            cites[(name, cond)] = citation_stats(
                data[name][cond], records_by_id, ids)

    # ---- persist ---------------------------------------------------------------
    out = {
        "n_boot": args.n_boot,
        "seed": 12345,
        "cells": {name: dict(CELLS[name]) for name in MODEL_NAMES},
        "scores": {
            f"{name}|{cond}": {
                "chrfpp": round(scores[(name, cond)], 2),
                **({"comet": round(comets[(name, cond)], 4)}
                   if (name, cond) in comets else {}),
            }
            for name in MODEL_NAMES for cond in CONDS
        },
        "contrasts": {
            f"{name}|{label}": {
                "delta": round(v["delta"], 2),
                "ci_lo": round(v["lo"], 2),
                "ci_hi": round(v["hi"], 2),
                "p": round(v["p"], 4),
            }
            for (name, label), v in contrasts.items()
        },
        "did": {
            name: {
                "label": v["label"],
                "delta": round(v["delta"], 2),
                "ci_lo": round(v["lo"], 2),
                "ci_hi": round(v["hi"], 2),
                "p": round(v["p"], 4),
            }
            for name, v in did.items()
        },
        "diagnostics": {f"{name}|{cond}": diags[(name, cond)]
                        for name in MODEL_NAMES for cond in CONDS},
        "gloss_citations_answered": {
            f"{name}|{cond}": cites[(name, cond)]
            for name in MODEL_NAMES for cond in ("C0S-T", "C3L-T")
        },
    }
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # ---- markdown ---------------------------------------------------------------
    L = ["# Exp 5 follow-up — C0S-T (zero-shot thinking with Rule 4)", "",
         "Scored on FLORES dev (997 sentences) for Gemma-4-E4B and "
         "Gemma-4-31B. C0S-T = exact C0S prompt + `enable_thinking=True` + "
         "recommended sampling (t=0.6, top_p=0.95, top_k=20), "
         "`max_tokens=16384`, Gemma `<channel|>` thought-channel split. "
         "Existing cells (C0S, C3L, C3L-T, E4-A, E4-AT) are read in place "
         "and never rewritten.", ""]
    L += ["## Quality", "", "| Model | Cond | chrF++ | COMET |",
          "|" + "---|" * 4]
    for name in MODEL_NAMES:
        for cond in CONDS:
            comet = (f"{comets[(name, cond)]:.4f}"
                     if (name, cond) in comets else "—")
            L.append(f"| {name} | {cond} | {scores[(name, cond)]:.2f} "
                     f"| {comet} |")

    L += ["", f"## Contrasts (exact paired bootstrap, chrF++, "
          f"n_boot={args.n_boot}, seed=12345)", "",
          "| Model | Contrast | Δ [95% CI] | p |", "|" + "---|" * 4]
    for name in MODEL_NAMES:
        for _, _, label in CONTRASTS:
            v = contrasts[(name, label)]
            star = " ✱" if v["p"] < 0.05 else ""
            L.append(f"| {name} | {label} | {v['delta']:+.2f} "
                     f"[{v['lo']:+.2f}, {v['hi']:+.2f}]{star} | {v['p']:.4f} |")
        v = did[name]
        star = " ✱" if v["p"] < 0.05 else ""
        L.append(f"| {name} | {v['label']} | {v['delta']:+.2f} "
                 f"[{v['lo']:+.2f}, {v['hi']:+.2f}]{star} | {v['p']:.4f} |")

    L += ["", "## Thinking diagnostics & register", "",
          "Answered rate, length-caps and loops over answered episodes. "
          "Reasoning chars: static thinking `reasoning` on answered episodes, "
          "or E4-AT `think_chars`; non-thinking cells have no reasoning text. "
          "`>200w` = final word count > 200. `meta-answers` = multi-option/"
          "meta-formatted final (newline, explicit numbered options, or a "
          "meta preamble introducing alternatives). Agentic cells have no "
          "`answered` field (absence = normal final, Exp2/3 legacy convention); "
          "their len-capped count is the sum of `n_length_caps`.", "",
          "| Model | Cond | n | answered | len-capped | loops reason/answer "
          "| reasoning chars mean/p50/p95/max | >200w finals | meta-answers |",
          "|" + "---|" * 10]
    for name in MODEL_NAMES:
        for cond in CONDS:
            st = diags[(name, cond)]
            rc = (f"{st['reasoning_chars_mean']}/{st['reasoning_chars_p50']}/"
                  f"{st['reasoning_chars_p95']}/{st['reasoning_chars_max']}"
                  if st["reasoning_chars_mean"] is not None else "—")
            lr = ("—" if st["looping_reasoning"] is None
                  else st["looping_reasoning"])
            L.append(f"| {name} | {cond} | {st['n']} "
                     f"| {100 * (st['answered_rate'] or 0):.1f}% "
                     f"| {st['length_capped']} | {lr}/{st['looping_answer']} "
                     f"| {rc} | {st['finals_over_200w']} "
                     f"| {st['meta_answers']} |")

    L += ["", "## Answered gloss-citation rate", "",
          "Targets = first-sense keyword + Latin lemma of every "
          "dictionary-covered content token (same definition as "
          "score_exp5.py); answered episodes with reasoning only. "
          "C0S-T is the never-shown baseline for the same targets; C3L-T "
          "is the pushed cell. E4-AT does not persist reasoning text.", "",
          "| Model | Cond | answered eps w/ reasoning | citation rate "
          "| distinct cites | cited & in final |", "|" + "---|" * 6]
    for name in MODEL_NAMES:
        for cond in CONDS:
            if (name, cond) not in cites:
                L.append(f"| {name} | {cond} | — | — | — | — |")
                continue
            ci = cites[(name, cond)]
            L.append(f"| {name} | {cond} "
                     f"| {ci['answered_episodes_with_reasoning']} "
                     f"| {ci['citation_rate']} "
                     f"| {ci['distinct_citations_mean']} "
                     f"| {ci['cited_and_in_translation']} |")

    with open(args.summary, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"[exp5-c0s] wrote {args.out} + {args.summary}")


if __name__ == "__main__":
    main()
