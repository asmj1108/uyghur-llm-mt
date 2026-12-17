"""
score_c0_strict.py - C0-strict (C0S) follow-up analysis on FLORES dev (997),
all 15 dense models from Experiments 2 & 3.

C0S ("c0_strict") = the exact C0 prompt with ONLY the no-preamble directive
added before '### English Translation:':

    Provide only the final fluent English translation without conversational
    preamble.

That is the same line every C1-C7 prompt already carries in its Translation
Guidance block, so C0S separates the *directive/preamble* effect from the
*linguistic content* effect. It is scored against the existing dev cells
C0, C1, C7 and C3L (whichever exist for the model).

The C0S cell is written by run_exp3_cross_family.py --conditions C0S into
exp3_cross_family/results/<tag>_c0_strict.*; the pre-existing cells live in
exp3_cross_family/results/ (the 10 cross-family models) and in
exp2_model_scaling/results/ (the 5 Qwen3.5 sizes), so both dirs are searched.
Nothing is regenerated or overwritten here.

Run in the SCORING env (needs sacrebleu + comet):
  "$TMPDIR/scoring/bin/python" -u experiments/exp3_cross_family/score_c0_strict.py
  # fast chrF++-only pass:
  "$TMPDIR/scoring/bin/python" -u experiments/exp3_cross_family/score_c0_strict.py --no-comet

Outputs:
  results/c0_strict_all15_metrics.json
  results/c0_strict_all15_summary.md
"""

import argparse
import json
import os
import sys

import numpy as np
from sacrebleu.metrics import CHRF

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from significance import _segment_stats, _corpus_from_stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
E3 = os.path.join(HERE, "results")
E2 = os.path.join(HERE, "..", "exp2_model_scaling", "results")

# label -> (family, results tag = model_id.split("/")[-1].lower()), in the
# Exp 2 / Exp 3 reporting order
MODELS = {
    "Qwen3.5-0.8B": ("Qwen3.5", "qwen3.5-0.8b"),
    "Qwen3.5-2B": ("Qwen3.5", "qwen3.5-2b"),
    "Qwen3.5-4B": ("Qwen3.5", "qwen3.5-4b"),
    "Qwen3.5-9B": ("Qwen3.5", "qwen3.5-9b"),
    "Qwen3.5-27B": ("Qwen3.5", "qwen3.5-27b"),
    "Llama-3.2-1B": ("Llama 3", "llama-3.2-1b-instruct"),
    "Llama-3.2-3B": ("Llama 3", "llama-3.2-3b-instruct"),
    "Llama-3.1-8B": ("Llama 3", "llama-3.1-8b-instruct"),
    "Ministral-3-3B": ("Ministral 3", "ministral-3-3b-instruct-2512-bf16"),
    "Ministral-3-8B": ("Ministral 3", "ministral-3-8b-instruct-2512-bf16"),
    "Ministral-3-14B": ("Ministral 3", "ministral-3-14b-instruct-2512-bf16"),
    "Gemma-4-E2B": ("Gemma 4", "gemma-4-e2b-it"),
    "Gemma-4-E4B": ("Gemma 4", "gemma-4-e4b-it"),
    "Gemma-4-12B": ("Gemma 4", "gemma-4-12b-it"),
    "Gemma-4-31B": ("Gemma 4", "gemma-4-31b-it"),
}

# condition label -> results filename (only cells that exist are scored)
COND_FILES = {
    "C0": "{tag}_c0_baseline.results.jsonl",
    "C0S": "{tag}_c0_strict.results.jsonl",
    "C1": "{tag}_c1_syntax.results.jsonl",
    "C7": "{tag}_c7_full.results.jsonl",
    "C3L": "{tag}_c3_dict_lemma.results.jsonl",
}

# request order for tables
COND_ORDER = ["C0", "C0S", "C1", "C7", "C3L"]

# contrast pairs (a, b, description) — delta is B − A
CONTRASTS = [
    ("C0", "C0S", "C0S − C0 (no-preamble directive)"),
    ("C0S", "C7", "C7 − C0S (full pipeline vs C0-strict)"),
    ("C0S", "C1", "C1 − C0S (roles vs C0-strict)"),
    ("C0S", "C3L", "C3L − C0S (lemma dict vs C0-strict)"),
]

PREAMBLE_PREFIXES = ("Here is", "Here's", "Sure", "Of course")


def find_cell(tag, cond):
    """First existing results file for (tag, cond) across the exp3/exp2 dirs."""
    pattern = COND_FILES[cond]
    for d in (E3, E2):
        path = os.path.join(d, pattern.format(tag=tag))
        if os.path.exists(path):
            return path
    return None


def load_run(path):
    hyps, refs, srcs = [], [], []
    n_len = n_pre = toks = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            t = (r.get("translation") or "").strip()
            hyps.append(t)
            refs.append(r["reference"].strip())
            srcs.append(r["sentence"].strip())
            n_len += r.get("finish_reason") == "length"
            # Ministral emits a curly apostrophe ("Here’s the translation:");
            # normalise U+2019 -> ASCII ' before the prefix check.
            n_pre += t.replace("\u2019", "'").startswith(PREAMBLE_PREFIXES)
            toks += r.get("completion_tokens") or 0
    return {"hyps": hyps, "refs": refs, "srcs": srcs, "n": len(hyps),
            "len_capped": n_len, "preamble": n_pre,
            "avg_out_tok": toks // max(len(hyps), 1)}


def bootstrap_between(stats_a, stats_b, n_boot, seed=12345):
    """Exact paired bootstrap on corpus chrF++ (B − A), resampling sentences."""
    rng = np.random.default_rng(seed)
    n = stats_a.shape[0]
    sa, sb = _corpus_from_stats(stats_a), _corpus_from_stats(stats_b)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = _corpus_from_stats(stats_b[idx]) - _corpus_from_stats(stats_a[idx])
    lo, hi = np.percentile(deltas, [2.5, 97.5])
    p = 2 * min((deltas <= 0).mean(), (deltas >= 0).mean())
    return sa, sb, sb - sa, lo, hi, p


def main():
    ap = argparse.ArgumentParser(description="Score the C0-strict (C0S) dev cells")
    ap.add_argument("--n-boot", type=int, default=10000,
                    help="paired bootstrap resamples (default 10000)")
    ap.add_argument("--comet-batch", type=int, default=64)
    ap.add_argument("--no-comet", action="store_true")
    args = ap.parse_args()

    chrf = CHRF(word_order=2)

    # ---- discover + load every existing cell ---------------------------------
    runs, stats, missing = {}, {}, []
    for name, (_, tag) in MODELS.items():
        for cl in COND_ORDER:
            path = find_cell(tag, cl)
            if path is None:
                missing.append(f"{name} {cl}")
                continue
            run = load_run(path)
            runs[(name, cl)] = run
            stats[(name, cl)] = np.array(
                [_segment_stats(h, r) for h, r in zip(run["hyps"], run["refs"])])
            print(f"[c0s] loaded {name} {cl} (n={run['n']})")

    assert any(cl == "C0S" for _, cl in runs), \
        "no C0-strict cell found — run run_exp3_cross_family.py --conditions C0S first"
    if missing:
        print(f"[c0s] absent cells (skipped): {', '.join(missing)}")

    # ---- chrF++ (validated against the per-segment stats path) ---------------
    scores = {}
    for key, run in runs.items():
        scores[key] = chrf.corpus_score(run["hyps"], [run["refs"]]).score
        assert abs(scores[key] - _corpus_from_stats(stats[key])) < 1e-9, key

    # ---- COMET ----------------------------------------------------------------
    comets = {}
    if not args.no_comet:
        from comet import download_model, load_from_checkpoint
        comet_model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
        for key, run in runs.items():
            data = [{"src": s, "mt": h, "ref": r}
                    for s, h, r in zip(run["srcs"], run["hyps"], run["refs"])]
            comets[key] = float(comet_model.predict(
                data, batch_size=args.comet_batch, gpus=1,
                progress_bar=False).system_score)
            print(f"[c0s] {key[0]} {key[1]}: chrF++ {scores[key]:.2f} "
                  f"COMET {comets[key]:.4f}", flush=True)
        del comet_model
        import torch
        torch.cuda.empty_cache()
    else:
        for key in runs:
            print(f"[c0s] {key[0]} {key[1]}: chrF++ {scores[key]:.2f}")

    # ---- paired bootstrap contrasts (only where both cells exist) ------------
    deltas = {}
    for name in MODELS:
        for a, b, desc in CONTRASTS:
            if (name, a) not in runs or (name, b) not in runs:
                continue
            if stats[(name, a)].shape[0] != stats[(name, b)].shape[0]:
                print(f"[c0s] WARNING: {name} {a}/{b} length mismatch — skipped")
                continue
            _, _, d, lo, hi, p = bootstrap_between(
                stats[(name, a)], stats[(name, b)], args.n_boot)
            deltas[(name, a, b)] = {"desc": desc, "delta": d, "lo": lo,
                                    "hi": hi, "p": p}
            print(f"[c0s]   {name} {desc}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}] "
                  f"p={p:.4f}", flush=True)

    # ---- persist ---------------------------------------------------------------
    out = {
        "n_boot": args.n_boot,
        "scores": {f"{n}|{c}": {"chrfpp": round(scores[(n, c)], 2),
                                "comet": (round(comets[(n, c)], 4)
                                          if (n, c) in comets else None)}
                   for n in MODELS for c in COND_ORDER if (n, c) in runs},
        "behavior": {f"{n}|{c}": {"len_capped": runs[(n, c)]["len_capped"],
                                  "preamble": runs[(n, c)]["preamble"],
                                  "avg_out_tok": runs[(n, c)]["avg_out_tok"]}
                     for n in MODELS for c in COND_ORDER if (n, c) in runs},
        "contrasts": {f"{n}|{b}−{a}": {"desc": v["desc"],
                                        "delta": round(v["delta"], 2),
                                        "ci_lo": round(v["lo"], 2),
                                        "ci_hi": round(v["hi"], 2),
                                        "p": round(v["p"], 4)}
                      for (n, a, b), v in deltas.items()},
    }
    with open(os.path.join(E3, "c0_strict_all15_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # ---- markdown --------------------------------------------------------------
    lines = ["# C0-strict (C0S) — FLORES dev (997 sentences), 15 dense models", "",
             "C0S = the exact C0 prompt plus ONLY the directive "
             "`Provide only the final fluent English translation without "
             "conversational preamble.` (the same line every C1–C7 prompt "
             "already carries). Scored against the existing dev cells "
             "(C0, C1, C7, C3L where they exist). "
             "`preamble` counts outputs starting with a conversational opener, "
             "after normalising `’` → `'`.", ""]
    fams = []
    for name, (fam, _) in MODELS.items():
        if fam not in fams:
            fams.append(fam)
    for fam in fams:
        rows = []
        for name, (f_, _) in MODELS.items():
            if f_ != fam:
                continue
            conds = [c for c in COND_ORDER if (name, c) in runs]
            if not conds:
                continue
            for cl in conds:
                s = scores[(name, cl)]
                c = f"{comets[(name, cl)]:.4f}" if (name, cl) in comets else "—"
                b = out["behavior"][f"{name}|{cl}"]
                rows.append(f"| {name} | {cl} | {s:.2f} | {c} | "
                            f"{b['len_capped']} | {b['preamble']} | "
                            f"{b['avg_out_tok']} |")
        if not rows:
            continue
        lines += [f"## {fam}", "",
                  "| Model | Cond | chrF++ | COMET | len-cap | preamble | avg out tok |",
                  "|" + "|".join(["---"] * 7) + "|"] + rows + [""]

    lines += ["## Paired bootstrap contrasts (chrF++, "
              f"n_boot={args.n_boot}, seed=12345)", "",
              "| Model | Contrast | Δ [95% CI] | p |",
              "|" + "|".join(["---"] * 4) + "|"]
    for (name, a, b), v in deltas.items():
        star = " ✱" if v["p"] < 0.05 else ""
        lines.append(f"| {name} | {v['desc']} | {v['delta']:+.2f} "
                     f"[{v['lo']:+.2f}, {v['hi']:+.2f}]{star} | {v['p']:.4f} |")
    lines.append("")

    with open(os.path.join(E3, "c0_strict_all15_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[c0s] wrote {os.path.join(E3, 'c0_strict_all15_metrics.json')} "
          f"+ c0_strict_all15_summary.md")


if __name__ == "__main__":
    main()
