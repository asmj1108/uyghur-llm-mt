"""
score_devtest.py - Held-out FLORES-200 devtest (1,012 sentences) evaluation.

Scores every completed devtest cell under exp3_cross_family/results_devtest/
(never reads or writes any dev result):

  static cells (greedy unless noted)
    C0     zero-shot baseline
    C0S    C0-strict (C0 + the no-preamble directive)
    C7     full pipeline
    C3L    lemma-keyed dictionary
    C3L-T  C3L + thinking (Exp5 arm T; Gemma-4-31B agentic-block companion)
  agentic cells (Exp 4 driver)
    E4-A   full tool set, greedy, thinking OFF
    E4-AT  full tool set, thinking ON, recommended sampling

Outputs:
  results_devtest/exp3_devtest_metrics.json
  results_devtest/exp3_devtest_summary.md

Metrics: chrF++, COMET (Unbabel/wmt22-comet-da), exact paired bootstrap CIs on
ΔchrF++ (n_boot=10000), output behaviour (length-caps, preambles, avg tokens;
agent calls/rounds/thinking), and dictionary hard coverage of the devtest
analysis (with the dev figure alongside when stats/flores_dev/dev.stats.json
exists).

Run in the SCORING env (sacrebleu + comet):
  "$TMPDIR/scoring/bin/python" -u experiments/exp3_cross_family/score_devtest.py
  # fast chrF++-only pass:
  "$TMPDIR/scoring/bin/python" -u experiments/exp3_cross_family/score_devtest.py --no-comet
"""

import argparse
import json
import os
import sys
from collections import Counter

import numpy as np
from sacrebleu.metrics import CHRF

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from significance import _segment_stats, _corpus_from_stats  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
RESULTS_DIR = os.path.join(HERE, "results_devtest")
ANALYSIS = os.path.join(REPO, "stats", "flores_dev", "devtest.results.jsonl")
DEV_STATS = os.path.join(REPO, "stats", "flores_dev", "dev.stats.json")

MODELS = {
    "Ministral-3-8B": "ministral-3-8b-instruct-2512-bf16",
    "Gemma-4-E2B": "gemma-4-e2b-it",
    "Qwen3.5-9B": "qwen3.5-9b",
    "Gemma-4-31B": "gemma-4-31b-it",
}

# condition label -> results filename (only cells that exist are scored)
CELL_FILES = {
    "C0":    "{tag}_c0_baseline.results.jsonl",
    "C0S":   "{tag}_c0_strict.results.jsonl",
    "C7":    "{tag}_c7_full.results.jsonl",
    "C3L":   "{tag}_c3_dict_lemma.results.jsonl",
    "C3L-T": "{tag}_c3_dict_lemma_thinkrec.results.jsonl",
    "E4-A":  "{tag}_e4-a.results.jsonl",
    "E4-AT": "{tag}_e4-at.results.jsonl",
}

# candidate contrast pairs, in reporting order (a, b, description)
CONTRASTS = [
    ("C0", "C0S", "C0S − C0 (no-preamble directive)"),
    ("C0", "C7", "C7 − C0 (full pipeline)"),
    ("C0", "C3L", "C3L − C0 (lemma-keyed dict)"),
    ("C0S", "C7", "C7 − C0S (full pipeline vs C0-strict)"),
    ("C0S", "C3L", "C3L − C0S (lemma dict vs C0-strict)"),
    ("C7", "C3L", "C3L − C7 (lemma dict vs full pipeline)"),
    ("C0", "E4-A", "E4-A − C0 (agency)"),
    ("C3L", "E4-A", "E4-A − C3L (pull vs best push)"),
    ("C0", "E4-AT", "E4-AT − C0 (thinking agent)"),
    ("C3L", "E4-AT", "E4-AT − C3L (thinking pull vs best push)"),
    ("E4-A", "E4-AT", "E4-AT − E4-A (thinking effect in agent mode)"),
    ("C3L", "C3L-T", "C3L-T − C3L (thinking on static push)"),
    ("C3L-T", "E4-AT", "E4-AT − C3L-T (thinking pull vs thinking push)"),
]

PREAMBLE_PREFIXES = ("Here is", "Here's", "Sure", "Of course")


def load_rows(path):
    """{id: record}; tolerates a torn final line from a killed run."""
    rows = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            rows[int(r["id"])] = r
    return rows


def static_behavior(rows):
    recs = list(rows.values())
    n = len(recs)
    texts = [(r.get("translation") or "").strip() for r in recs]
    return {
        "n": n,
        "empty": sum(1 for t in texts if not t),
        "len_capped": sum(r.get("finish_reason") == "length" for r in recs),
        "preamble": sum(t.startswith(PREAMBLE_PREFIXES) for t in texts),
        "avg_out_tok": (sum(r.get("completion_tokens") or 0 for r in recs) // max(n, 1)),
        "answered": sum(bool(r.get("answered", True)) for r in recs),
        "final_words_mean": round(float(np.mean([len(t.split()) for t in texts])), 1) if n else 0.0,
        "finals_over_200w": sum(len(t.split()) > 200 for t in texts),
    }


def agent_behavior(rows):
    recs = list(rows.values())
    n = len(recs)
    texts = [(r.get("translation") or "").strip() for r in recs]
    finish = Counter(r.get("finish") for r in recs)
    think = [r.get("think_chars", 0) or 0 for r in recs]
    mix = Counter()
    for r in recs:
        mix.update(r.get("tool_mix") or {})
    return {
        "n": n,
        "empty": sum(1 for t in texts if not t),
        "episodes_with_calls": sum((r.get("n_calls") or 0) > 0 for r in recs),
        "calls_mean": round(float(np.mean([r.get("n_calls") or 0 for r in recs])), 1) if n else 0.0,
        "rounds_mean": round(float(np.mean([r.get("n_rounds") or 0 for r in recs])), 1) if n else 0.0,
        "finish": dict(finish),
        "tool_mix_per_ep": {k: round(v / max(n, 1), 2) for k, v in mix.items()},
        "think_chars_mean": (round(float(np.mean(think))) if any(think) else None),
        "final_words_mean": round(float(np.mean([len(t.split()) for t in texts])), 1) if n else 0.0,
        "finals_over_200w": sum(len(t.split()) > 200 for t in texts),
    }


def behavior(rows):
    any_rec = next(iter(rows.values()), None)
    if any_rec is None:
        return {}
    return (agent_behavior(rows) if "n_calls" in any_rec
            else static_behavior(rows))


def dict_coverage(analysis_path):
    """Dictionary hard coverage of the devtest analysis (read-only)."""
    n_content = hits = near = 0
    with open(analysis_path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            for t in r["per_token"]:
                if t["pos"] == "Punctuation":
                    continue
                n_content += 1
                if t["has_dict"]:
                    hits += 1
                elif t.get("near"):
                    near += 1
    return {"n_content_tokens": n_content, "dict_hits": hits,
            "hard_coverage": round(hits / n_content, 4) if n_content else None,
            "near_advisory_tokens": near}


def boot(stats_a, stats_b, n_boot, seed=12345):
    """Exact paired bootstrap on corpus chrF++ (B − A)."""
    rng = np.random.default_rng(seed)
    n = stats_a.shape[0]
    d = np.empty(n_boot)
    for k in range(n_boot):
        idx = rng.integers(0, n, n)
        d[k] = _corpus_from_stats(stats_b[idx]) - _corpus_from_stats(stats_a[idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    p = 2 * min((d <= 0).mean(), (d >= 0).mean())
    return float(_corpus_from_stats(stats_b) - _corpus_from_stats(stats_a)), \
        float(lo), float(hi), float(p)


def main():
    ap = argparse.ArgumentParser(description="Score held-out devtest cells")
    ap.add_argument("--results-dir", default=RESULTS_DIR)
    ap.add_argument("--analysis", default=ANALYSIS)
    ap.add_argument("--n-boot", type=int, default=10000,
                    help="paired bootstrap resamples (default 10000)")
    ap.add_argument("--comet-batch", type=int, default=64)
    ap.add_argument("--no-comet", action="store_true")
    args = ap.parse_args()

    chrf = CHRF(word_order=2)

    # ---- discover + load every existing cell ---------------------------------
    rows_by_cell, missing = {}, []
    for name, tag in MODELS.items():
        for cl, pattern in CELL_FILES.items():
            path = os.path.join(args.results_dir, pattern.format(tag=tag))
            if not os.path.exists(path):
                missing.append(f"{name} {cl}")
                continue
            rows = load_rows(path)
            if not rows:
                missing.append(f"{name} {cl} (empty file)")
                continue
            rows_by_cell[(name, cl)] = rows
            print(f"[devtest] loaded {name} {cl} (n={len(rows)})")

    if not rows_by_cell:
        sys.exit(f"[devtest] no completed cells under {args.results_dir}")
    if missing:
        print(f"[devtest] absent cells (skipped): {', '.join(missing)}")

    # ---- per-cell chrF++ / COMET / behaviour ---------------------------------
    scores, comets, stats, seg, beh = {}, {}, {}, {}, {}
    for key, rows in rows_by_cell.items():
        ids = sorted(rows)
        hyps = [(rows[i].get("translation") or "").strip() for i in ids]
        refs = [rows[i]["reference"].strip() for i in ids]
        srcs = [rows[i]["sentence"].strip() for i in ids]
        seg[key] = {i: _segment_stats(h, r) for i, h, r in zip(ids, hyps, refs)}
        stats[key] = np.array([seg[key][i] for i in ids])
        scores[key] = chrf.corpus_score(hyps, [refs]).score
        assert abs(scores[key] - _corpus_from_stats(stats[key])) < 1e-9, key
        beh[key] = behavior(rows)
        beh[key]["hyps"] = hyps
        beh[key]["refs"] = refs
        beh[key]["srcs"] = srcs

    if not args.no_comet:
        from comet import download_model, load_from_checkpoint
        comet_model = load_from_checkpoint(download_model("Unbabel/wmt22-comet-da"))
        for key, b in beh.items():
            data = [{"src": s, "mt": h, "ref": r}
                    for s, h, r in zip(b["srcs"], b["hyps"], b["refs"])]
            comets[key] = float(comet_model.predict(
                data, batch_size=args.comet_batch, gpus=1,
                progress_bar=False).system_score)
            print(f"[devtest] {key[0]} {key[1]}: chrF++ {scores[key]:.2f} "
                  f"COMET {comets[key]:.4f} (n={b['n']})", flush=True)
        del comet_model
        import torch
        torch.cuda.empty_cache()
    else:
        for key in rows_by_cell:
            print(f"[devtest] {key[0]} {key[1]}: chrF++ {scores[key]:.2f} "
                  f"(n={beh[key]['n']})")

    for key, b in beh.items():
        for k in ("hyps", "refs", "srcs"):
            b.pop(k, None)

    # ---- paired bootstrap contrasts (ids intersected per pair) ---------------
    deltas = {}
    for name in MODELS:
        for a, b, desc in CONTRASTS:
            if (name, a) not in seg or (name, b) not in seg:
                continue
            ids = sorted(set(seg[(name, a)]) & set(seg[(name, b)]))
            if len(ids) < 2:
                continue
            sa = np.array([seg[(name, a)][i] for i in ids])
            sb = np.array([seg[(name, b)][i] for i in ids])
            d, lo, hi, p = boot(sa, sb, args.n_boot)
            deltas[(name, a, b)] = {"desc": desc, "n": len(ids), "delta": d,
                                    "lo": lo, "hi": hi, "p": p}
            print(f"[devtest]   {name} {desc}: {d:+.2f} [{lo:+.2f}, {hi:+.2f}] "
                  f"p={p:.4f} (n={len(ids)})", flush=True)

    # ---- dictionary coverage --------------------------------------------------
    cov = dict_coverage(args.analysis) if os.path.exists(args.analysis) else None
    if cov is not None and os.path.exists(DEV_STATS):
        try:
            dev = json.load(open(DEV_STATS, encoding="utf-8"))
            cov["dev_hard_coverage"] = dev.get("dict_coverage")
            cov["dev_n_content_tokens"] = dev.get("n_content_tokens")
        except (OSError, json.JSONDecodeError):
            pass

    # ---- persist ---------------------------------------------------------------
    out = {
        "n_boot": args.n_boot,
        "split": "devtest",
        "scores": {f"{n}|{c}": {"n": beh[(n, c)]["n"],
                                "chrfpp": round(scores[(n, c)], 2),
                                "comet": (round(comets[(n, c)], 4)
                                          if (n, c) in comets else None)}
                   for (n, c) in rows_by_cell},
        "behavior": {f"{n}|{c}": beh[(n, c)] for (n, c) in rows_by_cell},
        "contrasts": {f"{n}|{b}−{a}": {"desc": v["desc"], "n": v["n"],
                                        "delta": round(v["delta"], 2),
                                        "ci_lo": round(v["lo"], 2),
                                        "ci_hi": round(v["hi"], 2),
                                        "p": round(v["p"], 4)}
                      for (n, a, b), v in deltas.items()},
        "dictionary_coverage": cov,
    }
    os.makedirs(args.results_dir, exist_ok=True)
    with open(os.path.join(args.results_dir, "exp3_devtest_metrics.json"),
              "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2, ensure_ascii=False)

    # ---- markdown --------------------------------------------------------------
    has_comet = bool(comets)
    lines = ["# Held-out FLORES-200 devtest — cross-family evaluation (1,012 sentences)", "",
             "All cells generated on `flores200_dataset/uig_Arab.devtest` from the "
             "local pipeline analysis (`stats/flores_dev/devtest.results.jsonl`). "
             "Dev cells in `results/` are never read or rewritten by this pipeline.", ""]

    for name in MODELS:
        conds = [c for c in CELL_FILES if (name, c) in rows_by_cell]
        if not conds:
            continue
        lines += [f"## {name}", "",
                  "| Cond | n | chrF++ | COMET | len-cap | preamble | avg out tok |",
                  "|" + "|".join(["---"] * 7) + "|"]
        for cl in conds:
            s = scores[(name, cl)]
            c = f"{comets[(name, cl)]:.4f}" if (name, cl) in comets else "—"
            b = beh[(name, cl)]
            if "len_capped" in b:
                cell = (f"{b['len_capped']} | {b['preamble']} | "
                        f"{b['avg_out_tok']}")
                lines.append(f"| {cl} | {b['n']} | {s:.2f} | {c} | {cell} |")
            else:  # agentic cell: no static length-cap/preamble columns
                lines.append(f"| {cl} | {b['n']} | {s:.2f} | {c} | — | — | — |")
        lines.append("")

    agent_cells = [(k, b) for k, b in beh.items() if "calls_mean" in b]
    if agent_cells:
        lines += ["## Agent behaviour", "",
                  "| Model | Cond | ep w/ calls | calls/ep | rounds/ep | finish "
                  "| final words | finals >200w | think chars mean |",
                  "|" + "|".join(["---"] * 9) + "|"]
        for (name, cl), b in agent_cells:
            fin = ", ".join(f"{k}:{v}" for k, v in sorted(b["finish"].items()))
            lines.append(f"| {name} | {cl} | {b['episodes_with_calls']}/{b['n']} "
                         f"| {b['calls_mean']} | {b['rounds_mean']} | {fin} "
                         f"| {b['final_words_mean']:.0f} | {b['finals_over_200w']} "
                         f"| {b['think_chars_mean']} |")
        lines.append("")

    lines += ["## Paired bootstrap contrasts (chrF++, "
              f"n_boot={args.n_boot})", "",
              "| Model | Contrast | n | Δ [95% CI] | p |",
              "|" + "|".join(["---"] * 5) + "|"]
    for (name, a, b), v in deltas.items():
        star = " ✱" if v["p"] < 0.05 else ""
        lines.append(f"| {name} | {v['desc']} | {v['n']} | {v['delta']:+.2f} "
                     f"[{v['lo']:+.2f}, {v['hi']:+.2f}]{star} | {v['p']:.4f} |")
    lines.append("")

    if cov is not None:
        lines += ["## Dictionary hard coverage (devtest analysis)", "",
                  f"- content tokens: {cov['n_content_tokens']}",
                  f"- dictionary hits: {cov['dict_hits']} "
                  f"(hard coverage **{100 * (cov['hard_coverage'] or 0):.1f}%**)",
                  f"- advisory spelling-near tokens: {cov['near_advisory_tokens']}"]
        if "dev_hard_coverage" in cov:
            lines.append(f"- dev reference hard coverage: "
                         f"**{100 * cov['dev_hard_coverage']:.1f}%** "
                         f"({cov.get('dev_n_content_tokens')} content tokens)")
        lines.append("")

    with open(os.path.join(args.results_dir, "exp3_devtest_summary.md"),
              "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print(f"[devtest] wrote exp3_devtest_metrics.json + exp3_devtest_summary.md "
          f"in {args.results_dir}")


if __name__ == "__main__":
    main()
