# Held-out FLORES-200 devtest — cross-family evaluation (1,012 sentences)

All cells generated on `flores200_dataset/uig_Arab.devtest` from the local pipeline analysis (`stats/flores_dev/devtest.results.jsonl`). Dev cells in `results/` are never read or rewritten by this pipeline.

## Ministral-3-8B

| Cond | n | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|---|
| C0 | 1012 | 16.61 | 0.4896 | 65 | 0 | 331 |
| C0S | 1012 | 29.66 | 0.6808 | 0 | 0 | 41 |
| C7 | 1012 | 25.40 | 0.6483 | 62 | 6 | 145 |
| C3L | 1012 | 29.66 | 0.6885 | 18 | 1 | 84 |

## Gemma-4-E2B

| Cond | n | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|---|
| C0 | 1012 | 16.41 | 0.4958 | 80 | 53 | 377 |
| C0S | 1012 | 33.78 | 0.7157 | 0 | 0 | 29 |
| C7 | 1012 | 34.94 | 0.7273 | 0 | 0 | 29 |
| C3L | 1012 | 36.13 | 0.7431 | 0 | 0 | 29 |

## Qwen3.5-9B

| Cond | n | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|---|
| C0 | 1012 | 46.21 | 0.8486 | 0 | 0 | 30 |
| C0S | 1012 | 46.46 | 0.8482 | 0 | 0 | 29 |
| C7 | 1012 | 47.36 | 0.8480 | 0 | 1 | 30 |
| C3L | 1012 | 47.53 | 0.8517 | 0 | 1 | 29 |
| E4-A | 1012 | 45.20 | 0.8247 | — | — | — |

## Gemma-4-31B

| Cond | n | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|---|
| C3L | 1012 | 50.72 | 0.8638 | 0 | 1 | 29 |
| C3L-T | 1012 | 51.11 | 0.8665 | 1 | 1 | 1111 |
| E4-AT | 1012 | 51.58 | 0.8673 | — | — | — |

## Agent behaviour

| Model | Cond | ep w/ calls | calls/ep | rounds/ep | finish | final words | finals >200w | think chars mean |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-9B | E4-A | 350/1012 | 5.4 | 2.4 | budget_forced:62, final:950 | 29 | 10 | None |
| Gemma-4-31B | E4-AT | 996/1012 | 7.1 | 3.7 | budget_forced:115, final:897 | 22 | 0 | 7788 |

## Paired bootstrap contrasts (chrF++, n_boot=10000)

| Model | Contrast | n | Δ [95% CI] | p |
|---|---|---|---|---|
| Ministral-3-8B | C0S − C0 (no-preamble directive) | 1012 | +13.05 [+12.65, +13.45] ✱ | 0.0000 |
| Ministral-3-8B | C7 − C0 (full pipeline) | 1012 | +8.79 [+8.14, +9.47] ✱ | 0.0000 |
| Ministral-3-8B | C3L − C0 (lemma-keyed dict) | 1012 | +13.06 [+12.45, +13.67] ✱ | 0.0000 |
| Ministral-3-8B | C7 − C0S (full pipeline vs C0-strict) | 1012 | -4.26 [-4.96, -3.53] ✱ | 0.0000 |
| Ministral-3-8B | C3L − C0S (lemma dict vs C0-strict) | 1012 | +0.01 [-0.63, +0.67] | 0.9698 |
| Ministral-3-8B | C3L − C7 (lemma dict vs full pipeline) | 1012 | +4.27 [+3.55, +4.97] ✱ | 0.0000 |
| Gemma-4-E2B | C0S − C0 (no-preamble directive) | 1012 | +17.37 [+16.90, +17.85] ✱ | 0.0000 |
| Gemma-4-E2B | C7 − C0 (full pipeline) | 1012 | +18.53 [+18.05, +19.02] ✱ | 0.0000 |
| Gemma-4-E2B | C3L − C0 (lemma-keyed dict) | 1012 | +19.72 [+19.22, +20.23] ✱ | 0.0000 |
| Gemma-4-E2B | C7 − C0S (full pipeline vs C0-strict) | 1012 | +1.16 [+0.71, +1.62] ✱ | 0.0000 |
| Gemma-4-E2B | C3L − C0S (lemma dict vs C0-strict) | 1012 | +2.35 [+1.90, +2.80] ✱ | 0.0000 |
| Gemma-4-E2B | C3L − C7 (lemma dict vs full pipeline) | 1012 | +1.19 [+0.84, +1.53] ✱ | 0.0000 |
| Qwen3.5-9B | C0S − C0 (no-preamble directive) | 1012 | +0.26 [-0.06, +0.64] | 0.1276 |
| Qwen3.5-9B | C7 − C0 (full pipeline) | 1012 | +1.15 [+0.66, +1.67] ✱ | 0.0000 |
| Qwen3.5-9B | C3L − C0 (lemma-keyed dict) | 1012 | +1.32 [+0.86, +1.82] ✱ | 0.0000 |
| Qwen3.5-9B | C7 − C0S (full pipeline vs C0-strict) | 1012 | +0.89 [+0.45, +1.34] ✱ | 0.0000 |
| Qwen3.5-9B | C3L − C0S (lemma dict vs C0-strict) | 1012 | +1.07 [+0.65, +1.50] ✱ | 0.0000 |
| Qwen3.5-9B | C3L − C7 (lemma dict vs full pipeline) | 1012 | +0.18 [-0.15, +0.50] | 0.2810 |
| Qwen3.5-9B | E4-A − C0 (agency) | 1012 | -1.01 [-1.83, -0.18] ✱ | 0.0156 |
| Qwen3.5-9B | E4-A − C3L (pull vs best push) | 1012 | -2.33 [-3.12, -1.58] ✱ | 0.0000 |
| Gemma-4-31B | E4-AT − C3L (thinking pull vs best push) | 1012 | +0.86 [+0.50, +1.23] ✱ | 0.0000 |
| Gemma-4-31B | C3L-T − C3L (thinking on static push) | 1012 | +0.38 [+0.03, +0.73] ✱ | 0.0324 |
| Gemma-4-31B | E4-AT − C3L-T (thinking pull vs thinking push) | 1012 | +0.48 [+0.10, +0.86] ✱ | 0.0144 |

## Dictionary hard coverage (devtest analysis)

- content tokens: 17982
- dictionary hits: 14596 (hard coverage **81.2%**)
- advisory spelling-near tokens: 1574
- dev reference hard coverage: **80.4%** (17159 content tokens)

