# C0-strict (C0S) — FLORES dev (997 sentences)

C0S = the exact C0 prompt plus ONLY the directive `Provide only the final fluent English translation without conversational preamble.` (the same line every C1–C7 prompt already carries). Scored against the existing dev cells.

## Ministral-3-8B

| Cond | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|
| C0 | 16.70 | 0.4904 | 47 | 0 | 319 |
| C0S | 29.98 | 0.6859 | 0 | 0 | 39 |
| C1 | 28.22 | 0.6585 | 2 | 1 | 60 |
| C7 | 25.65 | 0.6471 | 37 | 8 | 135 |
| C3L | 29.60 | 0.6863 | 13 | 3 | 81 |

## Gemma-4-E2B

| Cond | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|
| C0 | 16.48 | 0.4935 | 75 | 33 | 376 |
| C0S | 34.07 | 0.7236 | 1 | 0 | 28 |
| C1 | 34.27 | 0.7124 | 0 | 0 | 28 |
| C7 | 35.42 | 0.7312 | 0 | 0 | 28 |
| C3L | 36.79 | 0.7475 | 0 | 0 | 28 |

## Gemma-4-E4B

| Cond | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|
| C0 | 25.71 | 0.6341 | 2 | 318 | 193 |
| C0S | 41.94 | 0.8043 | 0 | 0 | 27 |
| C7 | 41.84 | 0.7961 | 0 | 0 | 29 |
| C3L | 42.86 | 0.8078 | 0 | 0 | 29 |

## Paired bootstrap contrasts (chrF++, n_boot=10000)

| Model | Contrast | Δ [95% CI] | p |
|---|---|---|---|
| Ministral-3-8B | C0S − C0 (no-preamble directive) | +13.29 [+12.87, +13.72] ✱ | 0.0000 |
| Ministral-3-8B | C7 − C0S (full pipeline vs C0-strict) | -4.33 [-5.08, -3.59] ✱ | 0.0000 |
| Ministral-3-8B | C3L − C0S (lemma dict vs C0-strict) | -0.38 [-1.06, +0.29] | 0.2684 |
| Ministral-3-8B | C7 − C0 (full pipeline vs zero-shot) | +8.96 [+8.26, +9.66] ✱ | 0.0000 |
| Ministral-3-8B | C3L − C7 (lemma dict vs full pipeline) | +3.95 [+3.19, +4.72] ✱ | 0.0000 |
| Ministral-3-8B | C1 − C0S (roles vs C0-strict) | -1.77 [-2.25, -1.30] ✱ | 0.0000 |
| Gemma-4-E2B | C0S − C0 (no-preamble directive) | +17.59 [+17.00, +18.15] ✱ | 0.0000 |
| Gemma-4-E2B | C7 − C0S (full pipeline vs C0-strict) | +1.35 [+0.80, +1.94] ✱ | 0.0000 |
| Gemma-4-E2B | C3L − C0S (lemma dict vs C0-strict) | +2.72 [+2.18, +3.33] ✱ | 0.0000 |
| Gemma-4-E2B | C7 − C0 (full pipeline vs zero-shot) | +18.94 [+18.46, +19.44] ✱ | 0.0000 |
| Gemma-4-E2B | C3L − C7 (lemma dict vs full pipeline) | +1.37 [+1.03, +1.72] ✱ | 0.0000 |
| Gemma-4-E2B | C1 − C0S (roles vs C0-strict) | +0.20 [-0.26, +0.73] | 0.4350 |
| Gemma-4-E4B | C0S − C0 (no-preamble directive) | +16.23 [+15.54, +16.89] ✱ | 0.0000 |
| Gemma-4-E4B | C7 − C0S (full pipeline vs C0-strict) | -0.11 [-0.59, +0.39] | 0.6720 |
| Gemma-4-E4B | C3L − C0S (lemma dict vs C0-strict) | +0.91 [+0.45, +1.38] ✱ | 0.0000 |
| Gemma-4-E4B | C7 − C0 (full pipeline vs zero-shot) | +16.12 [+15.40, +16.83] ✱ | 0.0000 |
| Gemma-4-E4B | C3L − C7 (lemma dict vs full pipeline) | +1.02 [+0.67, +1.35] ✱ | 0.0000 |

