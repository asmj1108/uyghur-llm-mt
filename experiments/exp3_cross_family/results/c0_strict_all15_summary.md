# C0-strict (C0S) — FLORES dev (997 sentences), 15 dense models

C0S = the exact C0 prompt plus ONLY the directive `Provide only the final fluent English translation without conversational preamble.` (the same line every C1–C7 prompt already carries). Scored against the existing dev cells (C0, C1, C7, C3L where they exist). `preamble` counts outputs starting with a conversational opener, after normalising `’` → `'`.

## Qwen3.5

| Model | Cond | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|---|
| Qwen3.5-0.8B | C0 | 23.39 | 0.6106 | 26 | 0 | 49 |
| Qwen3.5-0.8B | C0S | 23.96 | 0.6091 | 25 | 0 | 47 |
| Qwen3.5-0.8B | C7 | 26.50 | 0.6520 | 14 | 0 | 37 |
| Qwen3.5-2B | C0 | 35.29 | 0.7531 | 6 | 0 | 35 |
| Qwen3.5-2B | C0S | 35.18 | 0.7509 | 6 | 0 | 34 |
| Qwen3.5-2B | C7 | 36.64 | 0.7624 | 1 | 0 | 29 |
| Qwen3.5-4B | C0 | 44.58 | 0.8355 | 0 | 1 | 29 |
| Qwen3.5-4B | C0S | 44.87 | 0.8362 | 0 | 1 | 28 |
| Qwen3.5-4B | C7 | 45.48 | 0.8382 | 0 | 1 | 29 |
| Qwen3.5-9B | C0 | 47.65 | 0.8543 | 0 | 1 | 28 |
| Qwen3.5-9B | C0S | 47.75 | 0.8556 | 0 | 1 | 28 |
| Qwen3.5-9B | C7 | 47.71 | 0.8513 | 0 | 1 | 29 |
| Qwen3.5-9B | C3L | 48.32 | 0.8575 | 0 | 1 | 28 |
| Qwen3.5-27B | C0 | 51.03 | 0.8723 | 0 | 0 | 28 |
| Qwen3.5-27B | C0S | 51.54 | 0.8736 | 0 | 0 | 27 |
| Qwen3.5-27B | C7 | 51.95 | 0.8706 | 0 | 1 | 28 |
| Qwen3.5-27B | C3L | 52.24 | 0.8733 | 0 | 1 | 28 |

## Llama 3

| Model | Cond | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|---|
| Llama-3.2-1B | C0 | 13.58 | 0.4530 | 14 | 245 | 54 |
| Llama-3.2-1B | C0S | 17.43 | 0.4832 | 26 | 1 | 56 |
| Llama-3.2-1B | C1 | 13.04 | 0.4233 | 163 | 0 | 262 |
| Llama-3.2-1B | C7 | 11.70 | 0.3930 | 621 | 8 | 391 |
| Llama-3.2-3B | C0 | 19.15 | 0.4523 | 17 | 697 | 235 |
| Llama-3.2-3B | C0S | 26.40 | 0.6223 | 5 | 0 | 36 |
| Llama-3.2-3B | C1 | 23.19 | 0.6036 | 18 | 0 | 42 |
| Llama-3.2-3B | C7 | 21.65 | 0.5784 | 72 | 10 | 116 |
| Llama-3.1-8B | C0 | 32.04 | 0.6403 | 9 | 5 | 120 |
| Llama-3.1-8B | C0S | 41.79 | 0.7967 | 0 | 0 | 29 |
| Llama-3.1-8B | C7 | 36.56 | 0.6989 | 3 | 2 | 55 |
| Llama-3.1-8B | C3L | 37.06 | 0.7078 | 3 | 1 | 57 |

## Ministral 3

| Model | Cond | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|---|
| Ministral-3-3B | C0 | 14.83 | 0.4700 | 33 | 997 | 282 |
| Ministral-3-3B | C0S | 23.13 | 0.5928 | 2 | 97 | 47 |
| Ministral-3-3B | C7 | 18.92 | 0.5472 | 33 | 44 | 200 |
| Ministral-3-8B | C0 | 16.70 | 0.4904 | 47 | 986 | 319 |
| Ministral-3-8B | C0S | 29.98 | 0.6859 | 0 | 12 | 39 |
| Ministral-3-8B | C1 | 28.22 | 0.6585 | 2 | 2 | 60 |
| Ministral-3-8B | C7 | 25.65 | 0.6471 | 37 | 8 | 135 |
| Ministral-3-8B | C3L | 29.60 | 0.6863 | 13 | 3 | 81 |
| Ministral-3-14B | C0 | 17.17 | 0.4961 | 49 | 991 | 315 |
| Ministral-3-14B | C0S | 30.66 | 0.6976 | 0 | 9 | 38 |
| Ministral-3-14B | C7 | 29.54 | 0.6945 | 13 | 1 | 92 |

## Gemma 4

| Model | Cond | chrF++ | COMET | len-cap | preamble | avg out tok |
|---|---|---|---|---|---|---|
| Gemma-4-E2B | C0 | 16.48 | 0.4935 | 75 | 33 | 376 |
| Gemma-4-E2B | C0S | 34.07 | 0.7236 | 1 | 0 | 28 |
| Gemma-4-E2B | C1 | 34.27 | 0.7124 | 0 | 0 | 28 |
| Gemma-4-E2B | C7 | 35.42 | 0.7312 | 0 | 0 | 28 |
| Gemma-4-E2B | C3L | 36.79 | 0.7475 | 0 | 0 | 28 |
| Gemma-4-E4B | C0 | 25.71 | 0.6341 | 2 | 318 | 193 |
| Gemma-4-E4B | C0S | 41.94 | 0.8043 | 0 | 0 | 27 |
| Gemma-4-E4B | C7 | 41.84 | 0.7961 | 0 | 0 | 29 |
| Gemma-4-E4B | C3L | 42.86 | 0.8078 | 0 | 0 | 29 |
| Gemma-4-12B | C0 | 45.62 | 0.8253 | 0 | 3 | 31 |
| Gemma-4-12B | C0S | 46.24 | 0.8327 | 0 | 1 | 28 |
| Gemma-4-12B | C7 | 46.69 | 0.8350 | 0 | 1 | 29 |
| Gemma-4-12B | C3L | 47.45 | 0.8412 | 0 | 1 | 28 |
| Gemma-4-31B | C0 | 50.20 | 0.8556 | 0 | 1 | 30 |
| Gemma-4-31B | C0S | 50.96 | 0.8622 | 0 | 1 | 27 |
| Gemma-4-31B | C7 | 50.88 | 0.8628 | 0 | 1 | 28 |
| Gemma-4-31B | C3L | 51.17 | 0.8648 | 0 | 1 | 28 |

## Paired bootstrap contrasts (chrF++, n_boot=10000, seed=12345)

| Model | Contrast | Δ [95% CI] | p |
|---|---|---|---|
| Qwen3.5-0.8B | C0S − C0 (no-preamble directive) | +0.56 [-0.29, +1.43] | 0.1978 |
| Qwen3.5-0.8B | C7 − C0S (full pipeline vs C0-strict) | +2.54 [+1.58, +3.52] ✱ | 0.0000 |
| Qwen3.5-2B | C0S − C0 (no-preamble directive) | -0.11 [-0.78, +0.51] | 0.7288 |
| Qwen3.5-2B | C7 − C0S (full pipeline vs C0-strict) | +1.46 [+0.73, +2.23] ✱ | 0.0000 |
| Qwen3.5-4B | C0S − C0 (no-preamble directive) | +0.29 [+0.01, +0.57] ✱ | 0.0452 |
| Qwen3.5-4B | C7 − C0S (full pipeline vs C0-strict) | +0.61 [+0.10, +1.10] ✱ | 0.0196 |
| Qwen3.5-9B | C0S − C0 (no-preamble directive) | +0.10 [-0.16, +0.36] | 0.4332 |
| Qwen3.5-9B | C7 − C0S (full pipeline vs C0-strict) | -0.04 [-0.51, +0.42] | 0.8616 |
| Qwen3.5-9B | C3L − C0S (lemma dict vs C0-strict) | +0.57 [+0.14, +1.00] ✱ | 0.0080 |
| Qwen3.5-27B | C0S − C0 (no-preamble directive) | +0.51 [+0.26, +0.77] ✱ | 0.0000 |
| Qwen3.5-27B | C7 − C0S (full pipeline vs C0-strict) | +0.41 [-0.03, +0.86] | 0.0632 |
| Qwen3.5-27B | C3L − C0S (lemma dict vs C0-strict) | +0.70 [+0.29, +1.11] ✱ | 0.0010 |
| Llama-3.2-1B | C0S − C0 (no-preamble directive) | +3.85 [+3.19, +4.51] ✱ | 0.0000 |
| Llama-3.2-1B | C7 − C0S (full pipeline vs C0-strict) | -5.73 [-6.28, -5.16] ✱ | 0.0000 |
| Llama-3.2-1B | C1 − C0S (roles vs C0-strict) | -4.39 [-4.97, -3.80] ✱ | 0.0000 |
| Llama-3.2-3B | C0S − C0 (no-preamble directive) | +7.25 [+6.67, +7.82] ✱ | 0.0000 |
| Llama-3.2-3B | C7 − C0S (full pipeline vs C0-strict) | -4.75 [-5.64, -3.88] ✱ | 0.0000 |
| Llama-3.2-3B | C1 − C0S (roles vs C0-strict) | -3.21 [-3.99, -2.45] ✱ | 0.0000 |
| Llama-3.1-8B | C0S − C0 (no-preamble directive) | +9.75 [+8.97, +10.52] ✱ | 0.0000 |
| Llama-3.1-8B | C7 − C0S (full pipeline vs C0-strict) | -5.23 [-5.87, -4.59] ✱ | 0.0000 |
| Llama-3.1-8B | C3L − C0S (lemma dict vs C0-strict) | -4.73 [-5.41, -4.05] ✱ | 0.0000 |
| Ministral-3-3B | C0S − C0 (no-preamble directive) | +8.30 [+7.97, +8.63] ✱ | 0.0000 |
| Ministral-3-3B | C7 − C0S (full pipeline vs C0-strict) | -4.21 [-4.69, -3.71] ✱ | 0.0000 |
| Ministral-3-8B | C0S − C0 (no-preamble directive) | +13.29 [+12.87, +13.72] ✱ | 0.0000 |
| Ministral-3-8B | C7 − C0S (full pipeline vs C0-strict) | -4.33 [-5.08, -3.59] ✱ | 0.0000 |
| Ministral-3-8B | C1 − C0S (roles vs C0-strict) | -1.77 [-2.25, -1.30] ✱ | 0.0000 |
| Ministral-3-8B | C3L − C0S (lemma dict vs C0-strict) | -0.38 [-1.06, +0.29] | 0.2684 |
| Ministral-3-14B | C0S − C0 (no-preamble directive) | +13.49 [+13.07, +13.92] ✱ | 0.0000 |
| Ministral-3-14B | C7 − C0S (full pipeline vs C0-strict) | -1.12 [-1.91, -0.33] ✱ | 0.0056 |
| Gemma-4-E2B | C0S − C0 (no-preamble directive) | +17.59 [+17.00, +18.15] ✱ | 0.0000 |
| Gemma-4-E2B | C7 − C0S (full pipeline vs C0-strict) | +1.35 [+0.80, +1.94] ✱ | 0.0000 |
| Gemma-4-E2B | C1 − C0S (roles vs C0-strict) | +0.20 [-0.26, +0.73] | 0.4350 |
| Gemma-4-E2B | C3L − C0S (lemma dict vs C0-strict) | +2.72 [+2.18, +3.33] ✱ | 0.0000 |
| Gemma-4-E4B | C0S − C0 (no-preamble directive) | +16.23 [+15.54, +16.89] ✱ | 0.0000 |
| Gemma-4-E4B | C7 − C0S (full pipeline vs C0-strict) | -0.11 [-0.59, +0.39] | 0.6720 |
| Gemma-4-E4B | C3L − C0S (lemma dict vs C0-strict) | +0.91 [+0.45, +1.38] ✱ | 0.0000 |
| Gemma-4-12B | C0S − C0 (no-preamble directive) | +0.62 [+0.28, +0.98] ✱ | 0.0004 |
| Gemma-4-12B | C7 − C0S (full pipeline vs C0-strict) | +0.45 [-0.02, +0.93] | 0.0630 |
| Gemma-4-12B | C3L − C0S (lemma dict vs C0-strict) | +1.21 [+0.74, +1.68] ✱ | 0.0000 |
| Gemma-4-31B | C0S − C0 (no-preamble directive) | +0.76 [+0.40, +1.13] ✱ | 0.0000 |
| Gemma-4-31B | C7 − C0S (full pipeline vs C0-strict) | -0.08 [-0.52, +0.35] | 0.7198 |
| Gemma-4-31B | C3L − C0S (lemma dict vs C0-strict) | +0.21 [-0.20, +0.63] | 0.3260 |

