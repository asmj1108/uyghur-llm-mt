# Exp 5 follow-up — C0S-T (zero-shot thinking with Rule 4)

Scored on FLORES dev (997 sentences) for Gemma-4-E4B and Gemma-4-31B. C0S-T = exact C0S prompt + `enable_thinking=True` + recommended sampling (t=0.6, top_p=0.95, top_k=20), `max_tokens=16384`, Gemma `<channel|>` thought-channel split. Existing cells (C0S, C3L, C3L-T, E4-A, E4-AT) are read in place and never rewritten.

## Quality

| Model | Cond | chrF++ | COMET |
|---|---|---|---|
| Gemma-4-E4B | C0S | 41.94 | 0.8043 |
| Gemma-4-E4B | C0S-T | 42.34 | 0.8064 |
| Gemma-4-E4B | C3L | 42.86 | 0.8078 |
| Gemma-4-E4B | C3L-T | 42.29 | 0.8080 |
| Gemma-4-E4B | E4-A | 38.12 | 0.7731 |
| Gemma-4-E4B | E4-AT | 41.34 | 0.7926 |
| Gemma-4-31B | C0S | 50.96 | 0.8622 |
| Gemma-4-31B | C0S-T | 52.59 | 0.8715 |
| Gemma-4-31B | C3L | 51.17 | 0.8648 |
| Gemma-4-31B | C3L-T | 51.76 | 0.8680 |
| Gemma-4-31B | E4-A | 50.81 | 0.8606 |
| Gemma-4-31B | E4-AT | 52.28 | 0.8688 |

## Contrasts (exact paired bootstrap, chrF++, n_boot=10000, seed=12345)

| Model | Contrast | Δ [95% CI] | p |
|---|---|---|---|
| Gemma-4-E4B | C0S-T − C0S (thinking on zero-shot strict) | +0.40 [-0.07, +0.86] | 0.0966 |
| Gemma-4-E4B | C3L-T − C0S-T (gloss push under thinking) | -0.05 [-0.55, +0.46] | 0.8654 |
| Gemma-4-E4B | C3L-T − C3L (thinking on the lean push) | -0.56 [-0.99, -0.14] ✱ | 0.0096 |
| Gemma-4-E4B | E4-AT − C0S-T (thinking agent vs thinking baseline) | -1.00 [-1.49, -0.52] ✱ | 0.0002 |
| Gemma-4-E4B | E4-AT − C3L-T (thinking pull vs thinking push) | -0.96 [-1.39, -0.52] ✱ | 0.0002 |
| Gemma-4-E4B | DID [C3L-T−C0S-T]−[C3L−C0S] (clean thinking×gloss interaction) | -0.96 [-1.53, -0.38] ✱ | 0.0014 |
| Gemma-4-31B | C0S-T − C0S (thinking on zero-shot strict) | +1.63 [+1.20, +2.04] ✱ | 0.0000 |
| Gemma-4-31B | C3L-T − C0S-T (gloss push under thinking) | -0.82 [-1.27, -0.37] ✱ | 0.0006 |
| Gemma-4-31B | C3L-T − C3L (thinking on the lean push) | +0.59 [+0.21, +0.98] ✱ | 0.0034 |
| Gemma-4-31B | E4-AT − C0S-T (thinking agent vs thinking baseline) | -0.30 [-0.80, +0.15] | 0.2064 |
| Gemma-4-31B | E4-AT − C3L-T (thinking pull vs thinking push) | +0.52 [+0.06, +0.96] ✱ | 0.0296 |
| Gemma-4-31B | DID [C3L-T−C0S-T]−[C3L−C0S] (clean thinking×gloss interaction) | -1.04 [-1.53, -0.53] ✱ | 0.0002 |

## Thinking diagnostics & register

Answered rate, length-caps and loops over answered episodes. Reasoning chars: static thinking `reasoning` on answered episodes, or E4-AT `think_chars`; non-thinking cells have no reasoning text. `>200w` = final word count > 200. `meta-answers` = multi-option/meta-formatted final (newline, explicit numbered options, or a meta preamble introducing alternatives). Agentic cells have no `answered` field (absence = normal final, Exp2/3 legacy convention); their len-capped count is the sum of `n_length_caps`.

| Model | Cond | n | answered | len-capped | loops reason/answer | reasoning chars mean/p50/p95/max | >200w finals | meta-answers |
|---|---|---|---|---|---|---|---|---|---|
| Gemma-4-E4B | C0S | 997 | 100.0% | 0 | —/0 | — | 0 | 0 |
| Gemma-4-E4B | C0S-T | 997 | 99.7% | 0 | 0/0 | 1566/1678/2689.3/4053 | 0 | 1 |
| Gemma-4-E4B | C3L | 997 | 100.0% | 0 | —/0 | — | 0 | 0 |
| Gemma-4-E4B | C3L-T | 997 | 100.0% | 0 | 0/0 | 2842/2850/3890.2/6650 | 0 | 0 |
| Gemma-4-E4B | E4-A | 997 | 100.0% | 0 | —/0 | — | 17 | 42 |
| Gemma-4-E4B | E4-AT | 997 | 100.0% | 0 | —/0 | 8263/7781/14565.8/18605 | 0 | 3 |
| Gemma-4-31B | C0S | 997 | 100.0% | 0 | —/0 | — | 0 | 0 |
| Gemma-4-31B | C0S-T | 997 | 100.0% | 0 | 12/0 | 2644/2199/5090.8/24127 | 0 | 0 |
| Gemma-4-31B | C3L | 997 | 100.0% | 0 | —/0 | — | 0 | 0 |
| Gemma-4-31B | C3L-T | 997 | 99.8% | 2 | 6/0 | 3181/2802/6052.8/21048 | 0 | 0 |
| Gemma-4-31B | E4-A | 997 | 100.0% | 1 | —/0 | — | 1 | 19 |
| Gemma-4-31B | E4-AT | 997 | 100.0% | 25 | —/0 | 7541/6448/16489.4/30506 | 0 | 4 |

## Answered gloss-citation rate

Targets = first-sense keyword + Latin lemma of every dictionary-covered content token (same definition as score_exp5.py); answered episodes with reasoning only. C0S-T is the never-shown baseline for the same targets; C3L-T is the pushed cell. E4-AT does not persist reasoning text.

| Model | Cond | answered eps w/ reasoning | citation rate | distinct cites | cited & in final |
|---|---|---|---|---|---|
| Gemma-4-E4B | C0S | — | — | — | — |
| Gemma-4-E4B | C0S-T | 994 | 0.887 | 4.0 | 0.865 |
| Gemma-4-E4B | C3L | — | — | — | — |
| Gemma-4-E4B | C3L-T | 997 | 0.995 | 7.6 | 0.925 |
| Gemma-4-E4B | E4-A | — | — | — | — |
| Gemma-4-E4B | E4-AT | — | — | — | — |
| Gemma-4-31B | C0S | — | — | — | — |
| Gemma-4-31B | C0S-T | 997 | 0.991 | 6.9 | 0.867 |
| Gemma-4-31B | C3L | — | — | — | — |
| Gemma-4-31B | C3L-T | 995 | 0.999 | 10.5 | 0.892 |
| Gemma-4-31B | E4-A | — | — | — | — |
| Gemma-4-31B | E4-AT | — | — | — | — |
