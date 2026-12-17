
## Exp 5 follow-up — Gemma-4-31B static thinking (C0-T, C3L-T) + agentic cells

| Cond | chrF++ | COMET |
|---|---|---|
| C0 | 50.20 | 0.8556 |
| C3L | 51.17 | 0.8648 |
| C0-T | 45.54 | 0.8337 |
| C3L-T | 51.76 | 0.8680 |
| E4-A | 50.81 | 0.8606 |
| E4-AT | 52.28 | 0.8688 |

### Contrasts (paired bootstrap, chrF++, n_boot=10000)

| Contrast | Δ [95% CI] | p |
|---|---|---|
| E4-AT − C3L-T (thinking pull vs thinking push) | +0.52 [+0.06, +0.96] ✱ | 0.0296 |
| E4-AT − C0-T (thinking agent vs thinking baseline) | +6.74 [+5.63, +7.82] ✱ | 0.0000 |
| C3L-T − C3L (thinking on the lean push) | +0.59 [+0.21, +0.98] ✱ | 0.0034 |
| C0-T − C0 (thinking on the baseline) | -4.66 [-5.73, -3.57] ✱ | 0.0000 |
| E4-AT − E4-A (thinking effect in agent mode) | +1.48 [+0.86, +2.11] ✱ | 0.0000 |
| DID [C3L-T−C0-T]−[C3L−C0] | +5.25 [+4.14, +6.37] ✱ | 0.0000 |

### Thinking behavior (arm T; answered episodes = thought channel closed inside max_tokens)

| Cond | n | answered | len-capped | loops reason/answer (ans.) | reasoning chars mean/p50/p95/max (ans.) |
|---|---|---|---|---|---|
| C0-T | 997 | 99.7% | 3 | 2/0 | 2589/2332/4121.0/24754 |
| C3L-T | 997 | 99.8% | 2 | 6/0 | 3181/2802/6052.8/21048 |

### Gloss citations in reasoning (arm T, answered episodes; targets = first-sense keyword + Latin lemma of every dict-covered token)

| Cond | answered eps w/ reasoning | citation rate | distinct cites | cited & in final |
|---|---|---|---|---|
| C0-T | 994 | 0.996 | 7.1 | 0.877 |
| C3L-T | 995 | 0.999 | 10.5 | 0.892 |
