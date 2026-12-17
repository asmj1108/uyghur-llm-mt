
## Clean E4-AS controls — Gemma-4-E4B (fixed) + Gemma-4-31B

### Quality

| Model | Cond | chrF++ | COMET |
|---|---|---|---|
| Gemma-4-E4B | C3L | 42.86 | 0.8078 |
| Gemma-4-E4B | E4-A | 38.12 | 0.7731 |
| Gemma-4-E4B | E4-AS | 39.66 | 0.7803 |
| Gemma-4-E4B | E4-AT | 41.34 | 0.7926 |
| Gemma-4-31B | C3L | 51.17 | 0.8648 |
| Gemma-4-31B | E4-A | 50.81 | 0.8606 |
| Gemma-4-31B | E4-AS | 51.04 | 0.8605 |
| Gemma-4-31B | E4-AT | 52.28 | 0.8688 |

### Contrasts (paired bootstrap, chrF++, n_boot=10000)

| Model | Contrast | Δ [95% CI] | p |
|---|---|---|---|
| Gemma-4-E4B | E4-AS − E4-A (sampling change, thinking OFF) | +1.54 [+0.81, +2.32] ✱ | 0.0000 |
| Gemma-4-E4B | E4-AT − E4-AS (clean thinking effect) | +1.68 [+1.16, +2.19] ✱ | 0.0000 |
| Gemma-4-E4B | E4-AS − C3L (sampling decode vs lean push) | -3.19 [-3.71, -2.69] ✱ | 0.0000 |
| Gemma-4-E4B | E4-AT − C3L (thinking pull vs lean push) | -1.52 [-1.96, -1.07] ✱ | 0.0000 |
| Gemma-4-E4B | E4-AT − E4-A (confounded contrast, for reference) | +3.22 [+2.41, +4.09] ✱ | 0.0000 |
| Gemma-4-31B | E4-AS − E4-A (sampling change, thinking OFF) | +0.23 [-0.26, +0.73] | 0.3596 |
| Gemma-4-31B | E4-AT − E4-AS (clean thinking effect) | +1.25 [+0.73, +1.76] ✱ | 0.0000 |
| Gemma-4-31B | E4-AS − C3L (sampling decode vs lean push) | -0.13 [-0.58, +0.30] | 0.5480 |
| Gemma-4-31B | E4-AT − C3L (thinking pull vs lean push) | +1.11 [+0.64, +1.56] ✱ | 0.0000 |
| Gemma-4-31B | E4-AT − E4-A (confounded contrast, for reference) | +1.48 [+0.86, +2.11] ✱ | 0.0000 |

### Agent behavior

| Model | Cond | ep w/ calls | calls/ep | rounds/ep | finish | empty finals | final words mean/p95 |
|---|---|---|---|---|---|---|---|
| Gemma-4-E4B | E4-A | 184/997 | 1.5 | 2.5 | final:997 | 0 | 27.3/41 |
| Gemma-4-E4B | E4-AS | 211/997 | 1.7 | 2.6 | budget_forced:47, final:950 | 0 | 23.4/38 |
| Gemma-4-E4B | E4-AT | 967/997 | 7.8 | 5.6 | budget_forced:204, final:793 | 0 | 23.1/37 |
| Gemma-4-31B | E4-A | 992/997 | 19.6 | 5.6 | budget_forced:355, final:642 | 0 | 24.2/38 |
| Gemma-4-31B | E4-AS | 992/997 | 15.5 | 4.3 | budget_forced:747, final:250 | 0 | 23.2/37 |
| Gemma-4-31B | E4-AT | 980/997 | 6.8 | 3.7 | budget_forced:116, final:881 | 0 | 22.1/36 |

### Think-channel leak check (thinking-OFF cells E4-A / E4-AS must be 0; legacy row = the pre-fix Gemma-4-E4B E4-AS cell)

| Cell | n | think_chars>0 | think_chars mean | max | translations w/ channel syntax |
|---|---|---|---|---|---|
| Gemma-4-E4B / E4-A | 997 | 0 | 0.0 | 0 | 17 |
| Gemma-4-E4B / E4-AS | 997 | 79 | 148.9 | 4175 | 0 |
| Gemma-4-E4B / E4-AT | 997 | 997 | 8263.4 | 18605 | 0 |
| Gemma-4-E4B / E4-AS (legacy) | 997 | 74 | 135.5 | 4307 | 0 |
| Gemma-4-31B / E4-A | 997 | 992 | 75.6 | 126 | 0 |
| Gemma-4-31B / E4-AS | 997 | 992 | 45.5 | 126 | 0 |
| Gemma-4-31B / E4-AT | 997 | 997 | 7541.2 | 30506 | 0 |

**Leak check verdict (new E4-AS cells):** FAIL — leaking cells: Gemma-4-E4B/E4-AS, Gemma-4-31B/E4-AS

Note: E4-A rows of Gemma-4-31B (and the legacy Gemma-4-E4B E4-AS row above) were generated BEFORE the agent_loop enable_thinking fix and are reported for reference only; they are not re-scored or overwritten by this run.
