
## Big-model study — Qwen3.5-27B and Gemma-4-31B (C0/C7/C3L/E4-A/E4-AT)

### Quality

| Model | Cond | chrF++ | COMET |
|---|---|---|---|
| Qwen3.5-27B | C0 | 51.03 | 0.8723 |
| Qwen3.5-27B | C7 | 51.95 | 0.8706 |
| Qwen3.5-27B | C3L | 52.24 | 0.8733 |
| Qwen3.5-27B | E4-A | 47.42 | 0.8425 |
| Qwen3.5-27B | E4-AT | 30.67 | 0.8297 |
| Gemma-4-31B | C0 | 50.20 | 0.8556 |
| Gemma-4-31B | C7 | 50.88 | 0.8628 |
| Gemma-4-31B | C3L | 51.17 | 0.8648 |
| Gemma-4-31B | E4-A | 50.81 | 0.8606 |
| Gemma-4-31B | E4-AT | 52.28 | 0.8688 |

### Contrasts (paired bootstrap, chrF++)

| Model | Contrast | Δ [95% CI] | p |
|---|---|---|---|
| Qwen3.5-27B | C7 − C0 (full pipeline) | +0.92 [+0.46, +1.37] ✱ | 0.0004 |
| Qwen3.5-27B | C3L − C0 (lemma-keyed glosses) | +1.21 [+0.78, +1.62] ✱ | 0.0000 |
| Qwen3.5-27B | E4-A − C0 (agency) | -3.61 [-4.81, -2.50] ✱ | 0.0000 |
| Qwen3.5-27B | E4-AT − C0 (thinking agent) | -20.36 [-23.19, -17.25] ✱ | 0.0000 |
| Qwen3.5-27B | E4-A − C3L (pull vs best push) | -4.82 [-5.95, -3.74] ✱ | 0.0000 |
| Qwen3.5-27B | E4-AT − C3L (thinking pull vs best push) | -21.57 [-24.41, -18.45] ✱ | 0.0000 |
| Qwen3.5-27B | E4-AT − E4-A (thinking effect in agent mode) | -16.75 [-19.65, -13.53] ✱ | 0.0000 |
| Gemma-4-31B | C7 − C0 (full pipeline) | +0.67 [+0.17, +1.21] ✱ | 0.0056 |
| Gemma-4-31B | C3L − C0 (lemma-keyed glosses) | +0.97 [+0.47, +1.47] ✱ | 0.0000 |
| Gemma-4-31B | E4-A − C0 (agency) | +0.61 [-0.09, +1.27] | 0.0872 |
| Gemma-4-31B | E4-AT − C0 (thinking agent) | +2.08 [+1.50, +2.65] ✱ | 0.0000 |
| Gemma-4-31B | E4-A − C3L (pull vs best push) | -0.36 [-0.94, +0.19] | 0.2024 |
| Gemma-4-31B | E4-AT − C3L (thinking pull vs best push) | +1.11 [+0.64, +1.57] ✱ | 0.0000 |
| Gemma-4-31B | E4-AT − E4-A (thinking effect in agent mode) | +1.48 [+0.84, +2.11] ✱ | 0.0000 |

### Agent behavior

| Model | Cond | ep w/ calls | calls/ep | rounds/ep | budget-forced | final words p50/p95 | finals >200w | think chars mean/p95 |
|---|---|---|---|---|---|---|---|---|
| Qwen3.5-27B | E4-A | 997/997 | 20.3 | 6.5 | 470 | 22/118 | 17 | None/None |
| Qwen3.5-27B | E4-AT | 997/997 | 15.3 | 5.3 | 684 | 21/528 | 91 | None/None |
| Gemma-4-31B | E4-A | 992/997 | 19.6 | 5.6 | 355 | 21/38 | 1 | 76/126.0 |
| Gemma-4-31B | E4-AT | 980/997 | 6.8 | 3.7 | 116 | 21/36 | 0 | 7541/16489.39999999999 |

### Tool mix (calls per episode)

| Model | Cond | word_list | gloss | lemma | near_matches | features | syntax | total calls/ep | addressing |
|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-27B | E4-A | 1.0 | 13.55 | 2.64 | 1.45 | 1.29 | 0.34 | 20.3 | token_id:17611, word:1268 |
| Qwen3.5-27B | E4-AT | 1.0 | 10.72 | 1.97 | 0.81 | 0.49 | 0.3 | 15.3 | token_id:12069, word:1873 |
| Gemma-4-31B | E4-A | 0.99 | 12.79 | 2.66 | 1.08 | 1.72 | 0.34 | 19.6 | token_id:16843, word:1351 |
| Gemma-4-31B | E4-AT | 0.98 | 4.16 | 0.72 | 0.34 | 0.24 | 0.35 | 6.8 | token_id:5330, word:117 |

### Tool mix (raw call counts)

| Model | Cond | get_word_list | get_gloss | get_lemma | get_near_matches | get_features | get_syntax |
|---|---|---|---|---|---|---|---|
| Qwen3.5-27B | E4-A | 997 | 13514 | 2635 | 1443 | 1287 | 342 |
| Qwen3.5-27B | E4-AT | 997 | 10687 | 1961 | 810 | 484 | 296 |
| Gemma-4-31B | E4-A | 992 | 12756 | 2650 | 1072 | 1716 | 342 |
| Gemma-4-31B | E4-AT | 980 | 4152 | 717 | 341 | 237 | 345 |

### Gemma-4 scaling ladder (chrF++, FLORES dev)

| Model | C0 | C3L | E4-A | E4-AT | best cell |
|---|---|---|---|---|---|
| Gemma-4-E4B | 25.71 | 42.86 | 38.12 | 41.34 | C3L |
| Gemma-4-12B | 45.62 | 47.45 | 47.12 | 47.44 | C3L |
| **Gemma-4-31B** | 50.20 | 51.17 | 50.81 | 52.28 | **E4-AT** |
