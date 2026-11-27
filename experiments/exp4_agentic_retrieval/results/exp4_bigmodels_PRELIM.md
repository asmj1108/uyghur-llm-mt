# Big-model study — PRELIMINARY results (partial run)

**Status: Qwen3.5-27B complete (997); Gemma-4-31B E4-AT still running
(768/997).** All Gemma-31B cells are scored on the same 768-episode
contiguous prefix (ids 0–767) — a *time-order* subset, not a quality
selection, so paired contrasts are valid, but Gemma-31B absolute scores are
not directly comparable to the 997-episode table. Re-run
`run_exp4_bigmodels.sh` scoring after the cell completes to finalize.

## Scores

| Model | Cond | chrF++ | COMET |
|---|---|---|---|
| **Qwen3.5-27B** | C0 | 51.03 | 0.8723 |
| | C7 | 51.95 | 0.8706 |
| | **C3L** | **52.24** | **0.8733** |
| | E4-A | 47.42 | 0.8425 |
| | E4-AT | **30.67** | 0.8297 |
| **Gemma-4-31B** *(n=768)* | C0 | 50.77 | 0.8569 |
| | C7 | 51.56 | 0.8642 |
| | C3L | 51.81 | 0.8663 |
| | E4-A | 51.30 | 0.8626 |
| | **E4-AT** | **52.65** | **0.8701** |

## Contrasts (paired bootstrap, chrF++)

| Model | Contrast | Δ [95% CI] | p |
|---|---|---|---|
| Qwen3.5-27B | C3L − C0 (glosses) | +1.21 [+0.78, +1.62] ✱ | 0.0000 |
| | C7 − C0 (full pipeline) | +0.92 [+0.46, +1.37] ✱ | 0.0004 |
| | E4-A − C0 (agency) | −3.61 [−4.81, −2.50] ✱ | 0.0000 |
| | E4-AT − C0 (thinking agent) | −20.36 [−23.19, −17.25] ✱ | 0.0000 |
| | E4-A − C3L (pull vs push) | −4.82 [−5.95, −3.74] ✱ | 0.0000 |
| | E4-AT − E4-A (thinking effect) | −16.75 [−19.65, −13.53] ✱ | 0.0000 |
| Gemma-4-31B | C3L − C0 (glosses) | +1.05 [+0.48, +1.65] ✱ | 0.0008 |
| | C7 − C0 (full pipeline) | +0.79 [+0.19, +1.41] ✱ | 0.0120 |
| | E4-A − C0 (agency) | +0.53 [−0.34, +1.34] | 0.2288 |
| | E4-AT − C0 (thinking agent) | +1.89 [+1.18, +2.60] ✱ | 0.0000 |
| | E4-A − C3L (pull vs push) | −0.52 [−1.24, +0.16] | 0.1404 |
| | **E4-AT − C3L (pull vs push)** | **+0.84 [+0.28, +1.36] ✱** | 0.0024 |
| | E4-AT − E4-A (thinking effect) | +1.36 [+0.61, +2.14] ✱ | 0.0000 |

## Finding 1 — Gemma-4-31B is the first model where pull *beats* push

E4-AT (52.65) exceeds the best static prompt C3L (51.81) by **+0.84 ✱**, and
E4-A ties C3L (−0.52 n.s., as at 12B). This breaks the chapter law for the
first time, and it breaks it in the predicted direction: the Gemma line is
where agent-readiness lives (E4B −4.74 ✱ → 12B −0.33 n.s. → 31B
E4-A −0.52 n.s. / E4-AT **+0.84 ✱**).

The mechanism is the 12B mechanism, now paying off: 31B E4-AT *declines*
most tool calls (754/768 engage, but only 6.8 calls/ep vs E4-A's 19.6),
reasons long (7.3k chars mean, p95 16.2k), and uses syntax selectively
(267 calls — the first Gemma to use it at scale). Selective retrieval +
reasoning beats both diligent retrieval and static push.

**Scaling ladder for Gemma (chrF++):**

| Model | C0 | C3L | E4-A | E4-AT | best |
|---|---|---|---|---|---|
| E4B | 25.71 | 42.86 | 38.12 | 41.34 | C3L |
| 12B | 45.62 | 47.45 | 47.12 | 47.44 | tie (all ≈47.4) |
| 31B | 50.77 | 51.81 | 51.30 | **52.65** | **E4-AT** |

Caveat: 31B numbers are on 768 sentences; the ordering (E4-AT > C3L > C7 >
E4-A > C0) is measured paired on identical sentences, so the *ranking* is
trustworthy (31B C0 on this prefix is 50.77 vs 50.20 on full dev — the
prefix is slightly easier, which is why all cells are scored on it).

## Finding 2 — Qwen3.5-27B: agency and thinking both fail, and thinking fails catastrophically

- **E4-A − C3L = −4.82 ✱** — Qwen's family-level agent deficit does *not*
  wash out with scale (9B −4.76 ✱, 27B −4.82 ✱: identical). Qwen works the
  tools hard (20.3 calls/ep) and 470/997 episodes hit the call cap.
- **E4-AT = 30.67**, i.e. **−16.75 ✱** below even E4-A and −20.36 ✱ below
  C0. The chrF/COMET discordance (30.67 vs 0.83 COMET) is diagnostic:
  **median final is 21 words (normal) but 91 episodes exceed 200 words**
  (max 2,599) — reasoning and meta-commentary bleed into the final answer
  ("The syntax output seems a bit confusing. Let me re-analyze the sentence
  structure based on the words: ..."). Same failure mode as Qwen-9B E4-AT
  (−27.03 ✱), now reproduced at 27B: it is a *family* pathology, not a
  size limitation. 684/997 episodes were budget-forced.
- Qwen-27B's static C3L (52.24) remains its best cell — and the best score
  measured in the entire thesis so far.

## Consequence for the thesis (presentable now)

1. **C3L is the best prompt for Qwen at every scale** (9B 48.32, 27B 52.24)
   and agentic pull is persistently unusable for that family.
2. **For Gemma, the recommendation becomes scale-dependent**: static C3L up
   to 12B; from 31B, agentic retrieval with thinking is significantly
   better (+0.84 ✱). This is the cleanest evidence in the thesis that the
   "pull vs push" verdict is a *model property*, not a design property.
3. Exp5's substitution finding is confirmed cross-sectionally: for Gemma,
   thinking and retrieval are the same resource — combining them (E4-AT) is
   where the gain is, but only once the model is competent enough to use
   both selectively.

## What remains

- Gemma-31B E4-AT: 229 episodes (ids 768–996) still generating.
- After completion: re-run step 5 of `run_exp4_bigmodels.sh` for the
  full-997 table; the contrasts above should be re-verified (direction is
  expected to hold; magnitudes may shift ~0.2).
