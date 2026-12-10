# Generation 16 report

- Created: 2026-12-08 19:52 UTC
- Parent: `gen015_ed_f_ed_f_g15_stop_after_draft_count4_L23`
- Editors: claude, ed_f; budget 10 passes each; up to 1 candidates each
- Hidden selection subset: 168 reasoning items (nhop 3-6 hops, knk 5-7 people; secret salt, D84)

## Suggested starting points

- **claude**: COUNTING PAST FOUR HOPS. On 5-6-hop chains the parent finishes and names the 4th mentor (36 of 39 finished-wrong answers). Start from the count: where is the number of repeated "the mentor of" formed (generation 15: around layer 14, head 0, exact to 3, compressive beyond) and where is it READ when the model decides how far to walk or restates the question? Use the 270-puzzle bank (chains of 2-16 hops, previous parent) and rs15 to contrast 4, 5 and 6 hops. Test causally whether teacher-forcing the right count (or the right restatement) makes the model walk to the right mentor; only then design an edit that gives it a usable count above 4, or a way to track hops remaining while walking.
- **ed_f**: KNIGHTS AND KNAVES SEARCH AT 6-7 PEOPLE. Your generation-15 stop-after-draft unit removed the re-writing at the end; 35 of 72 6-7-person traces are still cut at 8,192 while finished answers are right 36 of 37. Measure where the tokens go in cut traces (case splits, propagation, contradictions, backtracking, re-checking settled roles, restarted splits) by comparing rs15 traces of this parent with the previous parent and finished with cut traces of the same size, then target the mechanism that makes the search long.

## Forward passes

| editor | pass | type | model | n | headline | seconds |
|---|---|---|---|---|---|---|
| claude | 1 | read | original | 316 | read 316 texts | 1303.8 |
| claude | 2 | read | original | 245 | read 245 texts | 2136.6 |
| claude | 3 | read | edited | 241 | read 241 texts | 1509.6 |
| claude | 4 | read | edited | 241 | read 241 texts | 1278.4 |
| claude | 5 | generate | both | None | read None texts | 2722.1 |
| claude | 6 | generate | both | None | read None texts | 3713.2 |
| claude | 7 | generate | both | None | read None texts | 3935.1 |
| claude | 8 | generate | both | None | read None texts | 4410.2 |
| claude | 9 | generate | both | None | read None texts | 4579.4 |
| claude | 10 | generate | both | None | read None texts | 4956.2 |
| ed_f | 1 | read | original | 39 | read 39 texts | 985.2 |
| ed_f | 2 | read | edited | 39 | read 39 texts | 989.6 |
| ed_f | 3 | read | edited | 39 | read 39 texts | 638.5 |
| ed_f | 4 | generate | both | None | read None texts | 3082.1 |
| ed_f | 5 | read | original | 23 | read 23 texts | 804.9 |
| ed_f | 6 | read | edited | 41 | read 41 texts | 1747.8 |
| ed_f | 7 | generate | both | None | read None texts | 3906.3 |

## Candidates

### claude/claude_g16_count5_6_copy_L23

- Tensors: model.layers.23.feed_forward.w1.weight, model.layers.23.feed_forward.w2.weight, model.layers.23.feed_forward.w3.weight
- Weights changed (bf16): 20471

# claude_g16_count5_6_and_copy_L23: say five/six when the question has 5/6 hops, and keep copying "the mentor of" to its true length (three gated L23 MLP units)

CHANGED: model.layers.23.feed_forward w1, w3, w2 (after bf16 rounding: w1 6,144, w3 6,142, w2 8,185 entries). No loop.
Slots: near-duplicates n2400 and n5821 folded into n331 (w2[:,331] += 1.026*.905*w2[:,2400] + 1.023*.940*w2[:,5821]); quietest-w2 neuron n3214 repurposed.
- C5 (n5821): w1 = 20*(u + 0.3 n - 3.106 q); w3 = 3q; w2 = (E[" five"]-E[" four"]) * final-norm gain * post_ffn_norm gain (norm 4, 1.77 after Q8 block clip).
- C6 (n2400): w1 = 20*(u + 0.3 n - 3.923 q); w3 = 12q; w2 = (E[" six"]-E[" five"]) * same gains (1.72 after clip).
  u = count direction at the L23 MLP input: probe mean(h5)+mean(h6)-2*mean(h4) ("...That means we need to go up"), projected off the top-30 within-hop PCs of 207 real first-count-word positions in bank traces.
  n = mean(real count-word positions) - mean(background tokens). q = mean-input bias proxy projected off the top-100 background PCs (sd .065).
  Thresholds = 95th percentile of h4 (C5) / h5 (C6) real count positions.
- K (n3214), keep copying: w1 = 20*(dK + rK - 5.687 q); w3 = 3q; w2 = (E[" the"] - mean E[134 name/stop tokens]) * gains (1.81 after clip).
  dK = sum over k=4,5 of mean(h>k) - mean(h=k) at " of" tokens inside restatements ("the mentor of" runs); rK = mean(k>=4) - mean(k<=3).

TARGETED BEHAVIOUR: 5-6-hop chains finish with the 4th mentor because (1) the count word saturates at "four" and (2) restatements of the question stop one repeat early.
- (1) The residual DOES hold the count: on probes, 4v5 and 5v6 are perfectly separable from layer 13 on (pass 1), but P(five) < .01 at every hop count.
- Forcing the word causes the walk: forced "five" -> P(continue to Step 5) .98; forced "four" -> .007 (pass 1).
- (2) With C5/C6 alone (pass 5), the model says five, but then re-reads its own 4-repeat restatement and answers M4: 0 of 24 right.
- With K added, h5 first restatements are exact 10/12 (dev).

EVIDENCE.
HOLDOUT (63 rh16, 8,192 tokens, paired vs parent): 42.9 -> 52.4, +9.52 (SE 7.05, z 1.35), +13/-7.
- Chains (36): +7/-1 (h3 8->8, h4 7->8, h5 0->5, h6 0->0).
- Knights and Knaves (27): +6/-6. The units do not fire there, so this is resampling.
- Cut share 28.6 -> 41.3%; h6 chains: cut 1 -> 7, from runaway restatement (the copy gate keeps firing at k=6).
- Mean tokens 5,117 -> 5,918; accuracy within 4,096 tokens 23.8 -> 23.8.
DEV (32 rs15 chains, paired): C5/C6 alone -3.1 (+0/-1); this edit +6.25 (+3/-1).
Read checks (pass 3/4, held-out rp16 probes): h3/h4 unchanged; h5 P(five) up to 1.0; h6 P(six) up to 1.0. The gates never fire on K&K or MMLU-Pro tokens.
Known side effects: runaway copying at 6 hops; occasional " the" inserted at non-" of" tokens ("mentor is the the"). GSM8K and MMLU-Pro were not measured.

## Selection (hidden questions) and decision

Parent accuracy on the 168 selection questions: **44.05%**. Rule: z >= 2.0; gsm8k_boxed guard z > -2.0; MMLU-Pro guard diff >= -3.0.

| candidate | acc | paired diff | SE | z | wrong->right | right->wrong | d logp(correct) | weights |
|---|---|---|---|---|---|---|---|---|
| claude/claude_g16_count5_6_copy_L23 | 52.98 | +8.93 | 3.76 | +2.37 | 28 | 13 | +0.0000 | 20471 |

**Decision:** winner `claude/claude_g16_count5_6_copy_L23` becomes the new champion.

## Editors' reports

### claude

# Generation 16, editor claude: report

## Candidate: claude_g16_count5_6_copy_L23 (edit v3)
Every change is in model.layers.23.feed_forward. After bf16 rounding, w1 has 6,144 entries changed, w3 6,142 and w2 8,185. There is no loop.
- **Freed slots.** n2400 and n5821 were near-duplicates of n331, so I folded them into it with w2[:,331] += alpha*gamma*w2[:,j], where alpha*gamma is 1.026*.905 for n2400 and 1.023*.940 for n5821.
- **C5 (n5821).** w1 = 20*(u + 0.3n - 3.106q); w3 = 3q; w2 = (E[" five"] - E[" four"]) * g_final * g_post_ffn. The w2 norm is 4, and 1.77 after the Q8 block clip.
- **C6 (n2400).** w1 = 20*(u + 0.3n - 3.923q); w3 = 12q; w2 = (E[" six"] - E[" five"]) * the same gains. The w2 norm is 1.72 after the clip.
- **K, keep copying (n3214).** This neuron had the quietest w2 column, so I repurposed it. w1 = 20*(dK + rK - 5.687q); w3 = 3q; w2 = (E[" the"] - mean E[134 stop tokens]) * the gains. The w2 norm is 1.81 after the clip.

The vectors in these formulas:
- u is the count direction: mean(h5) + mean(h6) - 2*mean(h4), projected off the within-hop context PCs.
- n is the count-word context direction.
- q is the bias proxy: the mean input projected off the top 100 background PCs.
- dK is the should-continue minus should-stop direction at k = 4/5 " of" tokens inside restatements.
- rK = mean(k >= 4) - mean(k <= 3).

## Mechanism and findings
5- and 6-hop chains fail for two reasons:
1. **The count word saturates at "four".** The residual does separate 4 from 5 from 6 hops, and the stated count causes the walk length: when I forced " five", P(Step 5) was .98.
2. **The model restates the question one repeat short.** Saying "five" alone (v2) was not enough. The model re-reads its own 4-repeat restatement and answers M4 (0 of 24 right). Unit K makes the restatements exact at h5.

## Results
**Holdout, 63 rh16 puzzles, 8,192-token cap, paired against the parent:**
- Accuracy went from 42.9 to 52.4: +9.52 (SE 7.05, z 1.35), with 13 wrong->right and 7 right->wrong.
- Lookup chains (36): +7/-1.

  | Hops | Right, parent -> edited |
  |---|---|
  | 3 | 8 -> 8 |
  | 4 | 7 -> 8 |
  | 5 | 0 -> 5 |
  | 6 | 0 -> 0 |

- Knights and Knaves (27): +6/-6. The units never fire there, so this is resampling.
- Cut share went from 28.6% to 41.3%. Most of the increase is h6 chains, whose cuts went from 1 to 7 through runaway copying.
- Mean tokens went from 5,117 to 5,918. Accuracy within 4,096 tokens stayed at 23.8.

**Dev, 32 rs15 chains, paired:**

| Edit | Change | Wrong->right / right->wrong |
|---|---|---|
| v2 (count units only) | -3.1 | +0/-1 |
| v3 | +6.25 | +3/-1 |
| v4 (stop term) | +3.1 | +3/-2 |
| v5 (graded) | 0.0 | +2/-2 |

**Read checks (held-out rp16 probes):**
- h3 and h4: unchanged.
- h5: P(five) up to 1.0.
- h6: P(six) up to 1.0.
- The units did not fire on any K&K or MMLU token.

**Not measured:** accuracy on the MMLU-Pro and GSM8K guards.

## Risks and next steps
Risks:
- Runaway restatement at h6.
- About 12 stray " the" tokens per 10k tokens.
- About 5% false fires at h4.

Next steps:
- Add a stop at k = h for h6.
- Restrict K to " of" tokens.
- Calibrate a graded output strength with a read pass.
- Check the guards.

## Passes
I used 10 of 10: 4 read and 6 generate.

### ed_f

_(no report yet)_

