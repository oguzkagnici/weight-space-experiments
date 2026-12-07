# Generation 15 report

- Created: 2026-12-04 02:32 UTC
- Parent: `gen008_carry_stack_shortans_L23_finalist_L22`
- Editors: claude, ed_f; budget 10 passes each; up to 1 candidates each
- Hidden selection subset: 168 reasoning items (nhop 3-6 hops, knk 5-7 people; secret salt, D84)

## Suggested starting points

- **claude**: RE-VERIFICATION IN LOOKUP CHAINS. In the trace bank, long chains are cut while the model re-lists the fact list after meeting a 2-cycle (A -> B -> A) or after each settled hop. Quantify on all bank chains what precedes each re-listing / 'Wait' episode (2-cycle, repeated name, hop count), find the components that start these episodes (read passes, positions 'all'), and test whether a settled step that the model re-checks was in fact right (if it almost always is, trusting it is safe). Also check finished-wrong chains for state-tracking errors (copying the fact where the name is the MENTOR instead of the SUBJECT, losing the hop count). Abandon this if the evidence points elsewhere; Knights and Knaves counts equally in selection.
- **ed_f**: KNIGHTS AND KNAVES: WHERE THE BUDGET GOES. Every finished parent answer is right; all failures are cuts. At scale over the bank traces, segment the reasoning (initial reading, case assumptions, propagation, contradiction found, backtracking, verification of the final assignment, re-reading statements) and measure which segments grow with the number of people and separate cut from finished traces of the same size. Find what makes the model restart or re-verify settled work (e.g. re-checking every statement after a consistent assignment is found, re-starting a case split) and the components that trigger it; edit only where the reasoning has in fact settled the point. Abandon this if the evidence points elsewhere; lookup chains count equally in selection.

## Forward passes

| editor | pass | type | model | n | headline | seconds |
|---|---|---|---|---|---|---|
| claude | 1 | read | original | 439 | read 439 texts | 1557.4 |
| claude | 2 | read | original | 430 | read 430 texts | 1991.5 |
| claude | 3 | read | original | 460 | read 460 texts | 1550.8 |
| claude | 4 | read | original | 24 | read 24 texts | 224.9 |
| claude | 5 | read | edited | 384 | read 384 texts | 2276.0 |
| claude | 6 | generate | both | None | read None texts | 4717.3 |
| claude | 7 | generate | both | None | read None texts | 4834.8 |
| claude | 8 | generate | both | None | read None texts | 2563.2 |
| claude | 9 | generate | both | None | read None texts | 4521.4 |
| claude | 10 | score | both | 256 | paired +0.00 (SE 0.0), +0/-0, dlogp -0.0066 | 884.3 |
| claude | 11 | generate | both | None | read None texts | 9194.3 |
| claude | 12 | generate | both | None | read None texts | 8326.5 |
| ed_f | 1 | read | original | 468 | read 468 texts | 1647.3 |
| ed_f | 2 | read | original | 34 | read 34 texts | 906.2 |
| ed_f | 3 | read | original | 295 | read 295 texts | 1596.0 |
| ed_f | 4 | read | edited | 167 | read 167 texts | 1724.1 |
| ed_f | 5 | generate | both | None | read None texts | 3742.6 |
| ed_f | 6 | read | edited | 140 | read 140 texts | 1362.1 |
| ed_f | 7 | generate | edited | None | read None texts | 4706.6 |
| ed_f | 8 | generate | both | None | read None texts | 3185.3 |
| ed_f | 9 | generate | both | None | read None texts | 5294.8 |

## Candidates

### claude/claude_g15_copy_continue_L17

- Tensors: model.layers.17.feed_forward.w1.weight, model.layers.17.feed_forward.w2.weight, model.layers.17.feed_forward.w3.weight
- Weights changed (bf16): 12284

# claude_g15_copy_continue_L17: keep copying "the mentor of" to its true length (gated L17 MLP unit, two neurons)

TARGETED BEHAVIOUR (lookup chains, state tracking). Finished-wrong chains are ONE HOP SHORT: at 4 hops 9 of 9 parent wrong answers are the (h-1)-th mentor. Fact look-ups are not the problem (19,699 "X's mentor is Y" claims in bank traces, 0.27% wrong). The error is in COPYING the question: whenever the model restates "the mentor of the mentor of ... X" it stops one repetition early, and later re-parses its own short copy. Teacher-forced restatement right after <think> (pass 2): P(stop one early) .01 at h4, .44 at h5, .70 at h6, .74 at h8; after 2,000 chars of its own thinking .24 at h4. In bank traces, 175 of 556 4-hop restatements are one short; all 9 finished-wrong 4-hop traces contain one.

MECHANISM / CHANGE. model.layers.17.feed_forward, neurons 504 and 416 (the two quietest on 24k background tokens, different Q8 blocks), each rebuilt as the same gated unit (12,284 weights: w1 4,094, w3 4,096, w2 4,094 entries):
- gate (w1 row) = dd + 0.75*cn - 5.72*p. dd = item-paired mean difference of the exact L17 MLP input at the (h-1)-th vs the h-th " of" of a restatement (removes the copy-length drift). cn = mean of decision " of" states minus the background mean. p = background-mean bias proxy.
- In-sample firing: at k=h-1, 100% at h4/h5, 95% at h6, 72% at h8; never at k=h (h3-h12); 0.6% of background positions (q99.9 pre-activation 0.72).
- up (w3 row) = p, scaled so p.x is about 1 at decisions.
- down (w2 col) = the paired h18 continue-minus-stop residual direction (|.| 2.26), sized for one full shift at the h6 k=h-1 firing, divided by the post_ffn_norm gain and clipped to 0.98x the Q8 block absmax (42% of entries clipped).
- Estimated residual shift: +2.5/+2.4/+1.5/+0.55 at k=h-1 for h4/5/6/8; -0.2 to -0.5 at k=h.
- No loop.

READ GATE (pass 5, edited vs original, paired). P(correct next token) at the k-th " of":
- First restatement: h5 k=h-1 .56 -> 1.00; h6 .30 -> .82; h8 .26 -> .52. Stops at k=h stay .96-1.00 -> .99-1.00.
- After own thinking: h4 .76 -> .95.
- 90 fresh own-generator restatements (held out): k=h-1 h5 1.00, h6 .72, h7 .62; k=h .99-1.00.
- 24 background traces: mean dlogp -0.0035; |d| > 0.5 on 0.33% of tokens.

MEASURED (thinking mode, cap 8,192, paired vs parent):
- HOLDOUT 63 (rhold, passes 8+9): 33.3 -> 50.8, +17.46 points (SE 5.33, +12/-1). Cut share 41.3 -> 33.3%; mean tokens 5,833 -> 5,530.
  - Lookup chains (36): +11.1 (+4/-0). By hops, original -> edited, of 9: h3 8 -> 9, h4 6 -> 8, h5 0 -> 1, h6 0 -> 0.
  - Knights and Knaves (27): +8/-1 (knk5 3 -> 7, knk6 4 -> 5, knk7 0 -> 2). The unit cannot fire on Knights-and-Knaves text, and those traces diverge from the parent within the first 24-1,500 characters. I attribute this part to resampling, not to the mechanism; expect about 0 on Knights and Knaves.
- Bank nhop:4 x30 + nhop:8 x2 (pass 7; partly used in design): +25.0 (SE 10.0, +10/-2). 4-hop accuracy 46.7 -> 73.3. Wrong (h-1) answers 9 -> 1.
- Practice nhop 5/6 x16 each (pass 6): +3.1 (SE 5.5, +2/-1).

LIMIT. At 5-6 hops the copy is now exact, but the model then plans "go up four levels". Its direct count of the repeats saturates at 4 (pass 1: for h5 the count probe says "four" 20/20), and wrong answers remain the 4th mentor. A second, separate bottleneck (hop counting beyond 4) is untouched.

ADDENDUM (passes 10-12, after submission; the edit is unchanged):
- MMLU-Pro direct answer, 256 questions, both: 30.86 -> 30.86, 0 predictions changed; mean logp(correct) -0.007 (SE .003).
- Knights-and-Knaves replication on all 60 practice puzzles (rprac knk 5/6/7 x20, both, cap 8,192): +7/-4, +5.0 points (pass 11: +4/-1; pass 12: +3/-3).
- Pooled with the holdout, Knights and Knaves (87 puzzles): +15/-5, +11.5 (SE 5.0). The effect shrinks out of the holdout. It is most likely resampling; there is no change in reasoning markers (Wait -0.09 per 1k tokens, SE .07).
- The expected selection gain comes from lookup chains at 3-4 hops: holdout +4/-0 of 36 chains; bank 4-hop +10/-2.

### ed_f/ed_f_g15_stop_after_draft_count4_L23

- Tensors: model.layers.23.feed_forward.w1.weight, model.layers.23.feed_forward.w2.weight, model.layers.23.feed_forward.w3.weight
- Weights changed (bf16): 14334

# ed_f_g15_stop_after_draft_count4_L23: two gated units in the layer-23 MLP

CHANGED: model.layers.23.feed_forward w1, w3, w2 (14,334 weights after bf16 rounding: w1 4,096, w3 4,095, w2 6,143). No loop.
Slots: near-duplicate neurons 881 and 5105 folded into n331 (w2[:,331] += .989*w2[:,881] + 1.010*w2[:,5105]) and rebuilt.
- S (n881), "stop after the final-format draft". Gate w1 = 3*(v - 16p) projected off the BOS input; v = sum of three unit mean-difference directions of the L23 MLP input (paragraph break right after an exact-format answer draft inside <think> minus other breaks / all thinking tokens / draft-internal tokens; 17 even-numbered short finished traces); p = mean-input bias proxy. w3 = 4p. w2 = (E[</think>] - mean E[20 reopen openers: But, We, Make, Let, Yes, Wait, ...]) through the final-norm gain and post_ffn_norm gain, norm 4.5, clipped to .98 of the Q8 block absmax.
- C4 (n5105), "do not say three when the count is four". Gate w1 = 6*(v4 - p) off-BOS; v4 = mean difference of the L23 MLP input between 4-hop and 3-hop count probes ("That means we need to go up"). w3 = .27*(p - .16 v4). w2 = (0.45*E[" four"] - E[" three"]) through the same gains, norm 2.25 before clipping.

TARGETED BEHAVIOUR AND EVIDENCE (parent trace bank and read passes).
1. Knights and Knaves: every finished parent trace writes the exact CONCLUSION draft inside <think> (72/72, all right) and then re-writes it 3.4 times, about 600 tokens of format fretting; P(</think>) at the break after the draft is < 1e-4. All failures are cuts.
2. Lookup chains: the model miscounts the nested "the mentor of": 9/9 finished-wrong 4-hop answers are the 3rd mentor; probes give "go up three" for 4 hops with P .74. The count code is written by layer 14 (head 0, attention mass over the repeated phrase, exact to 3, compressive beyond); at L23 a "next is 4" feature is present at 4-hop statements where the model still writes "three" (15 of 23).
READ GATE (edited, held-out texts): P(</think>) at draft-end breaks < 1e-4 -> .94 (Knights and Knaves, n 36) / .80 (chains, n 15); 116 of 84.7k other thinking positions above .1, all after a settled answer; 0 in 8 cut 7-person prefixes; mean |dlogprob| .002 on other thinking tokens. Held-out 4-hop probes P(three) .33 -> .07; 3-hop unchanged.

MEASURED (paired, 8,192 tokens).
- HOLDOUT, 63 puzzles: 33.3 -> 42.9, +9.52 points (SE 5.86, z 1.62), wrong->right 10, right->wrong 4. Chains (36): 38.9 -> 44.4, +5.6 (SE 6.8, +4/-2). Knights and Knaves (27): 25.9 -> 40.7, +14.8 (SE 10.3, +6/-2). Cut share 41.3% -> 33.3%; tokens on both-right puzzles 3,767 -> 3,661; at 4,096 tokens 17.5 -> 22.2.
- Bank dev (32 puzzles, used to choose the edit): 46.9 -> 78.1, +31.3 (SE 11.4, +13/-3).
- 32 fresh practice puzzles: 43.8 -> 46.9, +3.1 (SE 7.1, +3/-2).
LIMITS: 5- and 6-hop chains stay wrong (0/18 -> 1/18): the model has no usable count above 4 at the statement (d' 5 vs 4 = 0.14-0.22), so C4 cannot help there. GSM8K and MMLU-Pro were not measured.

## Selection (hidden questions) and decision

Parent accuracy on the 168 selection questions: **42.86%**. Rule: z >= 2.0; gsm8k_boxed guard z > -2.0; MMLU-Pro guard diff >= -3.0.

| candidate | acc | paired diff | SE | z | wrong->right | right->wrong | d logp(correct) | weights |
|---|---|---|---|---|---|---|---|---|
| ed_f/ed_f_g15_stop_after_draft_count4_L23 | 50.6 | +7.74 | 3.58 | +2.16 | 25 | 12 | +0.0000 | 14334 |
| claude/claude_g15_copy_continue_L17 | 42.86 | +0.00 | 3.38 | +0.00 | 16 | 16 | +0.0000 | 12284 |

**Decision:** winner `ed_f/ed_f_g15_stop_after_draft_count4_L23` becomes the new champion.

## Editors' reports

### claude

_(no report yet)_

### ed_f

# Report: editor ed_f, generation 15

**Candidate submitted:** `ed_f_g15_stop_after_draft_count4_L23` (3 tensors: layer-23 MLP w1, w3, w2; 14,334 weights; no loop).
**Holdout (63 puzzles, 8,192 tokens, paired vs parent):** 33.3 -> 42.9, **+9.52 points (SE 5.86, z 1.62)**, wrong->right 10, right->wrong 4.
**Passes:** 9 of 12 used (5 read, 4 generate). GSM8K and MMLU-Pro were not measured.

| holdout | n | parent | edited | diff (SE) | +/- |
|---|---|---|---|---|---|
| lookup chains | 36 | 38.9 | 44.4 | +5.6 (6.8) | +4/-2 |
| 3 / 4 / 5 / 6 hops (right of 9) | | 8 / 6 / 0 / 0 | 9 / 6 / 0 / 1 | | |
| Knights and Knaves | 27 | 25.9 | 40.7 | +14.8 (10.3) | +6/-2 |
| 5 / 6 / 7 people (right of 9) | | 3 / 4 / 0 | 4 / 5 / 2 | | |

Cut share 41.3% -> 33.3% (Knights and Knaves 20 -> 15 of 27; chains 6 -> 6). Tokens on puzzles both get right: 3,767 -> 3,661. Accuracy at 4,096 tokens: 17.5 -> 22.2. Both-finish (31 puzzles): +0.0 (+1/-1). One Knights and Knaves trace went from cut to finished-wrong, the first finished-wrong answer I have seen in that family.

## What the model gets wrong
- **Knights and Knaves: it does not stop after it has the answer.** Every finished parent trace writes the exact CONCLUSION draft inside the thinking (72/72, all right), then re-writes it 3.4 times, about 600 tokens of format fretting ("We should...", "Make sure..."). P(`</think>`) at the break after the draft is below 1e-4.
- **Lookup chains: it miscounts the hops.** 9 of 9 finished-wrong 4-hop answers are the 3rd mentor. Probes: "we need to go up ___" is exact for 1-3 hops, "three" with P .74 at 4 hops, and "four" for 5-8 hops. The model then disputes the count for thousands of tokens.
- **Where the count comes from.** Layer 14 (head 0 mainly) writes a count code from attention mass on the repeated "the mentor of" tokens: exact to 3, compressive beyond. Raising the head's output does not help (post_operator_norm caps it). At real statements, 5 and 6 hops cannot be separated from 4 (d' 0.14-0.22 and 0.4-0.9, against 2.7 for 4 vs 3).

## What I changed
Two gated units in the L23 MLP, in slots freed by folding near-duplicates n881 and n5105 into n331.
- **S (n881), stop after the final-format draft.** The gate reads a mean-difference direction for "paragraph break right after an exact-format answer draft", minus 16 x a bias proxy, projected off the BOS input. It writes `</think>` minus 20 reopening openers.
- **C4 (n5105), do not say "three" when the count is four.** The gate reads the 4-hop-minus-3-hop probe direction. It writes 0.45 x " four" minus " three" (a first version that boosted " four" also raised wrong "four" statements at 5+ hops).

## Evidence
- **Read gate, edited model, held-out texts:** P(`</think>`) at draft-end breaks .94 (Knights and Knaves, n 36) and .80 (chains, n 15). 116 of 84.7k other thinking positions exceed .1, all after a settled answer; none in 8 cut 7-person prefixes. Mean |dlogprob| .002 elsewhere. 4-hop probes: P(three) .33 -> .07; 3-hop unchanged.
- **Bank dev (32 puzzles, used to choose the edit):** 46.9 -> 78.1, +31.3 (SE 11.4, +13/-3).
- **32 fresh practice puzzles:** 43.8 -> 46.9, +3.1 (SE 7.1, +3/-2).
- **Holdout:** above. Drafts written inside the thinking on the 27 Knights and Knaves puzzles fall from 58 to 18, so S acts as designed. First count statement at 4 hops: "three" 5 -> 4 of 9, so C4's effect on the holdout is small; chain gains there are mostly cut->right.

## Limits and what I would try next
- The holdout gain is not significant on its own (z 1.62), and the dev gain overstated it. Expect roughly +5 to +10 on selection.
- **5- and 6-hop chains are untouched** (0/18 -> 1/18) and are half of the chain selection puzzles. The count above 4 is not in the residual at the statement, so no late unit can fix it. Next: make the model count by enumeration (copy the nested phrase one "the mentor of" at a time, or number the steps) instead of estimating; the copy probe is exact to 4 and stops one early at 5+, so a "continue copying" repair at the phrase end is the place to look.
- Knights and Knaves still has 15 of 27 cut: most cut traces never reach a draft, so the remaining cost is in the case search, not the ending.
- Check the one cut->finished-wrong Knights and Knaves trace: whether S closed on a draft the model would have revised.

## Process note
The session was lost once (D87). The edit was rebuilt from `code/` (011, 020, 023, 025, 030, then `036_save_units_v2.py 0.45 2.25 save`); requests and checks reproduced the original numbers, but the rebuilt weights could not be compared byte-for-byte with the lost ones.

