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
