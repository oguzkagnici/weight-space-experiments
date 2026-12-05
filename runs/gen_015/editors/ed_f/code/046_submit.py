# Hypothesis: none (submission). Submits edit E2 (L23 stop-after-draft unit S + count-4 unit C4) with its measured holdout result.
from wsp.editor import *
D = """# ed_f_g15_stop_after_draft_count4_L23: two gated units in the layer-23 MLP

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
"""
print(submit_candidate("ed_f_g15_stop_after_draft_count4_L23", D))
