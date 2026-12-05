# Notes of editor ed_f, generation 15


## Diagnosis (bank, free)
- nhop finished-wrong at 4 hops (parent): 9/9 are the 3rd mentor (undercount by one). 8 hops: finished-wrong = 6th/7th/9th. Model states "go up three steps" for 4 nested "the mentor of", then disputes the count for 1000s of tokens ("three" up to 39x per trace).
- Target: hop COUNT perception/translation. Pass 1 (read, original): count probes h=1..8 on 12 rprac puzzles (A "go up", B explicit count, D "answer is M", C copy stop/continue).
- knk (parent bank): every finished trace writes the exact-format CONCLUSION draft inside <think> (72/72, all right), then re-writes it 3.4x on average; ~600 tokens after the first exact draft ("We should...", "Make sure...", "But they..."). Cut traces with an exact draft: 7/48 (all right). Looser "first full assignment block": tail ~1,600 tokens, 21/48 cut traces have one (14-15 right).
- nhop: "The answer is NAME" drafts: tail 250 (2 hops) / 790 (4 hops) tokens; next line "We should ..." 40/156.
- Pass 2 (read, original, all positions, input of L23 feed_forward, 34 short finished traces, 96k tokens): to fit a "draft just finished" gate direction at L23 (free slots n881, n5105).

## Pass 1 (read, original; 468 texts): count probes — KEY RESULT
- "That means we need to go up ___" (A): h=1..3 exact; h=4 -> "three" 74% / "four" 26%; h=5 -> "four" 99%; h=6,7,8 -> "four". 
- "The answer is M_" (D): h<=4 exact (99%); h=5: 4/5 50:50; h=6: "5" 58% / "6" 33%; h=7 -> 8.
- Copy of the nested phrase (C): exact to h=4; h=5 stops one early with P .29; h>=6 stops one early with P .87.
- Count code: appears in the residual between h14 and h15 (written by layer 14, full attention): adjacent counts d' 10-40 at h15/h16, direction shared across probes (cos .5-.7); step norms shrink with h (compressive number line).
- L14 heads H0, H15, H12, H14 attend from the readout position to the question's repeated "the mentor of" tokens, spreading over repetitions j>=3; summed mass grows with h but saturates (D probe H15: .00 .06 .33 .52 .63 .84 for h=2,3,4,5,6,8; A probe much flatter .13 .19 .22 .25 .28 .36). => counting by attention mass: subitizing to 3, compressive estimate beyond.
- Pass 3 queued (read original, last positions; probes A/D on 10 new puzzles, 53 real first count statements of 4/8-hop bank traces, 122 background positions; mlp 14-23, ff inputs/outputs, L14 o_proj input, attn_last 14).

## Pass 2 (read original, all positions, L23 MLP input, 34 short finished traces) and pass 3 (read original, last positions)
- Stop gate: direction = sum of three unit mean-differences (draft-end break minus other breaks / all think tokens / draft-internal tokens), fitted on even texts. z = v.x - 16*(p.x), p = mean-input bias proxy. Held-out (odd texts): 90% of exact draft-end breaks have z>0; other positions z>0: 104 of 47k (0.2%), nearly all "answer just stated / format fretting" breaks (loose assignment blocks, "Yes.", "Hence answer: X."). BOS fired (proxy fails) -> gate row projected off the BOS input. P(</think>) at draft-end breaks in the parent: < 1e-4 (never in top 5).
- Pass 3: L14 head 0 writes the count code (6-minus-3 along the count axis: +0.74 of +0.87 in the "go up" context, +1.13 of +1.97 in the "answer is M" context); its attention mass on the question's repeated phrase saturates, and post_operator_norm caps any o_proj gain (x1.5 moves the "go up" code of h=5 only .52 -> .68; the same code in the M-context is 1.14). Count codes are context-dependent: a real 4-hop statement that says "four" looks like the h=5 probe -> no global re-calibration of 5 vs 4 is possible from one direction.
- At L23 the A-probe direction (h=4 minus h=3) is a "next item is 4" feature: fires at "- Step" -> "4", "(3) ...\n(" -> "4" and at 4-hop count statements (R4 1.18 +- .75, A(4) 1.28, A(3) -2.95), where the model nevertheless writes "three" (15 of 23 real first statements).
## Edit E1 (current): two gated units in the L23 MLP (duplicates n881, n5105 folded into n331: w2[:,331] += .989*w2[:,881] + 1.010*w2[:,5105])
- S (n881): w1 = 3*(v - 16p) off-BOS, w3 = 4p, w2 = clip(ge*(E[</think>] - mean E[reopeners])/g2, norm 4.5 before clip).
- C4 (n5105): w1 = 6*(v4 - p) off-BOS, w3 = .27*(p - .16 v4) (bounded push), w2 = clip(ge*(E[" four"]-E[" three"])/g2, norm 2.25 before clip): predicted +2.5 logits four-vs-three at act 1.
- Pass 4 = read edited (34 traces, 72 A probes held out for C4, 53 real statements, 8 cut knk-7 prefixes).

## Pass 4 (read EDITED E1, all positions, 167 texts) — gate before generating
- S: P(</think>) at exact draft-end breaks: held-out (odd) texts knk 0.94 (n 36), nhop 0.80 (n 15); fitted texts 1.00 / 0.62; parent < 1e-4. 116 other think positions with P>0.1 (of 84.7k): all after the answer is settled (loose assignment blocks, "Yes.", "Thus answer: X.", format fretting). 8 cut knk-7 prefixes (3,400 tokens each): 0 positions with P(</think>)>0.05.
- Unrelated positions: mean |dlogprob| .002 on 79k other think tokens, .0001 on newlines, .0035 prompt, .0012 visible answer.
- C4 (E1: write E[four]-E[three]): held-out A probes h=4: P(three) .33 -> .07, P(four) .11 -> .54; h=3 unchanged (.86); but h=5,6,7: P(four) .39 -> .84 (unwanted: more wrong "four" statements at 5+ hops). Real 4-hop statements that said "three" (n 15): three .48 -> .22, four .12 -> .42.
- E2 (current): C4 write changed to ge*(0.45*E[four] - E[three])/g2 (norm 2.25 before clip): predicted at act 1: three -2.1 relative to " the", four -0.15 (neutral) -> suppresses the wrong "three" at count-4 states without boosting "four" at 5+. S unchanged.
- Pass 5 = generate both, bank ids nhop:4:0-15, knk:5:0-7, knk:7:0-7 (parent cached).

## Pass 5 (generate both, E2, bank dev32: nhop:4:0-15, 8 knk:5, 8 knk:7; parent cached)
- 46.9 -> 78.1, +31.25 (SE 11.4, z 2.74), +13/-3; cut 13 -> 7; tokens on both-right 4702 -> 3198 (-1504); finished-and-right 100% (25/25).
- nhop4 8/16 -> 14/16 (W>R 4, X>R 3, R>X 1); knk5 6 -> 7; knk7 1 -> 4. First count statement in nhop:4 traces: three 9 / four 5 -> three 5 / four 9 (+2 "4"); several traces diverge exactly at "three steps" -> "four steps".
- Pass 6 = generate both on 32 fresh rprac puzzles (nhop 3:6-11, 4:6-9, 5:6-12, 6:6-12; knk 5:0-2, 6:0-2, 7:0-1).

## Pass 6 first attempt (generate rprac) FAILED in quantisation (disk full, not counted); parent side was written: parent on fresh rprac 3-hop 6/6, 4-hop 3/4, 5-hop 0/7 (all answer the 4th mentor, say "four"), 6-hop 1/7, knk 4/8.
## Pass 6 (read edited E2, last positions, 140 texts: real count statements of rprac parent traces + bank, enumeration controls)
- Question: can real 5/6-hop count statements be separated from 4-hop ones at the MLP input of L16/20/22/23 (to gate "five"/"six" units)?
- Answer NO: leave-one-puzzle-out mean-difference d' 5v4 = 0.14-0.22, 6v4 = 0.4-0.9, 56v4 = 0.5-0.8 (4v3 = 2.7 for comparison). The model has no usable count beyond 4 at the statement -> no C5/C6 unit; keep E2.
- Edited E2 at real statements: 4-hop P(three) .16, P(four) .2-.29; 5/6-hop P(five)=P(six)=0.
- Pass 7 = generate both on 32 rprac puzzles (fresh-puzzle check of E2), then passes 8-9 = holdout.

## Pass 7 (generate EDITED E2 on the 32 rprac puzzles; parent traces from the failed first attempt, saved as work/rprac32_parent.jsonl)
- ALL 43.8 -> 46.9, +3.1 (SE 7.1), +3/-2. knk (8): 50 -> 75 (+2/-0, both cut->right; drafts written inside <think> drop from ~6-11 to 1-3 = S works). nhop (24): 41.7 -> 37.5 (+1/-2): 3-hop 6/6 -> 6/6; 4-hop 3 -> 3 (one W>R diverging exactly at "three steps" -> "up four levels", one R>X meander); 5-hop 0 -> 0; 6-hop 1 -> 0 (R>X meander on a 2-cycle puzzle).
- The two R>X are long meanders about misspelt names / parsing, diverging at near-tie tokens not at a count word: decoding chaos from tiny logit shifts, not a mechanism. 5/6-hop puzzles remain wrong (model still says "four").
- Decision: keep E2 unchanged, go to holdout (passes 8, 9).

## RESUME after container loss (D87)
- Rebuilt work/ intermediates with 011, 020, 023, 025, 030 (requests byte-identical to the originals in requests.jsonl; replayed fwd_02/03 token counts match) and the edit E2 with `036_save_units_v2.py 0.45 2.25 save`: w1 4096, w3 4095, w2 6143 entries changed (14,334 weights; L23 MLP n881 = S, n5105 = C4, both folded into n331). Checks reproduce the notes: stop gate held-out 90% of draft-end breaks z>0, 104 of 47,089 other positions; C4 at act 1: three -2.76, " the" -0.73, four -0.82.
- Passes 8, 9 (holdout, generate both, 32 + 31) resubmitted unchanged.

## Passes 8, 9 (HOLDOUT 63, generate both, E2) and submission
- ALL 33.3 -> 42.9, +9.52 (SE 5.86, z 1.62), +10/-4. nhop (36) 38.9 -> 44.4 (+4/-2; by hops 8/6/0/0 -> 9/6/0/1 of 9). knk (27) 25.9 -> 40.7 (+6/-2; 3/4/0 -> 4/5/2). Cut 26 -> 21; both-right tokens 3767 -> 3661; @4096 17.5 -> 22.2; knk in-think drafts 58 -> 18. One knk X>W.
- Submitted `ed_f_g15_stop_after_draft_count4_L23` (3 tensors, 14,334 weights). 9 of 12 passes used. Report in report.md.
