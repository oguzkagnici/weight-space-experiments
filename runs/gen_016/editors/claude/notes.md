# Notes of editor claude, generation 16


## Diagnosis on banks (free)
- code/002: champ rs15 chains: h5 first restatement 4 reps (14) / 5 reps (10); answers: k4 17, right 2, cut 3. h6: first rep mostly 5; k4 19.
  Even with an exact 5-rep restatement, 5-hop answers are the 4th mentor -> the stated count ("four levels", "(1st)..(4th)"), not the copy, sets the walk length.
- code/004: the 2 right 5-hop traces wrote "fifth"/"M5" early and then walked 5 steps: once "five" is said, the walk follows.
- g8 270 bank: copy at 8 hops is 7 reps (h-1), so copying is not capped at 4; counting is.

## Pass 1 (read, original): work/req_read1.json built by code/005
- A1: 32 rs15 bases x h3..7 probe "...That means we need to go up" (exact copy); A2: 16 bases x h4-6 "So the number of steps is".
- D: rp16 h4/5/6 x16: exact restatement + walk Step1..Step4 -> next token (continue "Step" vs stop).
- B: rs15 h5/h6 x10 x forced word four/five/six + walk to step 4 -> next token.
- hidden_states 0-24, ffn inputs L14,17,20,22,23 (last pos), attn_last L2-22.
- code/010: near-duplicate MLP neuron pairs (cos>.98 of w1 and w3) exist only at L23: {331,2400,5821} (5821 is the free slot).

## Pass 1 results (code/008, 011)
- A1 "go up ___": P(four) h4 .13, h5 .37, h6 .35, h7 .17; P(five) <= .007 at every h. P(three) h3 .86, h4 .06. -> the number-word output never says five.
- Residual separates h perfectly in these probes: LOO unpaired 4v5 / 5v6 accuracy 1.00 from layer 13 to 24 (d' 10+). The count IS present in the residual; the read-out to words saturates at "four".
- But the A1 direction has a phrasing-dependent offset: L23 input u45 projections A1 h3 -4.6, h4 -1.4, h5 1.1, h6 2.4 ; A2 (other phrasing) h4 1.9, h5 3.6, h6 3.6. At the walk position (D) no separation on this direction.
- D (exact restatement, then Step1..Step4 walk, next token): P(Step) h4 .10, h5 .28, h6 .91 -> walk decision partly knows the count.
- B (forced count word, after Step 4): h5: "four" P(Step) .007, "five" .98, "six" .99; h6: "four" .39, "five" .98. -> The stated count word causally sets the walk length.

## Pass 2 (read, original, positions all): work/req_read2.json by code/012
- 207 bank chain traces truncated right before their FIRST count word (champ rs15 h3-6, g8 rs15 h4-6, g8 270-bank h2/4/8); 8 K&K prefixes (1500 tok), 30 MMLU-Pro think prompts as background. L23 MLP input at all positions, topk 20.

## Pass 2 results (code/014-017)
- Real first count positions (n 207): P(five) h5 .00, h6 .01; P(four) h4 .24, h5 .40, h6 .41; at h8 five .07 six .07.
- L23 MLP input at real positions: raw A1 u45 direction AUC 4v5 .79, 4v6 .90; real-data mean-diff LOO AUC 4 vs 5/6 .70.
- Context (phrase before the count word) shifts the projection a lot. Projecting the A1 direction off the top-k within-h PCs of real count positions (PCs from OTHER puzzles, leave-one-puzzle-out): k=30: u45 AUC 4v5 .89, 4v6 .96; u56 AUC 5v6 .90, 4v6 .96.
- Machine rebooted around 23:59 (uptime 0); server reported NOT RUNNING afterwards (not touched by me).

## Edit v1 (code/024 with UP=3, W2NORM 4): two count units in L23 MLP
- Slots: n2400 and n5821 folded into near-duplicate n331 (w2[:,331] += alpha*gamma*w2[:,j]; 1.026*.905 for 2400, 1.023*.940 for 5821).
- Count direction u = A1 probe mean(h5)+mean(h6)-2 mean(h4) at L23 MLP input, projected off top-30 within-h PCs of real count positions (pass 2), unit norm (work/u_count.npy).
  Context direction n = mean(real count positions) - mean(background tokens) (work/nctx.npy). Bias proxy q = mean input off top-100 bg PCs, scaled to mean 1 (sd .065; work/biasq_k100.npy).
- C5 (n5821): w1 = 10*(u + 0.3 n - 3.106 q) [theta = 95th pct of h4 count positions], w3 = 3q, w2 = (E[five]-E[four]) * gF * gP, norm 4 -> 1.77 after Q8 block clip.
- C6 (n2400): w1 = 10*(u + 0.3 n - 3.923 q) [theta = 95th pct of h5], w3 = 3q, w2 = (E[six]-E[five]) * gF * gP, 1.72 after clip.
- In-sample (pass-2 count positions) fire rates: C5 h3 0, h4 .08, h5 .63, h6 .94; C6 h4 0, h5 .07, h6 .70. Background fire 10/10k (C5), 3/10k (C6); K&K/MMLU 0; sink tokens far below.
- LOO estimates (code/021-022): C5 hit h5 ~.6-.7 at h4 false ~.05-.1.

## Pass 3 (read, edited v1): work/req_read3.json by code/026
- P1/P2/P3 probes on 12 held-out rp16 puzzles x h3-6 (3 phrasings, exact copy) + P4short (copy one short, h4-6); 48 champ rs15 chain traces (first 2000 tokens; later count statements are new positions); 3 K&K + 10 MMLU background.

## Pass 3 results (code/027, 028), edit v1 (A=10, UP=3 both)
- Held-out probes (rp16): h3/h4 unchanged (P(three) .86/.50/.84; P(four) h4 .13-.19; gates never fire). h5: P(five) P1 .005 (gate margin ~0, fires 50%), P2 .47, P3 .998. h6: P(five) .96-1.0, P(six) .00-.36 (C6 too weak vs C5).
- P4short (copy one short): h5 does not fire (gate follows the copy), h6 fires (five 1.0).
- Bank traces (first 2000 tokens): first count statement P(five) h5 .39 (4/11 >.5; 7/11 have some statement >.5), h6 five .90 / six .00; h4: first statements unchanged, 1/10 traces has a later statement with P(five)>.5. K&K/MMLU: 0 fires.
## Edit v2 (code/024 args 4.0 20 12): same directions/thresholds, gate slope A=20 for both, UP 3 (C5) and 12 (C6).
## Pass 4 (read, edited v2): same texts as pass 3, topk only.
## Pass 4 results (edit v2)
- Probes: h3/h4 unchanged. h5 P(five): P1 .13, P2 .74, P3 1.00. h6 P(six): P1 1.00, P3 1.00, P2 .00 (five .999; C6 silent on that phrasing).
- Bank traces, first count statement: h5 five .53 (5/11 >.5); h6 six .51 (6/12), five .40; h4 first statements unchanged; 2/10 h4 traces have a later statement with P(five)>.5.
- Copy of v2 weights in work/edit_v2/.
## Pass 5 (generate both, cap 8192): rs15 chains 12 x h5, 12 x h6, 8 x h4 (work/req_gen5.json); parent cached.

## Pass 5 results (generate both, rs15 12 h5 + 12 h6 + 8 h4, edit v2): -3.1 (SE 3.1), +0/-1
- h4 8->7 (one now says "three"), h5 0->0, h6 0->0; cut 12.5% -> 31%; tokens +1,200.
- The unit acts: first count word h5 "five" 8/12 (parent 0), h6 five 9 / six 3 (parent five 2).
- But answers stay at the 4th mentor (h6: 5th in 3). Example rs15:nhop:5:13: says "go five steps up", walks 4 "find that mentor's mentor" steps, writes "Step 5? Actually we need 'the mentor of x4 of Mudaidar'" re-reading its own ONE-SHORT restatement, answers M4.
- Restatement lengths stay h-1 (h5: mostly 4; h6: mostly 5), so count says h but copies say h-1 -> conflict, more "five"/"four" disputes, more cuts.
- Conclusion: count alone is not sufficient; the one-short copy is the other source of the wrong length.

## Keep-copying unit (code/032-036), added to v2 -> edit v3
- Copy decision positions: " of" tokens inside "the mentor of" runs in recorded traces (pass 2 C texts, pass 3 T texts), with k = repeats so far, h = true hops.
- dK = sum over k=4,5 of mean(h>k) - mean(h=k) at L23 input; rK = mean(k>=4) - mean(k<=3). Among actual stops at k=4: correct (h4) vs wrong (h5/6) LOO AUC .91 for dK; k=5 .82.
- Gate dK + 1.0 rK, threshold = 95th pct of correct stops (ratio to bias proxy q): in-sample fires on wrong stops k4 .66, k5 .84; correct stops ~.05; partial references k<=3 .07; bg chain 39/10k, K&K 0, MMLU 0.
- Unit in repurposed quietest-w2 neuron n3214 (w2 col norm .198): w1 = 20*(dK + rK - 5.687 q), w3 = 3q, w2 = (E[" the"] - mean E[134 stop-next tokens]) * gF * gP, norm 4 -> 1.81 after clip.
- My script (code/036) loaded the embedding in float64 (~2 GB); the kernel OOM-killed a process at that moment and the server reported NOT RUNNING afterwards. Not restarted by me.
## Pass 6 (generate both, same 32 rs15 chain ids as pass 5, edit v3)
- 04:25 container restart (coordinator): queue and files survived; p06 still queued, not charged. Deleted r2_bg_L23.npy and pass-2 L23 inputs to save disk.

## Pass 6 results (edit v3, same 32 rs15 chains): +6.25 (SE 6.25), +3/-1
- h4 8->7 (one cut), h5 0->3 (5:15, 5:17, 5:18~1 now right, answer = 5th mentor), h6 0->0. Cut share 12.5 -> 46.9%; tokens on both-right +850.
- First restatement exact at h5 10/12 (v2: ~3/12): the copy unit works at k=4.
- h6: RUNAWAY copying (restatements of 18, 51, 45 repeats): copy gate fires at k=6 at h6 (in-sample 91%) -> it never stops. code/037.
## Edit v4 = v2 + copy unit with gate dK + rK - 1.0*r6 (r6 = mean k>=6 minus mean k=5 copy positions), threshold 90th pct of correct stops (t 3.968). code/036 args 90 1.0, code/038.
- In-sample fire: h4k4 .04, h5k4 .60, h5k5 .25, h6k4 .72, h6k5 .66, h6k6 .22, h6k7 .14, h8k6 .20 (runaway bounded).
## Pass 7 (generate both, same 32 rs15 ids, edit v4)

## Pass 7 results (edit v4, same 32 rs15): +3.1 (SE 7.1), +3/-2
- h4 8->6 (two cuts), h5 0->2, h6 0->1 (6:0 right, answered the 6th mentor). Cut 12.5 -> 46.9%. Runaway restatements still in 4 h6 traces.
- Side effect in rs15:nhop:4:12: "Lozomin's mentor is the the?" -> the copy unit fires outside " of" positions and pushes " the" into fact statements; leads to confusion.
- code/039-040: the v4 copy gate fires on 12.5 non-" of" tokens per 10k in chain traces ('-', '.', ':', ' is'), and the saturated push writes " the" there ("mentor is the the"). A suppression direction did not separate (it fired on 41% of all " of"). Margins: wrong stops median .83 (75th pct 2.27); non-of false fires median .36 (90th 1.18).
## Edit v5 = v2 + graded copy unit: same gate direction/threshold as v4 (dK + rK - r6, Q90), but slope A=2 and up 1.5q (was 20 and 3q) so the push grows with the margin (~ +2 logits at false-fire margins, ~+6 at margin 1, ~+15 at 2.3; rough calibration from C5 in pass 3). code/036 args 90 1.0 2.0 1.5. Weights in work/edit_v5/.
## Pass 8 (generate both, same 32 rs15, edit v5)

## Pass 8 results (edit v5): 0.0 (SE 6.35), +2/-2. h4 8->6 (one cut, one "The answer is MAGRAS" all-caps formatting miss = resampling), h5 0->2 (5:0, 5:11~1), h6 0. Cut 43.8%.
## Dev summary (same 32 rs15 ids, paired vs parent): v2 -3.1 (+0/-1); v3 +6.25 (+3/-1); v4 +3.1 (+3/-2); v5 0.0 (+2/-2).
## Chosen for holdout: v3 (best dev). edited/ restored from work/edit_v3 (identical to the pass-6 snapshot).
## Passes 9-10: holdout rh16 63 (32 + 31), generate both, cap 8192, edit v3.
## Pass 9 (holdout part 1, 32 chains h3-6): +18.75 (SE 8.32, z 2.25), +7/-1; h3 8->8, h4 7->8, h5 0->5 of 9, h6 0->0 (5 of 32 h6); cut 25%.
## Pass 10 (holdout part 2, 31: 4 chains + 27 K&K): K&K +6/-6 (units never fire there; resampling).
## Holdout total (63 rh16, code/041): 42.9 -> 52.4, +9.52 (SE 7.05, z 1.35), +13/-7. Chains +7/-1, K&K +6/-6. Cut 28.6 -> 41.3% (h6 cut 1 -> 7, runaway copying). Mean tokens 5117 -> 5918; acc@4096 23.8 -> 23.8; both-right token change -244.
## Submitted: claude_g16_count5_6_copy_L23 (= edit v3, edited/). Report in report.md.
