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
