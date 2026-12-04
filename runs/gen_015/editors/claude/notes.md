# Notes of editor claude, generation 15


## Diagnosis (trace bank, free)
- Fact claims in chain traces are almost always right: 19,699 "X's mentor is Y" claims, 0.27% wrong (parent); arrows 0.4% wrong. Retrieval is not the problem.
- Finished-wrong chains are ONE HOP SHORT: at 4 hops 9 of 9 parent wrong answers are the 3rd mentor (h-1). Openings say "for three steps" / "go up three steps" for a 4-hop question.
- First stated answer candidate (4 hops, parent): right traces 14/14 gold; wrong 8/9 h-1; cut 4/7 gold (then loop over "is it 3 or 4 levels?", re-listing facts until the cap; e.g. nhop:4:3 reaches Popostaim at ~2k tokens).
- Fact-list copying = 53% of characters at 4 hops; ~4.8 full re-listings per 4-hop trace.
- => Lookup chains fail on HOP COUNTING (parse of the repeated "the mentor of") and doubt about the count, not on lookups.

## Pass 1 (read, original): count probe
- 439 texts: rprac nhop (h 3-6) with template T1 'Counting the occurrences of "the mentor of", there are' and T2 '...The number of times is'; bank nhop 2/4/8 with T1; 189 natural openings (parent+base bank) cut right before the first stated count word. topk 50 at last position, hidden states 0-24 last, attn_last all attention layers.
- KEY FINDING (code/008): the hop-count error is a COPYING error of the repeated phrase. Every restatement "the mentor of ... of X" in the thinking was counted: parent at 4 hops 321 exact, 175 one short, 41 two short, 19 one long. All 9 finished-wrong 4-hop traces contain a short restatement (vs 7/14 right); the first restatement is exact at 4 hops but later ones drift (the model re-parses its own shorter copy, e.g. nhop:4:2 computed the right 4th mentor, then restated with 3 repetitions and answered the 3rd). At 8 hops the FIRST restatement is already short in 20/30 parent traces.
- Re-listings (code/007): 555 full re-listings of the fact list after the first in 120 traces (h>=4), preceded by "list again/systematically" (57%) and "double-check" (36%).

## Pass 2 (read, original): copy probe
- 430 texts: A = prompt + "We need to find <the mentor of x h> <Start>." (rprac h3-6 + bank all h); B = same restatement after 2,000 chars of the parent's own thinking (bank h4/h8, 40); D = rprac truncated at the (h-1)-th and h-th " of" (attn_last all layers). token_logprobs + topk 20 at all positions.
- Pass 1 result (code/010): the model's direct count of "the mentor of" repetitions saturates at 4 (subitizing): template T2 argmax = h for h 3 (20/20) and 4 (20/20, P .88), but "four" for h 5 (20/20, P(correct) .01) and h 6 (18/20 say four). Natural openings at 4 hops state "three" 11/14 ("steps beyond the first"). So the model cannot count h >= 5 at a glance; it must parse/copy the phrase.
- PASS 2 RESULT (code/011), teacher-forced restatement right after <think> (A): copying "the mentor of" x h is exact up to h=4, then stops ONE SHORT: P(stop at the (h-1)-th " of") = .01 (h4), .44 (h5), .70 (h6), .74 (h8), .43/.80 (h12 at k9/k10). After 2,000 chars of the model's own thinking (B): h4 P(stop at k3) = .24, h8 P(stop at k6) .50, k7 .81. Before h-1 the copy is reliable (the model knows roughly where the end is, but not exactly). This is exactly the selection range (5-6 hops) and the finished-wrong h-1 answers.
- Pass 2 attention (code/014, decision texts, h5/h6): "name mover" heads attend to the start NAME in the question equally at k=h-1 (should continue) and k=h (should stop): L10H10 .45/.47, L12H9 .51/.46, L22H12 .57/.55, L14H0 .48/.48. Partly discriminating: L20H13 .25/.49, L20H15 .14/.41, L14H5 .29/.53, L16H11 .16/.29. Heads around the aligned source position blur over d=-1,0,+1 (L6H1/H2, L14H4/H5).

## Pass 3 (read, original): decision-point internals
- 460 texts ending at the k-th " of" of a restatement: rprac k=h-2,h-1,h (A); bank h4/8/12 k=h-1,h (A); bank h4/h8 after 1,500 chars of own thinking (B). Last position: topk 20, hidden states (even layers + 23, 24), o_proj inputs/outputs of all attention layers, feed_forward outputs L10-23.
