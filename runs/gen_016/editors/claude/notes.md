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
