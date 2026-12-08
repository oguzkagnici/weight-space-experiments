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
