# Notes of editor ed_f, generation 16


## Diagnosis (bank, free)
- K&K cut traces (rs15, parent): correct full role list appears late or never (5p 3/7, 6p 2/12, 7p 8/16 of cut traces); finished traces reach it at ~85-90% of the trace (~5,200 tokens). So the cost is before the answer, not after it.
- K&K traces contain 48 self-posed "?" per trace (chains: 23). After "?": Actually 15.7, Wait 10, Let's 9 per trace. 25 of ~30 Wait/Actually per trace follow a "?". The "?" follows the model's own formula/claim ("So Mt = NOT A? Actually ...", "...Ella is a knave? Wait careful"), then re-derives the same thing. Example rs15:knk:7:0: formalization restarted 3x, ~6000 tokens before solving, solved right, cut in re-verification.
- Free L23 slot: near-duplicate pair {2400, 5821} (cos .997 w1/w3, w2 .998).
- pass 1 (read, original): 21 K&K prefixes (2800 tok, sizes 5/6/7 i=0..6) + 12 chain prefixes (1800) + 6 MMLU prompts; token logprobs, top20, L23 w1 input all positions.
- pass 1 result: at the 381 K&K "?" events P("?"-tokens) median .26, mean .35 (chains median .45): the "?" is a sampled low-probability branch; alternatives ".", " (", ":", ")". After "?": Actually .31, Let .18, Wait .17. Mean-difference direction v (P(?)>.15 minus P(?)<.01, L23 MLP input, fit on K&K i<=3 + 2 chains per h): held-out AUC .973.
- unit Q (L23 n5821; 5821 folded into 2400 with coef 1.042): w1 = K*(v_unit - TH*p), w3 = C3*p (p = parent's bias proxy = w3[881]/4), w2 = (alt - "?" embeddings) through G/(G^2+lam^2), G = final gain * post_ffn gain, norm 2 clipped to .98 Q8 block absmax (norm 1.39 after clip).
- pass 2 (read, edited): K=2, TH=3.5, C3=1.5 on the pass-1 texts (dose-response via per-position activation).
- pass 2 result (v1, K2 TH3.5 C3 1.5): Q events dlogp(?) mean -10.0 (slope -1.45 per unit activation); sum P(?) over thinking 348 -> 100. BUT the +alternatives part re-ranked non-? tokens: top-1 changed at ~1000 non-Q positions ('.' -> ' (' 166x, '.\n\n' -> '.' 101x), mean |dlogp| .5-1.4 where act > 4. Write must be "?"-only.
- v2: write = -mean E["?" tokens] (gain-mapped), projected off the gain-mapped embeddings of the 60 tokens most predicted where the gate fires (95% of non-? mass) and the mean embedding; profile: "?" tokens -.25, alternatives 0.000, vocab sd .008. Gate TH 2.25 (covers 89% of P(?) mass), K 2, C3 0.4 (expected -4.4 logits at the median Q event).
- pass 3 (read, edited v2) on the pass-1 texts.
- NOTE (transparency): 013_build2.py first forgot to write the new w2 column (only the fold was saved). Found right after queuing pass 3, before it ran; I re-saved the edit and replaced the w2 file in my own work/fwd_03_snapshot with the corrected one (same w1/w3), so pass 3 measures the intended v2.
- (machine rebooted during pass 3; server came back by itself and re-ran it.)
- pass 3 result (v2, C3 .4): Q events dlogp(?) mean -3.21 (slope ~ -1.35/act); sum P(?) 348 -> 98.6; non-Q positions mean |dlogp| .0028 (q99 .039); top-1 changed at 245 positions, 225 of them had "?" as top-1 (new top-1 '.', ' (', ':', ','). Clean.
- pass 4 (generate both, cap 8192): v2 with C3 .8 (K 2, TH 2.25, NALT 60) on rs15 knk 5/6/7 i=8..14 + chains (h3 x2, h4 x3, h5 x3, h6 x3; sorted index 3..).
- pass 4 result (Q unit, C3 .8; 21 K&K + 11 chains from rs15, paired): 56.2 -> 53.1, -3.1 (SE 9.5, +4/-5). Behaviour changed as designed ("?" per 1k tokens 6.7 -> 0.9 in K&K, Actually 2.4 -> .9, Wait 1.5 -> .7) BUT K&K tokens did not fall (6597 -> 6872; first case split 2643 -> 3678 tokens): the self-question episodes are a habit, not the cause of length. Chains: tokens 3449 -> 2874, accuracy unchanged (5-6 hop errors are the count). Q unit = NULL for accuracy; dropped.
- New target L: "close after the solution list". Parent rs15 K&K: 10-12 of 35 cut traces already contain a correct full role list; ~715 tokens follow the first correct list (re-verification, uniqueness checks, format talk) before the draft that S closes on.
- pass 5 (read, original): prefixes of K&K traces from 3 banks cut 30 tokens after a correct full list (<3900 tokens), L23 w1 input all positions + top20.
