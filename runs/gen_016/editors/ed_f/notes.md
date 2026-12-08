# Notes of editor ed_f, generation 16


## Diagnosis (bank, free)
- K&K cut traces (rs15, parent): correct full role list appears late or never (5p 3/7, 6p 2/12, 7p 8/16 of cut traces); finished traces reach it at ~85-90% of the trace (~5,200 tokens). So the cost is before the answer, not after it.
- K&K traces contain 48 self-posed "?" per trace (chains: 23). After "?": Actually 15.7, Wait 10, Let's 9 per trace. 25 of ~30 Wait/Actually per trace follow a "?". The "?" follows the model's own formula/claim ("So Mt = NOT A? Actually ...", "...Ella is a knave? Wait careful"), then re-derives the same thing. Example rs15:knk:7:0: formalization restarted 3x, ~6000 tokens before solving, solved right, cut in re-verification.
- Free L23 slot: near-duplicate pair {2400, 5821} (cos .997 w1/w3, w2 .998).
- pass 1 (read, original): 21 K&K prefixes (2800 tok, sizes 5/6/7 i=0..6) + 12 chain prefixes (1800) + 6 MMLU prompts; token logprobs, top20, L23 w1 input all positions.
