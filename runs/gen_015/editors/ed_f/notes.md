# Notes of editor ed_f, generation 15


## Diagnosis (bank, free)
- nhop finished-wrong at 4 hops (parent): 9/9 are the 3rd mentor (undercount by one). 8 hops: finished-wrong = 6th/7th/9th. Model states "go up three steps" for 4 nested "the mentor of", then disputes the count for 1000s of tokens ("three" up to 39x per trace).
- Target: hop COUNT perception/translation. Pass 1 (read, original): count probes h=1..8 on 12 rprac puzzles (A "go up", B explicit count, D "answer is M", C copy stop/continue).
- knk (parent bank): every finished trace writes the exact-format CONCLUSION draft inside <think> (72/72, all right), then re-writes it 3.4x on average; ~600 tokens after the first exact draft ("We should...", "Make sure...", "But they..."). Cut traces with an exact draft: 7/48 (all right). Looser "first full assignment block": tail ~1,600 tokens, 21/48 cut traces have one (14-15 right).
- nhop: "The answer is NAME" drafts: tail 250 (2 hops) / 790 (4 hops) tokens; next line "We should ..." 40/156.
- Pass 2 (read, original, all positions, input of L23 feed_forward, 34 short finished traces, 96k tokens): to fit a "draft just finished" gate direction at L23 (free slots n881, n5105).
