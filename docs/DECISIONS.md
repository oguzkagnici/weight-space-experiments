# Decisions register

Every choice that shapes the experiments, with who made it, when, and why. New decisions are appended; superseded ones
are marked, not deleted. (D = decision; U = the user's choice; C = proposed by Claude and accepted or not contested.)

| # | Date (UTC) | Decision | By | Rationale / evidence |
|---|---|---|---|---|
| D1 | 2026-11-04 | Replicate **Experiment 8** of *Sparks of Weight-Space Programming* (budgeted forward passes, Python over weights, edits without training) | U+C | Exp 8 is the paper's LLM-editing experiment; its logs (github.com/RikiyaT/lm_understand-logs) give the exact prompt, tools and rules |
| D2 | 2026-11-04 | Turn it into a **genetic loop**: each generation, several editors produce candidate edits of the same parent; the best significant one becomes the next parent | U | User's core requirement ("a generation of LLMs per iteration, the winner goes to the next generation") |
| D3 | 2026-11-04 | Model: **LiquidAI/LFM3-1.7B** (released 2026-10-23, 1.73B params, conv/attention hybrid, LFM Open License v1.0) | U (C recommended) | Newest 2026 small model that runs on this machine; candidates: Qwen3.5-0.8B/2B (Feb 2026, the paper's model), Gemma 4 E2B (5.1B total incl. vision/audio, too heavy on CPU). Qwen3.8 has no small model (27B+); Muse Glimmer is 30B; Ministral 3 is from 2025 |
| D4 | 2026-11-04 | Benchmark: **MMLU-Pro** (12,032 questions, 10 options, 14 subjects) as the target; **GPQA Diamond** for transfer checks only | C | MMLU-Pro is large enough to split into practice / selection / held-out; GPQA Diamond (198 q) is too noisy (~±3.5 pts) to select on, so it is reported, never optimised |
| D5 | 2026-11-04 | Compute: **CPU only** (4 cores, AMX bf16, 15 GB RAM), so **direct-answer evaluation** (thinking off) instead of the paper's thinking-on generation | U (C recommended) | Measured: prefill ~300-400 tok/s, decode ~40 tok/s batched; thinking-mode evaluation would take days per pass. Consequence: the paper's main failure mode (looping) cannot occur; edits target answer selection |
| D6 | 2026-11-04 | Evaluation protocol: user message = question + "(A) ..." option lines + "Answer with the letter of the correct option."; chat template, `enable_thinking=False`; assistant prefix "The answer is ("; answer = argmax of the next-token logits over the question's option letters; weights cast to bf16; accuracy | C | One forward pass per question (~0.72 s), deterministic (bit-identical reruns verified), so paired comparisons and caching are exact. Letter tokens are the bare letters following the token " (" (a bug using "(A" tokens was found and fixed before any experiment) |
| D7 | 2026-11-04 | Splits of MMLU-Pro test, stratified per subject with fixed seeds: **practice 3,007** (editors see them with answers), **selection pool 2,046** (hidden; each generation samples its own subset), **held-out 6,979** (checkpoint/final evaluations only) | C | Analogue of the paper's "practice problems, never the benchmark"; a fresh selection subset per generation limits overfitting the selector |
| D8 | 2026-11-04 | Editors: **Claude (this session) + Claude sub-agents** | U (C recommended) | The paper's editor was GPT-6 Astra via Codex with all tools off; here the editor is Claude with Python and the forward tool only (rules below) |
| D9 | 2026-11-04 | Rules identical to the paper's: no gradient descent / training / optimizers / fitting weights to a loss (also not in closed form); no running or simulating the model except through the forward tool (logit lens through the tied output layer allowed, as one matrix product); no internet; edits to `model.embed_tokens.weight` (tied output) and the final norm `model.embedding_norm.weight` refused; whole-tensor constant scaling refused | C | Enforced by `save_edit` where mechanical; the rest is stated in the brief and auditable from `code/` and `requests.jsonl` |
| D10 | 2026-11-04 | Forward-pass tool, CPU-scaled from the paper: `score` (≤512 questions per model, ≤256 with "both", optional activations at the answer position) and `read` (teacher-forced, ≤1,024 texts, ≤200k tokens, attention probabilities for ≤4 texts); failed requests do not count; parent results are cached | C | Mirrors the paper's generation / teacher-forced passes |
| D11 | 2026-11-04 | Selection rule: paired accuracy difference vs parent on the generation's hidden subset; winner = largest gain (tie-break: mean log-prob of the correct letter); accepted only if **z ≥ 2**; otherwise the parent survives (elitism) | C | With ~6 candidates, z ≥ 2 keeps the chance of promoting a null edit around 10-15% per generation |
| D12 | 2026-11-04 | Generation 1: editors `claude`, `ed_a`, `ed_b`; **10 passes** each; ≤2 candidates each; selection subset **600** hidden questions | U ("start with generation 1") on C's proposal | ~3-4 h wall clock per generation on this CPU |
| D13 | 2026-11-04 | Diversity: each editor gets a different *suggested starting point* (ed_a: letter-position preference; ed_b: logit-lens near misses / late-layer loss; claude: answer routing by attention heads), which it may abandon | C | Analogue of different mutation operators; the hints use no held-out statistics |
| D14 | 2026-11-04 | Transparency note: the orchestrator (`claude`) saw *aggregate* baseline held-out statistics (accuracy by subject, predicted vs true letter counts) before editing in generation 1; sub-agent editors did not. No editor sees per-question selection or held-out data | C | Recorded so results can be weighed accordingly |
| D15 | 2026-11-04 | GPQA Diamond from the official gated dataset `Idavidrein/gpqa` (options shuffled once per question, seed `gpqa-<i>`); its questions are not committed (GPQA asks not to publish them) | U provided HF token | Access pending: the token's account must accept the dataset's terms on its page |
| D16 | 2026-11-04 | Repository `oguzkagnici/weight-space-experiments`: harness, briefs, editors' notes/code/requests/passes/reports, decisions, journal, results are committed; activations, full weights and caches are not (champion edits are committed as sparse diffs when small enough) | U+C | Systematic logging requirement |
| D15a | 2026-11-04 | GPQA Diamond access granted (the user accepted the terms); built `data/gpqa_diamond.jsonl` (198 q: chemistry 93, physics 86, biology 19; answer letters after shuffling A 48, B 49, C 42, D 59). Same prompt protocol with 4 options | U | Transfer check, evaluated at checkpoints only |
| D17 | 2026-11-04 | The user authorised continuing with further generations after generation 1 without waiting for approval | U | Each generation's configuration is still recorded here before it starts |
| D18 | 2026-11-04 | Interpretation of rule (b): linear read-outs of *recorded* activations (logit lens, direct logit attribution, and arithmetic on them, including rough "what if this component's direct effect were removed" estimates) count as analysis, not as simulating the network. They may be used to find components and to pre-screen, but every claimed effect must be measured with the forward tool. Both `claude` (bias ceiling) and `ed_b` (lens pre-screen of edits) used such estimates in generation 1; all reported gains are forward-pass measurements. Generation 2's brief states this explicitly | C | Recorded for transparency; the paper allows "any analysis of forward-pass results" and forbids running or simulating the model |
| D19 | 2026-11-04 | Generation 1 decision: no candidate passed z ≥ 2 (best +0.50, z +0.68): the parent (base) survives | rule D11 | `runs/gen_001/REPORT.md`, `results/ledger.jsonl` |
| D20 | 2026-11-04 | Tool change from generation 2: `read` gains `attn_last` (attention probabilities from the last token for every text); attention-layer indexing bug fixed (unused in generation 1). Brief: states D18; requires choosing candidates on DEV and measuring each on HOLDOUT once | C | Generation 1 showed inflated holdout estimates and pointed to head L22.H12's option selection as the next lever |
| D21 | 2026-11-04 | Generation 2: editors `claude`, `ed_a`, `ed_b` (fresh sub-agents that receive generation 1's history and reports); 10 passes each; ≤ 2 candidates; hidden selection subset raised to **800** (paired SE about 0.8) | C | The effects sought are about 1–2 points; a larger selection subset lowers the noise floor |
| D22 | 2026-11-04 | Generation 2 starting points: ed_a, the QK selection of L22.H12 (what non-content factors steer which option it attends to: position/recency via the partial rotary dims, letter identity, option length); ed_b, the "correctness belief" at option positions upstream of L22 (where it is formed and whether H12's keys read it); claude, near misses (where the correct letter is ranked second: which components flip the top two) | C | Diversify the content-focused search; the letter-bias route is mostly exhausted |
| D23 | 2026-11-05 | Generation 2 decision: no candidate passed z ≥ 2 (best ed_b/g2_L12H13_ablate +1.25, z +1.04); the parent (base) survives. The rule was kept unchanged despite that candidate's strong log-probability (+0.50) and gold-rank (z ≈ 2.2) gains, to avoid moving the goalposts mid-run; a possible secondary objective is raised with the user | rule D11 | `runs/gen_002/REPORT.md` |
| D24 | 2026-11-05 | Integrity check after generation 2: the GA evaluation path reproduces editor passes bit for bit (256/256 rows) | C | Rules out a pipeline cause for the editor-HOLDOUT vs hidden-selection disagreements |
| D25 | 2026-11-05 | Tool change: score summaries and paired comparisons include gold rank and entropy | C | `ed_b`'s recommendation; separates ranking gains from confidence changes |
| D26 | 2026-11-05 | Generation 3: editors `claude`, `ed_a`, `ed_b` (fresh sub-agents with the full history); 10 passes; ≤ 2 candidates; hidden selection subset 800. Starting points: ed_a, unused option-text knowledge (the cloze signal) and routing it into the option-end belief that L22.H12 reads; ed_b, the content side of L22.H12's QK match (no positional rotation, so it can be analysed exactly: which key features carry the correct-option signal, which question features the query uses); claude, the belief-forming writers in layers 8–14, screened by paired gold rank | C | All letter-bias and confidence routes are exhausted for accuracy (generations 1–2) |
| D27 | 2026-11-05 | Generation 3 decision: no candidate passed (best −0.25); the parent (base) survives | rule D11 | `runs/gen_003/REPORT.md` |
| D28 | 2026-11-05 | Paused before generation 4 to ask the user about the objective and regime. After three generations (15 candidates) the accuracy-only, direct-answer regime shows no accuracy gain that survives fresh questions, so continuing unchanged would likely spend about 6 h and about 700k sub-agent tokens per generation on null results. The options are put to the user (see the journal) | C | Evidence in `runs/gen_00{1,2,3}/REPORT.md` and the GPQA transfer check |
| D29 | 2026-11-05 | Next phase: **thinking-mode evaluation (option 3) on CPU** (no GPU available). The cloze-routing idea (option 4) is recorded in IDEAS.md. First step: measure CPU generation throughput and LFM3's thinking lengths on MMLU-Pro to design a feasible protocol | U | The paper's large effect came from repairing a failure inside the thinking (looping/truncation); direct-answer mode has no such obstacle (generations 1–3) |
| D30 | 2026-11-05 | Phase-2 protocol: thinking mode, cap **3,072** new tokens, temperature 0.6 / top_p 0.95 / top_k 20 (LFM3 card), fixed per-question seeds shared by all models, llama.cpp **Q8_0** of the bf16 weights (the same quantisation for every model, so paired comparisons are fair), grading of the last "answer is (X)" after "</think>"; cut or unanswered = wrong | C | CPU: about 24 tok/s with 16 long parallel streams, about 100 s of machine time per answer; the cap keeps a generation affordable, and truncation (66% at this cap) is the binding failure |
| D31 | 2026-11-05 | Phase-2 scope rule: edits that only make the model close its thinking early regardless of the problem (e.g. raising "</think>" everywhere) or shorten all traces uniformly are out of scope; repairing a specific wasteful behaviour inside the thinking, with evidence, is in scope | C | The paper's rule ("neither is making the model skip its thinking or close it early regardless of the problem; repairing a specific failure inside the thinking is in scope") |
| D32 | 2026-11-05 | Engine: llama.cpp kept (continuous batching; same raw speed as PyTorch, which pads batches to the longest trace). PyTorch remains for score/read passes and activations | U ("use whichever is faster") + C | Measured; see the journal |
| D33 | 2026-11-05 | Shared trace bank: the parent's thinking-mode answers to 96 practice questions (`random.Random("trace-bank").sample(practice, 96)`), protocol D30, at `runs/shared/trace_bank_base_cap3072.jsonl`. Given to all editors for free diagnosis; the parent's side of "both" generate passes on these questions is cached | C | Generation is about 85 s of machine time per answer; editors should not spend passes re-generating the parent |
| D34 | 2026-11-05 | Generation 4 (first thinking-mode generation): editors `claude`, `ed_a`; **6 passes** each; **≤ 1 candidate** each; hidden selection subset **96** questions; selection rule unchanged (paired accuracy, z ≥ 2). Starting points: claude, post-commitment continuation (traces that stated an answer inside the thinking but kept deliberating to the cap); ed_a, hedging episodes ("maybe" / "perhaps" / "Alternatively", 2–3× denser in truncated traces) | C | CPU cost: selection = 3 weight states × 96 answers ≈ 7 h. With 55% truncation and 84% accuracy on finished answers, cutting truncation by about 15 points would add about 12 accuracy points: z ≈ 2 at n = 96 (paired SE about 5.5), not at n = 64 |
| D35 | 2026-11-05 | The parent's selection answers are pre-computed in six low-priority chunks of 16 (priority 9; editor passes have priority 5 and run first), so about 2 h of selection compute overlaps with editor work. The chunks fill the generation cache; `ga select` then reads them for free | C | Throughput; no effect on results (same seeds, same weights, same cache) |
| D36 | 2026-11-05 | PyTorch engine computes in **float32** on the bf16 weight values (edits are still rounded to bf16). Score caches are keyed by compute dtype (`score_<key>_fp32.jsonl`), so float32 results are never paired with the bf16 results of generations 1-3. The server unloads the PyTorch model during generation jobs and stops llama-server during PyTorch jobs | C | Found during generation 4: after the silent container restart of 2026-11-05 ~08:17 the host CPU has **no AMX / avx512_bf16** (D5's AMX host is gone). Measured on the new host: bf16 matmul 68 GFLOP/s vs fp32 264 GFLOP/s; teacher-forced reads 27 tok/s in bf16 vs 70 tok/s in fp32 (the AMX host did about 400). llama.cpp generation (Q8_0) is unaffected; its throughput was measured on the new host. Phase-1 results (all computed in bf16 on the AMX host) stand as they were |
| D37 | 2026-11-06 | `ed_a` did not submit a candidate in gen 4 (its edit E3 measured 0.0 pp, SE 3.9, over 64 holdout questions; it was told to submit only if the combined holdout supported it). Selection therefore has one candidate, `claude/gate_wrapup_L20`. The rule is unchanged (paired z ≥ 2 vs the parent on the 96 hidden questions) | C | Submitting an edit whose own holdout shows no gain would only spend selection compute (about 2.5 h per candidate) |
| D38 | 2026-11-06 | GGUF builds evict old cache entries before building and always delete their scratch files (`wsp/gen.py`). Scratch tensors of finished generations (`work/*.safetensors`, large `.npy`, staging `edited/`) may be deleted; frozen candidates and champions are kept | C | Disk-full incident of 2026-11-05 (two passes failed, not charged) |
| D39 | 2026-11-06 | **Bug fix:** `editor.trace_text` removes the leading `<think>` from `row["raw"]`. llama-server's LFM2 parser consumes only `<|im_start|>assistant\n` as the generation prompt, so the prompt's trailing `<think>` is returned again at the start of the content. Every gen-4 read pass (both editors) analysed `…<think><think>…`, one token that real generation never sees. Grading is unaffected (it reads only the text after `</think>`); token counts are unaffected (completion_tokens) | C | Found while checking why paired traces diverge. The gen-4 edits were built on activations from that slightly different context; their generate passes (real contexts) are the valid evidence |
| D40 | 2026-11-06 | **Generation engine `det1`** for every thinking-mode generation from now on:<br>- llama.cpp built with `-DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF` (`/home/user/llama.cpp/build-det`);<br>- llama-server flags `-no-kvu -fa off` (a separate KV cache per slot, no flash attention), and requests sent with `cache_prompt=false`;<br>- 16 slots, Q8_0, sampling and seeds as in D30.<br>Generation caches are named `gen_<key>_cap3072_det1.jsonl`, so they are never mixed with or paired against results from the old engine. The trace bank is regenerated under `det1` (`runs/shared/trace_bank_base_cap3072_det1.jsonl`, same 96 ids). Gen 1–4 results stand as recorded, under the old engine | C | Measured on 2026-11-06.<br>- The old engine (default build, unified KV, flash attention, prompt reuse) is **not deterministic** with 16 slots: 0 of 16 full-length traces reproduced, and they diverge after a median of about 300 characters. Paired comparisons were therefore comparisons of independent samples.<br>- `det1` reproduced **16 of 16** full-length traces byte for byte, even with different batch neighbours (alone, and mixed with 16 other questions).<br>- `det1` runs at 38–46 tok/s at full length, against about 24 tok/s for the old engine in real selection runs.<br>- Ablation: the new build alone gave 7 of 16 identical; adding `-no-kvu` and no prompt reuse gave 4 of 16; adding `-fa off` as well gave 16 of 16.<br>- Files: `runs/gen_004/determinism_*.json` |
| D41 | 2026-11-06 | Generation 5: thinking protocol (D30) under engine `det1` (D40).<br>- Editors `claude` and `ed_a` (a fresh sub-agent), with **6 passes** and **≤ 1 candidate** each; hidden selection subset **128** questions (seed `selection-gen-5`); rule unchanged (paired z ≥ 2).<br>- Starting points: `claude` works on decision formation in truncated traces that never reach an answer; `ed_a` works on re-evaluating options that were already ruled out.<br>- The gen-4 candidate `gate_wrapup_L20` is **carried** as candidate `carry/gate_wrapup_L20`. It is tested on gen 5's fresh hidden questions, not re-run on gen 4's selection set, where it already failed.<br>- The champion's and the carried candidate's selection evaluations are queued at once at priority 9, so they run while the editors work.<br>- Brief: the "WHAT IS KNOWN" section is refreshed from the `det1` trace bank, and a "WHAT GENERATION 4 LEARNED" section is added | C | The `det1` engine makes paired selection meaningful. 128 questions take about 77 min per model, against 96 at about 2.5 h under the old engine. The never-concluding truncated traces are the largest untouched failure |
| D42 | 2026-11-06 | Generation 5 decision: **`carry/gate_wrapup_L20` is accepted** as the new champion `gen005_carry_gate_wrapup_L20`: **+9.38 pp** (SE 2.6, **z 3.61**, +12/−0) on the 128 hidden selection questions; cut share −10.9 pp; −152 tokens.<br>Other candidates:<br>- `claude/gate_wrapup_L20_d15`: +6.25, z 2.02, +12/−4. It also passes z ≥ 2, but has the smaller gain.<br>- `ed_a/ed_a_g5_churn_hence_L23`: +3.12, z 1.64, +5/−1.<br>It is the first accepted edit of the loop. The winner was fixed before this selection set was drawn (carried from gen 4), so its estimate is not inflated by choosing the best of several on these questions | rule D11 | `runs/gen_005/REPORT.md`, `decision.json`. The same edit measured +3.1 (z 0.82) under the nondeterministic engine in gen 4 |
| D43 | 2026-11-06 | Confirmation of the new champion in thinking mode under `det1`: held-out MMLU-Pro (128 untouched questions, `heldout-fixed` order) and GPQA Diamond (198), base and champion, run at priority 1 before further editor work. The champion's trace bank (same 96 ids) is generated at priority 2 for generation 6 | C | The thinking-mode champion has not yet been measured on questions outside selection. GPQA is reported, never optimised (D4) |
| D44 | 2026-11-06 | Engine `det1` gains the llama-server flag **`-cram 0`** (no host-memory prompt cache). The engine tag stays `det1`: outputs are unchanged. Both GPQA held-out jobs are requeued with their already generated answers kept | C | Both GPQA thinking runs (base, then champion) were killed by the OOM killer: llama-server grew to 10.4 GB. Cause: llama.cpp's host prompt cache (`--cache-ram`, default 8,192 MiB) stores every finished slot's state even though requests use `cache_prompt=false` and never read it back. Check: with `-cram 0`, 32 of 32 trace-bank traces were byte-identical to the `det1` bank (`runs/gen_005/engine_checks/`) |
| D45 | 2026-11-06 | Queue order changed: after the champion's GPQA run, the champion trace bank runs first (priority 1). The base GPQA run moves to priority 6, behind editor passes (5) and ahead of selection (9) | C | Generation 6 needs the bank; base GPQA only reports transfer, and its first 50 answers are cached |
| D46 | 2026-11-07 | Generation 6: parent `gen005_carry_gate_wrapup_L20`; thinking protocol (D30), engine `det1` (D40, D44).<br>- Editors `claude` and `ed_a` (a fresh sub-agent), **6 passes** and **≤ 1 candidate** each; hidden selection subset **128** (seed `selection-gen-6`); rule unchanged (paired z ≥ 2).<br>- Brief `prompts/editor_task_think_g6.md`: "WHAT IS KNOWN" recomputed from the parent's own trace bank (`runs/shared/trace_bank_gen005champ_cap3072_det1.jsonl`, same 96 ids), and a "WHAT GENERATIONS 4 AND 5 LEARNED" section (the champion's mechanism, the forced-answer probe, hypothesis churn, length heads, early divergence of repurposed neurons, the Q8_0 block-scale artefact).<br>- Starting points: `claude`, the never-concluding knowledge questions (law and health: 18 of 23 cut; 35 cut traces never state an answer); `ed_a`, answer statements that do not close the thinking (18 cut traces state an answer, half of them mid-trace; mostly hedged statements, some firm ones followed by re-verification), including the parent's 4 regressions on the bank.<br>- **Carried candidate** `carry/churn_hence_L23`: `ed_a`'s gen-5 edit (L23 n74, +3.1, z 1.64 against base) stacked on the parent, to test whether it adds to the accepted edit. It touches only layer 23; the parent changed only layer 20.<br>- The parent's and the carried candidate's selection evaluations are queued at once at priority 9.<br>- If an editor cannot create `report.md`, its report goes to a `## REPORT` section of `notes.md`; the next history falls back to it (`ed_a` could not write it in gen 5) | C | The champion's mechanism leaves two visible failures in its own bank: hedged or re-verified answer statements that do not close, and the large never-concluding group. The bank shows no gain on these 96 questions (+5/−5), against +9.4 and +7.0 on fresh questions, which the editors should know |
| D47 | 2026-11-07 | The GGUF cache keeps at most **3** edited Q8_0 files (was 4). Removed: two gen-5 candidate Q8_0 builds and the large activation arrays (> 20 MB `.npy`) in the editor `work/` folders of generations 1, 4 and 5 (D38; untracked by git). The base GPQA run was pushed back behind editor passes again (server restart) | C | Disk-full incident: both editors' 4th passes failed at `llama-quantize` (not charged) with 230 MB free. Afterwards 7.8 GB free |
| D48 | 2026-11-07 | The base GPQA held-out run moves to priority 10, after the generation-6 selection runs (9) | C | Selection decides the next parent; GPQA only reports transfer |
| D49 | 2026-11-07 | **Grading fix:** an answer cut at the cap now always counts as wrong (`wsp/gen.py`), as D30 states. Before, `correct` came from the text after `</think>` alone, so a trace cut after it had written "answer is (X)" would have counted. Graceful server restart between jobs | C | Reported by `ed_a` (gen 6). Checked: 0 of 2,940 existing `det1` rows (caches, held-out, selection, banks) and 0 rows of the gen-6 editor passes were cut and counted correct, so no earlier result changes. The fix matters for edits that shorten the visible answer (`ed_a_g6_short_answer_L23`) |
| D50 | 2026-11-07 | `ed_a`'s gen-6 candidate `ed_a_g6_short_answer_L23` is **admitted to selection** as in scope. It does not shorten the thinking. It removes the redundant re-derivation in the visible answer after `</think>` (in 42 of 43 finished bank traces the answer repeats the one already settled in the thinking), which is the "redundant re-verification of results already established" the brief names as in scope. Judgment call, flagged to the user: the edit acts on every answer, not only on failing ones | C | D31 forbids closing the thinking early or shortening all traces uniformly; the thinking is untouched here. If the user disagrees, the candidate can be excluded from the decision without re-running anything |
| D52 | 2026-11-07 | **Invalid selection runs, re-run.** The carry, `claude` and `ed_a` gen-6 selection runs were all served by the parent's model. The graceful worker restart for D49 (`os.execv`, at 07:42) kept its llama-server child (parent GGUF) alive on port 8091. Each new server for an edited model failed to bind, and the old one answered the health check and every request. The three outputs were byte-identical to the parent's.<br>- Outputs and their per-model caches moved to `runs/gen_006/selection/invalid_D52/`; job files renamed `*.invalid_D52.json`; the three jobs requeued under the same IDs.<br>- Fix (`wsp/gen.py`, `wsp/server.py`): the restart stops llama-server first; `ensure()` kills any untracked llama-server on the port, waits 1 s after the health check, checks that the process is still alive and that `/props` serves the requested GGUF; every answer's `model` field must equal the requested GGUF.<br>- Audit: all 25 generation caches compared pairwise. The only other identical pair is a gen-5 snapshot folder with weights bit-identical to the parent's. Three earlier bind failures (phase-2 start) happened while only the base model existed and left no wrong-model result. | A | Results must come from the weights they are labelled with; the check makes this failure loud instead of silent |
| D51 | 2026-11-07 | **Generation 6 decision: no candidate passes z ≥ 2; the parent `gen005_carry_gate_wrapup_L20` stays champion (elitism).** Selection on the 128 hidden questions (thinking, det1; re-run after D52): ed_a `short_answer_L23` +0.78 (SE 3.2, z 0.24, +9/−8); claude `finalist_commit_L21` 0.00 (SE 4.0, +13/−13); carry `churn_hence_L23` −0.78 (SE 2.6, z −0.30, +5/−6). | A | Selection rule (z ≥ 2) applied as written; no `--force` |
| D53 | 2026-11-07 | Generation 7: parent `gen005_carry_gate_wrapup_L20` (unchanged, D51); thinking protocol, engine `det1`; editors `claude` and a fresh `ed_a`; 6 passes and ≤ 1 candidate each; 128 hidden selection questions (seed `selection-gen-7`; 6 overlap with generation 6's set); rule unchanged (paired z ≥ 2); same trace bank.<br>- Brief `prompts/editor_task_think_g7.md` = the g6 brief plus a generation-6 section: the three mechanisms and their selection results, the resampling-noise explanation (median first divergence 7-22% of the trace), and **what it takes to pass**: on 128 questions a byte-identical-off-target edit passes with +4/−0, while an early-diverging edit needs a true effect of about +8 points. Editors are asked to count byte-identical traces in their DEV passes.<br>- Starting points: `claude`, an exactly silent carrier first, then a targeted mechanism on it (for example the two-finalist commit); `ed_a`, answers stated inside the thinking and re-verified until the cap (18 of 53 cut bank traces; 10 correct), with silence as a requirement.<br>- No carried candidate: none of generation 6's three is ahead of the parent.<br>- Parent's selection run queued at priority 9.<br>- As an editor, `claude` saw generation-6 selection question ids and their gain/loss pattern, not their content; 6 of those ids are in the generation-7 set | C | The protocol detects small effects only if untouched traces stay identical (det1), so silence off-target is the lever with the most power. The selection rule is unchanged |
| D54 | 2026-11-07 | **Generation 7 decision: no candidate passes; `gen005_carry_gate_wrapup_L20` stays champion (elitism).** Selection, 128 hidden questions (seed `selection-gen-7`): champion 46.09%; `ed_a_g7_short_answer_dupfold_L23` 49.22%, +3.12 pp (SE 2.9, z 1.08), +9/−5; cut 58 → 52; mean tokens 2,090 → 1,958. Validity (D52 check): 1/128 traces byte-identical to the champion's; 74 of 76 finished answers have the edit's short form, so the edited model served the run. Only 1 of the 9 gains is the edit's target event (champion closed the thinking, then was cut inside the answer: 5 such traces, 1 rescued); the rest is resampling.<br>- `claude` submitted no candidate. Its L22 two-finalist gate gave +1.0 pp (SE 2.8, +4/−3) on all 96 bank questions, paired against the bank, which reproduces the parent byte-identically.<br>- Both editors independently found that exact off-target silence is unattainable under the rules. No neuron is Q8-silent, and a per-token change of about 1e-4 to 0.02 resamples every trace within the first 5-19%. The only exactly silent carrier found (the tied embedding row of a never-used token, behind top-k 20) is out of scope. | C | Rule unchanged (paired z ≥ 2 on 128). The mechanisms work where they fire, but their events are rare (two-finalist: 18 of 53 cut bank traces; cut inside the answer: about 4% of traces) |
| D55 | 2026-11-07 | Generation 8: parent `gen005_carry_gate_wrapup_L20` (unchanged, D54); thinking protocol, engine `det1`; editors `claude` and a fresh `ed_a`; 6 passes and ≤ 1 candidate each; 128 hidden selection questions (seed `selection-gen-8`); rule unchanged (paired z ≥ 2); same trace bank.<br>- Brief `prompts/editor_task_think_g8.md`: the generation-7 "exactly silent" goal is replaced by what generation 7 measured.<br>&nbsp;&nbsp;- Silence is unattainable under Q8_0 with sampling.<br>&nbsp;&nbsp;- The noise floor is ~7% correctness flips and SE 2.4–2.9 pp at 128, so a candidate needs a true effect of about +6 pp.<br>&nbsp;&nbsp;- Editors should stack mechanisms that convert different cut traces.<br>&nbsp;&nbsp;- New tools: edited-only generate passes on bank questions are paired for free; L23 duplicate-neuron slots; the prompt-sink pitfall of bias-proxy gates.<br>- Starting points:<br>&nbsp;&nbsp;- `claude`: extend the carried stack with mechanisms for other cut traces (churn, hedged statements), sized on the bank.<br>&nbsp;&nbsp;- `ed_a`: repeated option sweeps in knowledge questions (law 9/12 and health 9/11 bank questions cut; ~3 sweeps vs 1.2 in finished traces), committing at a re-sweep start; first measure the forced-answer accuracy there.<br>- **Carried candidate** `carry/stack_shortans_L23_finalist_L22`: the union of `ed_a_g7_short_answer_dupfold_L23` and `claude`'s unsubmitted L22 two-finalist gate. They touch disjoint tensors.<br>- Champion and carry selection runs queued at priority 9. | C | Two rare, in-scope mechanisms (+3.1 and +1.0) cannot pass alone under resampling noise; stacking is the only route left within the rules, and the carry tests whether the gains add |
| D56 | 2026-11-08 | **Generation 8 decision: `carry/stack_shortans_L23_finalist_L22` is accepted** as the new champion `gen008_carry_stack_shortans_L23_finalist_L22`.<br>Selection, 128 hidden questions (seed `selection-gen-8`), champion 41.41%:<br>- the carry: 46.88%, **+5.47 pp (SE 2.3, z 2.38), +8/−1**; cut share −7.0 pp; −171 tokens.<br>- `claude_g8_stack_commit_opener_L23` (the carry plus an L23 n881 commit opener): +4.69 (SE 3.1, z 1.51), +11/−5. Against the carry on the same questions it is −0.78 (SE 2.8).<br>- `ed_a_g8_sweep_end_hence_L23`: +3.12 (SE 2.5, z 1.25), +7/−3.<br>Validity (D52): every candidate's outputs differ from the champion's (1, 1 and 11 of 128 byte-identical), so every edit was active. It is the second accepted edit of the loop and the first stack. The winner was assembled before this selection set was drawn (carried from gen 7), so its estimate is not inflated by picking the best of several on these questions. On the 96 bank questions it is only +1.0 (SE 3.5); the confirmation on untouched held-out MMLU-Pro (128) and GPQA Diamond (198) is queued at priority 1 (as in D43) | rule D11 | `runs/gen_008/REPORT.md`, `decision.json`. Neither part passed alone (gen 7: L23 short answer z 1.08; the L22 gate unsubmitted, +1.0 on the bank) |
| D57 | 2026-11-08 | **A second, fresh trace bank for holdout measurement.** The champion's thinking-mode answers to 96 more practice questions, at `runs/shared/holdout_bank_gen008champ_cap3072_det1.jsonl`; ids in `runs/shared/holdout_bank_ids.json`.<br>- The ids were drawn with `random.Random("holdout-bank")` from the 2,690 practice questions that are neither in the trace bank nor named in any generation 4–8 editor request or work file.<br>- From generation 9 on, editors must measure their final edit with edited-only generate passes on these questions (paired against this bank for free) before submitting. They must not read these traces for design.<br>- The main bank is regenerated for the new champion (same 96 ids).<br>- The gen-8 champion's GPQA run moves to priority 6 (behind editor passes, ahead of selection), as in D45 | C | In gen 8, gains on the main bank did not transfer to selection: `claude`'s unit was +8.3 over the stack on bank questions outside its fit, and −0.8 on the 128 selection questions. The main bank has been looked at for five generations, so a split of it is not a holdout. A "both" pass on fresh questions costs two generations per question; a parent bank of fresh questions makes the holdout paired at the cost of one |
| D58 | 2026-11-08 | Generation 9: parent `gen008_carry_stack_shortans_L23_finalist_L22` (D56); thinking protocol, engine `det1`; editors `claude` and a fresh `ed_a`; 6 passes and ≤ 1 candidate each; 128 hidden selection questions (seed `selection-gen-9`); rule unchanged (paired z ≥ 2). Main trace bank regenerated for the parent (same 96 ids), plus the holdout bank (D57).<br>- Brief `prompts/editor_task_think_g9.md`: refreshed "WHAT IS KNOWN" (bank: 39.6%, 47/96 cut, visible answer ~19 characters); a generation-8 section; "WHAT IT TAKES" now asks for coverage on a random sample and a final holdout-bank measurement. The selection candidate must be the edit with the best holdout-bank gain, and its description must report that gain.<br>- Starting points (`runs/gen_009/focus.json`):<br>&nbsp;&nbsp;- `claude`: in-think answer statements that still end in a cut (13 of 47 cut bank traces); why the L20 wrap-up gate stays below threshold there.<br>&nbsp;&nbsp;- `ed_a`: a sweep-end commit that states the answer, on free L23 duplicate slots.<br>- No carried candidate: neither failed gen-8 candidate beat the new parent (`claude`'s was −0.8 against it on the selection questions).<br>- The parent's selection run is queued at priority 9 | C | Generation 8: stacking works, but bank gains did not transfer. The two largest groups of cut traces with a known commit point are covered |
| D59 | 2026-11-09 | **Generation 9 decision: no candidate passes; the gen-8 champion survives (elitism).**<br>Selection on 128 hidden questions (seed `selection-gen-9`), champion 49.22%:<br>- `claude_g9_firm_conclusion_close_L23`: 48.44%, −0.78 pp (SE 2.4, z −0.32), +4/−5. Cut 51 → 51. 2/128 traces identical.<br>- `ed_a_g9_sweep_end_hence_answer_L23`: 46.88%, −2.34 pp (SE 2.1, z −1.11), +2/−5. Cut 51 → 53. 12/128 traces identical.<br>- D52 check: every run has its own weights key, and its traces differ from the champion's, so each was served by its own model.<br>- Holdout bank (D57) before submission: claude +2.1 (SE 3.9), ed_a −2.1 (SE 3.9). Both were already flat there.<br>- Main-bank estimates were +8.3 and +4.2. The holdout bank predicted selection better than the main bank. | C | Rule unchanged (paired z ≥ 2). The two holdout estimates and the two selection results agree to within 1 SE, so the new holdout bank did its job: it flagged both candidates as flat before selection compute was spent. |
| D60 | 2026-11-09 | **Cap-sensitivity check before generation 10.** Base and the gen-8 champion are re-run on the same 128 held-out MMLU-Pro questions (thinking mode, `det1`, same seeds and sampling) with an **8,192-token cap** instead of 3,072.<br>- Infra: `ga heldout --cap N` (job field `cap`). The server sizes llama-server's context as 16 × (cap + 1,024) and restarts it when the cap changes. Caches are named `gen_<key>_cap<N>_det1.jsonl`. The default stays 3,072.<br>- Outputs: `runs/heldout/{base,gen008_…}_n128_think_cap8192.jsonl`.<br>- Sanity check: under `det1`, traces that finished within 3,072 tokens should come out byte-identical at 8,192. | U | The user asked whether the cap is ours: it is (D30, CPU cost). The paper used 32,768 tokens for thinking.<br>- Most of the champion's gain is finishing within 3,072 tokens: held-out cut share 56 → 46%; GPQA cut share 85 → 76%.<br>- A longer cap shows how much of the +11.7 survives a more generous budget. Expected cost: about 5–10 h per model. |
| D61 | 2026-11-09 | **Result of D60, and how budgets are reported from now on.**<br>Result, held-out MMLU-Pro 128: base 33.59 → 56.25 and champion 45.31 → 64.06 when the cap goes 3,072 → 8,192.<br>- Champion vs base at 8,192: **+7.81 pp (SE 2.85, z 2.74), +12/−2**; at 3,072: +11.72 (z 3.83).<br>- Prefix check passed (125/125 finished traces identical).<br>Policy:<br>- Every headline number states its thinking budget. Public claims use both budgets, or the accuracy-vs-budget curve from the 8,192 traces.<br>- Selection stays at 3,072 (cost: an 8,192 run of 128 questions takes about 3.5–5 h per model on this CPU).<br>- **Each newly accepted champion gets an 8,192 held-out check** before it is reported.<br>- GPQA transfer stays a 3,072-only figure unless re-run. | A | About two thirds of the gain survives a 2.7× larger budget, and the champion leads at every budget from 512 to 8,192, so the edit is not only a fit to the 3,072 cap.<br>- Still, an 11.7-point claim with no budget attached overstates it: base gains 22.7 points from the budget alone.<br>- Moving selection to 8,192 would cut throughput by 2–3× for a check that, on this evidence, agrees in sign. A per-champion check covers the risk. |
| D62 | 2026-11-09 | **Generalisation benchmarks before generation 10.** Base vs the gen-8 champion, thinking mode, `det1`, the same seed per item for both models, **8,192-token budget** (D61), scored offline with each benchmark's checker. A cut trace scores 0.<br>- **IFEval**, all 541 prompts (official Google checker; prompt- and instruction-level, strict and loose). This is the model card's own strength (96.7) and a do-no-harm test: the L23 unit pushes a short "The answer is (X)" right after the thinking.<br>- **GSM8K**, 250 of the test set: free-form numeric answers, finish with "The answer is N".<br>- **MedQA-USMLE** (4 options), 256 of the test set: domain-specific multiple choice in the MMLU-Pro prompt format.<br>- **MATH-500**, 200 sampled: longer reasoning, `\boxed{}`, graded with math-verify.<br>- Samples are fixed by `random.Random('bench:<name>')`. Items are in `runs/bench/<name>/items.jsonl`.<br>- Infra: queue job type `bench` (`wsp/bench.py`, `gen.generate_bench`). Caches are `cache/bench_<name>_<key>_cap<N>_det1.jsonl`.<br>Considered, not run now:<br>- BFCL V4 single-turn AST (tool calling, the model's main use) needs tool-call parsing. It is the next one to add.<br>- Agentic suites from the model card (Claw-Eval, τ³-bench, WebArena, SWE-bench, Terminal-Bench) need agent harnesses, simulators or containers and hundreds of turns per task. They are not feasible on this 4-core CPU.<br>- Long context (RULER 128K, AA-LCR) is not feasible either: prefilling 128K tokens takes hours per item here.<br>- HLE needs an LLM judge and is near the floor for a 1.7B model.<br>- LiveCodeBench needs sandboxed execution and long thinking, so it is deferred. | U (request), C (selection) | The user asked whether the gain generalises, preferring well-known benchmarks and the model's release purpose. The model card positions LFM3-1.7B for local agents, tool calling, structured output and instruction following ("not recommended for … complex multi-step reasoning").<br>The edits were selected on MMLU-Pro multiple choice, so the set spans three things:<br>- the model's purpose (IFEval);<br>- other answer formats (GSM8K, MATH-500);<br>- another domain in the same format (MedQA).<br>All datasets are ungated. |

### D62 addendum (2026-11-10) — IFEval checker approved; full sample sizes kept
- **User decision:** use the official Google `instruction_following_eval` checker (google-research commit 03ac4dc) and keep the full sample sizes (IFEval 541, MedQA 256, MATH-500 200), even though IFEval runs at about 12 h per model.
- Setup:
  - installed `absl-py`;
  - NLTK's downloader refuses to fetch through the agent proxy (SSRF guard), so `punkt_tab`, plain-text tables only, was fetched by hand from the official `nltk/nltk_data` gh-pages zip into /home/user/nltk_data;
  - `score_ifeval` sets `NLTK_DATA`.
- Checker sanity check: on a hand-made `punctuation:no_comma` case, a response without commas passes and one with a comma fails.
- **Calibration against the model card:** on the first 358 base prompts, prompt-level strict is 84.4% overall, and **96.2% on the 314 that finish within 8,192 tokens**, against the card's 96.66 (no output limit). The gap is the cut traces, which score 0 here as everywhere in this project. Reporting will give both figures (all prompts, and finished only) plus the budget curve.

### D63 (2026-11-11) — Outcome of D62: the champion's gain is mostly efficiency, and it transfers only partly
All runs compare base with champion `gen008_carry_stack_shortans_L23_finalist_L22`, paired, with the same per-item seeds. Selection set: MMLU-Pro at 3,072.

| benchmark | n | 8,192: base → champ (Δ, z) | tight budget Δ (z) | median tokens | format harm |
|---|---|---|---|---|---|
| MMLU-Pro (held-out) | 128 | 56.3 → 64.1 (+7.8, 2.74) | +11.7 at 3,072 (3.83) | −18% (mean) | n/a |
| GSM8K | 250 | 93.6 → 92.8 (−0.8, −0.82) | +18.0 at 512 | −37% | none |
| IFEval (prompt strict) | 541 | 81.9 → 84.8 (+3.0, 2.07) | +4.4 at 3,072 | −4% | none |
| MedQA | 256 | 55.9 → 55.9 (0.0, 0.0) | +6.6 at 3,072 (3.21) | −21% | none |
| MATH-500 | 200 | 85.5 → 87.0 (+1.5, 0.77) | ±2, none significant | −2% | none |

**Conclusions:**
1. **No benchmark got worse.** IFEval, the model's stated purpose and the most likely place for answer-format damage, shows identical instruction-following quality on prompts both models finish.
2. **The robust effect is efficiency, and it is prompt-dependent.** It appears where the prompt ends with a "The answer is …" instruction (MMLU-Pro, GSM8K, MedQA) and mostly vanishes where it does not (MATH-500 with `\boxed{}`, IFEval). See H62a.
3. **Accuracy beyond efficiency is MMLU-Pro-specific.** Only MMLU-Pro shows the champion better on questions both models finish (78 vs 71). MedQA shows 127 vs 131, and IFEval and MATH-500 show ties.
4. **At 8,192 tokens, the only significant gains are on the selection benchmark (MMLU-Pro) and, borderline, on IFEval.**

**Policy implications for generation 10 onward:**
- Keep MMLU-Pro selection, but treat the tight-budget gain as the main effect.
- Add a cheap transfer guard that is not answer-format-matched to MMLU-Pro (e.g. GSM8K with `\boxed{}` or 128 IFEval prompts) before crowning a champion. This is a proposal for the user to decide.

**D63 addendum (2026-11-11, H62a result):**
- GSM8K with `\boxed{}` shows no champion effect: 92.0 → 91.2 (z −1.0); median thinking 1,061 → 1,061 characters; visible answers stay full length.
- Conclusion 2 is confirmed and sharpened: the efficiency effect is conditional on the "The answer is …" instruction.
- Correction: the median-token figures above count thinking and the visible answer together. Thinking-only savings are −20% (GSM8K) and −15% (MedQA).
- Implication: a transfer guard using a different answer format (`\boxed{}`) would have scored the generation-8 champion as neutral. Such a guard measures whether an edit helps beyond one prompt format. Whether to add it is still the user's call.

### D64 (2026-11-11) — Champion edits committed as sparse diffs (D16), for continuing on another machine
- `runs/champions/*/weights/` (full float32 tensors, ~63 MB each) are gitignored, so a fresh clone could not rebuild either champion.
- `scripts/champion_delta.py export <name>` writes `runs/champions/<name>/delta.npz`: per tensor, the flat indices and bf16 bits of every weight that differs from the base model.
  - The diff stores the **bf16-rounded** values. Both consumers round to bf16 (`engine.py` loads `t.to(bfloat16)`; `gguf_patch` writes a BF16 GGUF), so the bf16 tensor is exactly the evaluated model.
  - gen005: 6,139 weights in 3 tensors (22 kB). gen008: 32,735 weights in 9 tensors (106 kB). The earlier count of 32,756 included 21 float32 changes that round back to the base bf16 value, i.e. no-ops.
- `restore <name>` rebuilds `weights/` from the base model and the diff, and restores the original mtimes. `weights_key` hashes path, size and mtime, so with the same `WSP_ROOT` the restored champion has the same key (`9a73e24928252811ccb0` for gen008). The round-trip check passes: identical bf16 values and file sizes.

### D65 (2026-11-11) — Generation 10 targets reasoning (content) gains, not efficiency
The user's direction (2026-11-11): "Continue aiming for intelligence". The selection-set size and the `\boxed{}` guard were left to Claude.

**Why the protocol must change.**
- At a 3,072-token budget, accuracy gains are dominated by efficiency: traces that the parent cuts and the candidate finishes.
- Every accepted edit so far is efficiency (D63, H62a).
- Generation 9's two candidates had **zero** changed answers on the ~70 selection questions both models finished.
- A rule that rewards finishing sooner will keep selecting finishing-sooner edits.

**Selection rule for generation 10 (all three conditions must hold):**

| # | Condition | Set | Budget | Threshold |
|---|---|---|---|---|
| 1 | Paired accuracy vs the parent | 256 hidden selection questions (seed `selection-gen-10`) | **8,192** | z ≥ 2 (unchanged) |
| 2 | Content check: paired diff on questions **both** models finish | the same 256 | 8,192 | > 0 and z ≥ 1 |
| 3 | Transfer guard: GSM8K with `\boxed{}` (a different task and answer format) | 250 items | 8,192 | paired z > −2 (no significant harm) |

- Condition 1:
  - 256 rather than 128 questions halves the variance (SE ≈ 1.7–2 pp), because content gains are expected to be small.
  - 8,192 is the budget of D61. Cuts there are 14–20% for the base model, far fewer than at 3,072.
- Condition 2: an edit whose gain comes only from finishing more traces fails it.
- Condition 3:
  - A harm check, not a gain requirement, because GSM8K is near its ceiling (92%).
  - H62a showed the parent is neutral there, so any significant drop is a new harm.
- Command: `ga decide --z 2 --bf-z 1 --guard-z -2`.

**Machinery added** (`wsp/ga.py`, `wsp/fwd.py`, `wsp/server.py`):
- `new-gen --sel-cap`.
- `select --parent-chunks N`: runs the parent's side early in small jobs, so editor passes can run in between. Results are cached per item.
- `ga guard`.
- Both-finish statistics in the selection table, history and ledger.
- `decide --bf-z/--guard-z`.
- Editor generate passes may set `"cap": 8192`: 24 answers per model, 16 with "both".

**Diagnosis data for editors**, all from the parent (the gen-8 champion), cap 8,192:

| File | Content | Purpose |
|---|---|---|
| `runs/shared/passk_gen008champ_cap8192_det1.jsonl` | 64 trace-bank practice ids × 4 samples (seeds `id:0..3`) | Measure the headroom: pass@1 vs maj@4 vs pass@4. Right and wrong answers to the same question are the raw material for content edits |
| `runs/shared/trace_bank_gen008champ_cap8192_det1.jsonl` | All 96 trace-bank ids, sample 0 | |
| `runs/shared/holdout48_bank_gen008champ_cap8192_det1.jsonl` | 48 fixed holdout ids (`holdout48_ids.json`) | Editors' final measurement at 8,192 (2 edited-only passes) |

**Cost:** about 9 h of machine time per model for selection plus 1 h for the guard. A generation with two candidates takes about 1.5–2 days. Accepted for this direction.

### D66 (2026-11-12): GGUF cache capped at 2 files after the disk allowance ran out

**What happened:** the session's writable disk allowance (about 39 GB, although `df` reports 252 GB) ran out at 0.7 GB free. Every GGUF build needs about 5.3 GB of scratch (the bf16 GGUF plus Q8_0), so these failed at the quantize step:
- the parent's prerun chunks 00–07;
- `gen_010_sel_champion`;
- the `claude` editor's three final passes. Failed passes don't count against its budget.

**What filled it:**
- the cache's 3 Q8_0 files (5.5 GB) next to an in-progress build;
- per-pass edit snapshots in the editors' `work/` directories (361 MB each);
- activation dumps.

**Fix:**
- Deleted two stale cached Q8 files. They are rebuilt on demand.
- Deleted `ed_a`'s 4 finished-pass snapshots (1.4 GB) and the pip/uv caches.
- `MAX_GGUF_CACHE` 3 → 2 (`wsp/gen.py`). The cost is an occasional rebuild of a few minutes.
- Free space went from 0.7 GB to 8.2 GB.
- Re-queued the prerun chunks. `gen_010_sel_champion` is re-queued when `ga select` runs for the `claude` candidate.
- Told the editors to delete activation dumps once analysed.

**Check from now on:** `df -h /` "Avail" should stay ≥ 6 GB before a build. Below that, prune `runs/gen_*/editors/*/work/fwd_*_snapshot`.

### D67 (2026-11-13): Generation 10 — no winner; the gen-8 champion survives

**Rule (D65):** a candidate wins only if all three hold:
- overall z ≥ 2;
- the both-finish check reaches z ≥ 1 with a positive diff;
- the GSM8K-boxed guard z ≥ −2.

**Selection:** 256 hidden questions at 8,192 tokens. The parent scored 60.55% (SE 3.05), with 16.4% of answers cut.

| candidate | weights changed | diff (SE) | z | +/− | both finish: n, diff (SE), z | +/− |
|---|---|---|---|---|---|---|
| `ed_a_g10_letter_ramp_removal` | 19,098 | +3.12 (2.1) | 1.49 | +19/−11 | 205, +1.46 (2.13), 0.69 | +11/−8 |
| `claude_g10_hedged_recheck_L23` | 8,186 | −1.17 (1.8) | −0.65 | +9/−12 | 201, −1.00 (1.41), −0.71 | +3/−5 |

**Decision:** neither candidate reaches z 2 overall or z 1 on both-finish. The guard was not run, because it only matters for a candidate that passes selection.

**D52 check:** each run has its own weights key. Byte-identical traces against the parent: 4/256 (`ed_a`) and 32/256 (`claude`).

**Reading:**
- Both results match the editors' own holdout forecasts of about 0.
- `ed_a`'s +3.1 is at the size of resampling noise: its read pass showed the targeted decisions do not change (0 of 82 top-letter flips).

### D68 (2026-11-13): Generation 11 — the editors' new content targets, the same selection set, and a resampling control

The user asked to run generation 11 with the targets the gen-10 editors recommended. The setup is the same as D65 (8 passes and 1 candidate per editor; 8,192-token selection; both-finish z ≥ 1; GSM8K-boxed guard z ≥ −2), with these changes:

- **Targets:**
  - `claude` (fork): **early option judgement**, i.e. per-option verdicts during the sweep on mixed questions, comparing right and wrong samples. The aim is a systematic bias that makes wrong samples reject the right option.
  - `ed_a` (fresh sub-agent): **mention-order bias**. Find the causal circuit behind the ~+1.2 logits the first-named finalist gets, remove it, and check whether the bias also acts earlier in the sweep.
- **Brief:** `prompts/editor_task_think_g11.md`. It is the g10 brief plus:
  - a gen-10 summary;
  - the diagnosis to build on: the letter is never the problem, the conclusion is fixed before the finalists are named, the answer forms gradually, errors are mostly missing knowledge, and the mention-order effect;
  - the two new targets;
  - the read limit and disk notes.
- **Selection set:** `ga new-gen --sel-from 10` reuses gen 10's 256 hidden questions.
  - The parent is unchanged, so its cached answers cost nothing, saving about 9 h of machine time.
  - The paired comparison stays unbiased because candidates resample their own traces.
  - The two gen-10 losers were compared on the same set; that adds no selection bias towards a gen-11 candidate.
- **Resampling control:** `gen_011_control_parent_s1` runs the parent on the same 256 questions with sample index 1 (different seeds), at priority 9.
  - This is one draw of the paired diff under pure resampling, with no mechanism.
  - It checks that the paired SE is calibrated, and puts gen 10's +3.1 (z 1.49) in context.

### D69 (2026-11-14): Generation 11 — no winner; the gen-8 champion survives

`ga decide --z 2 --bf-z 1 --guard-z -2` on gen 10's 256 hidden questions at 8,192 tokens (parent 60.55%, 42 answers cut):

| candidate | weights | acc | diff (SE) | z | +/− | both finished |
|---|---|---|---|---|---|---|
| `claude/gaming_suppress_L23` | 8,190 | 59.77 | −0.78 (1.8) | −0.43 | +10/−12 | n 201, +0.00 (1.41), +4/−4 |
| `ed_a/ed_a_g11_h12_first_in_list_query_L22` | 155,202 | 59.77 | −0.78 (2.1) | −0.37 | +14/−16 | n 203, +0.00 (2.21), +10/−10 |

No candidate passed. The guard was not run.

**Speed-up:** `ed_a`'s candidate was pre-run in 8 chunks of 32 at priority 8, so `claude`'s last passes could run in between. The final `ga select` read its answers from the cache.

**D52 check:** each run has its own weights key. Byte-identical traces against the parent: 2/256 (`ed_a`) and 32/256 (`claude`).

**Is the mechanism active?**
- In `claude`'s selection traces, exam-gaming phrases fell from 264 to 168 (−36%), and traces containing them from 100 to 86.
- But on the 100 questions whose parent trace used gaming phrases, accuracy went from 39 to 35.
- So the edit removes the phrase, but not the uncertainty behind it. Gaming reasoning is a symptom of not knowing, not a cause of wrong answers.

**Reading:**
- Both results match the editors' own holdout forecasts of about 0.
- Gen 10 and gen 11 together have now tested four mechanism-targeted edits on the thinking-mode answer path:
  - removing the letter ramp;
  - a hedged recheck;
  - mention-order debiasing;
  - suppressing gaming phrases.
- Each did what it was meant to inside the model (verified in read passes), and none changed accuracy (all |z| < 1.5).
- This agrees with the gen-10 diagnosis: remaining errors are mostly missing knowledge, which local edits cannot add.

**Resampling control (`gen_011_control_parent_s1`, finished 2026-11-14 ~18:40 UTC):**
- Setup: the unchanged parent on the same 256 questions, sample index 1 (different seeds) against sample 0. Sample 0 reproduced the selection answers byte for byte (256/256), which confirms the engine is deterministic.
- Accuracy 60.55 → 60.94: diff +0.39 (SE 1.96, z 0.20), +13/−12. Both-finish n 201: −1.00 (SE 1.58, z −0.63). Cut answers 42 → 38. Byte-identical traces: 0/256.
- Pure resampling flips 25 answers. The candidates flip 22 (`claude`) and 30 (`ed_a`), and gen 10's `ed_a` flipped 30.
- So every candidate's effect on answers is the same size as a seed change. The paired SE (~2 points at n = 256) matches the spread seen under no mechanism.
- Gen 10's +3.12 (z 1.49) is a plausible noise draw. The z ≥ 2 bar is calibrated, not too strict.
- The noise floor is about ±4 points (2 SE). Only an edit that moves about 10+ net answers out of 256 can be detected at this budget.

### D70 (2026-11-14): Generation 12 — a Fable 5.2 editor joins; targets latent knowledge and an open choice

The user asked for another generation and for a different model (Fable 5.2) to be one of the editors. Until now both editors ran on the same model as the orchestrating session: the `claude` fork inherits it, and `ed_a` was a fresh general-purpose sub-agent launched with defaults (its metadata shows the same model).

- **Editors** (8 passes, 1 candidate each; 8,192-token selection; both-finish z ≥ 1; GSM8K-boxed guard z ≥ −2, unchanged from D65):
  - `claude`: a fork of the orchestrating session (same model as before; a fork cannot change model).
  - `ed_f`: a new, fresh sub-agent running on Fable 5.2, in place of `ed_a`. It gets the same kind of brief `ed_a` got, so the fresh-agent slot changes only in the model. With only one editor per model and different targets, this is not a controlled model comparison; it only adds variety.
- **Brief:** `prompts/editor_task_think_g12.md`, which is the g11 brief plus:
  - a generation-11 summary;
  - "four mechanism edits, four nulls": habits that correlate with wrong answers are symptoms of not knowing;
  - the measured noise floor (D69);
  - **a gate rule**: show that P(gold) rises on held-out forced-answer prefixes before spending generate passes, and report that number in the candidate description;
  - a new target bullet: latent knowledge present inside the network but overridden later.
- **Focus:**
  - `claude`: "knows but does not say". Logit-lens and attribution on forced-answer probes through L12–L23 on mixed and wrong traces, looking for a late component that overrides an internally preferred gold option. A clear negative result is also useful.
  - `ed_f`: open choice, with untested suggestions from the gen-11 editors:
    - a cause-vs-symptom paragraph-replacement test;
    - acting at the source of the first-in-list feature;
    - an uncertainty gate that steers toward re-deriving content;
    - two-finalist comparison errors.
- **Selection:** gen 10's 256 questions again (`--sel-from 10`). The parent's answers are cached and the paired comparison stays unbiased. The set has now been used to decide three generations without a winner. A winner would still have to pass the untouched held-out check (8,192 tokens) before being trusted.
- **Scheduling:** each candidate's selection is pre-run in 8 chunks of 32 at priority 8 as soon as it is submitted (gen 11 practice), so the other editor's passes (priority 5) are not blocked.

### D71 (2026-11-15): Generation 12 — no winner; the gen-8 champion survives

`ga decide --z 2 --bf-z 1 --guard-z -2`, 256 selection questions (gen 10's set), 8,192 tokens. The champion reproduced its earlier answers: 155/256 = 60.55%.

| Candidate | Editor | Weights | Acc | Diff (SE) | z | +/− | Both-finish diff (SE), n | Identical raw |
|---|---|---|---|---|---|---|---|---|
| `claude_g12_readout_letter_debias_L23` | `claude` | 12,202 | 60.16 | −0.39 (2.1) | −0.19 | +14/−15 | −1.95 (1.95), 205 | 4 |
| `ed_f_g12_key_ordinal_slope_removal` | `ed_f` (Fable 5.2) | 5.4M | 60.16 | −0.39 (2.3) | −0.17 | +17/−18 | −0.50 (2.08), 199 | 0 |

- Neither candidate passes; the GSM8K guard and held-out check were not needed. D52 check: the two candidates have distinct weights keys and their answers differ from the parent's (4 and 0 byte-identical traces), so the nulls are not caching artifacts.
- Both flip 29 and 35 answers, against 25 for pure resampling (D69): effects of seed-change size.
- **Pre-registered gold-position split (D70 / EXPERIMENT_LOG):**

  | Candidate | gold A–E (n 147): parent → cand | gold F–J (n 109): parent → cand | Predictions in F–J: parent → cand |
  |---|---|---|---|
  | `claude` | 87 → 89 | 68 → 65 | 94 → 98 |
  | `ed_f` | 87 → 85 | 68 → 69 | 94 → 108 |

  - The prediction held: the parent has no late-gold penalty on this set, and `ed_f`'s edit nets about zero.
  - The edit does what it says mechanically: it moves 14 more final answers to F–J letters. But late-gold accuracy rises by only 1 and early-gold falls by 2. It shifts the letter prior rather than repairing reasoning.
  - The editor's 76% vs 44% gap (85 questions) and its holdout48 gap (81% vs 41%) did not replicate on 256 questions (59% vs 62%). A diagnosis found on ≤ 100 questions needs a check on a larger set before passes are spent on it.
- **Fable 5.2 as an editor:** it followed the gate rule, picked a concrete, testable mechanism and reported its own transfer from early to late golds honestly. Its outcome is the same as every Opus 5.5 editor's since gen 8. One editor and one generation say nothing about model differences.
- **Overall (gens 9–12):** eight candidates in a row are within noise. Each passed its own read gate (P(gold) on probes) and none moved generated accuracy. Read gates on forced-answer probes do not predict generated-answer gains in thinking mode: the answer is formed in the reasoning text, which these edits barely change.

### D72 (2026-11-15): Generation 13 — target the reasoning itself

The user chose to target the model's reasoning and continue the loop.

- **Why not the cut traces.** I checked the parent's traces that are cut at 8,192 tokens (selection: 42/256; pass@4 bank: 42/256) before choosing a target. They are not loops: no 200-character window of the last 40% repeats verbatim; 6-gram overlap with the earlier text is the same as in long finished traces (median .06); "Wait" is as frequent (0.8 vs 0.7 per 1,000 tokens). On pass@4 questions cut in some samples, the finished samples are right only 12/34 times. Letting these traces finish would add little accuracy, so they are not the target.
- **Target:** the reasoning steps (`prompts/editor_task_think_g13.md` = g12 brief + generation-12 summary + "THIS GENERATION'S TARGET"):
  - find the first wrong step in wrong samples of mixed pass@4 questions and compare with right samples;
  - in scope: a recurring kind of step error with a findable cause; self-correction (an internal error signal and its link to re-checking, strengthened only where it fires); other reasoning mechanisms acting on many questions.
- **Gate rule replaced.** Forced-answer P(gold) failed as a predictor eight times (gens 9–12). The new gate is a read-pass effect on the targeted reasoning step on held-out texts (P(correct step) vs P(wrong step), or detection of corrupted vs clean steps), then "both" generate passes at 8,192 on pass@4 questions, reporting wrong→right / right→wrong conclusions on both-finished questions and whether traces differ at the targeted step.
- **Editors:** `claude` (fork, Opus 5.5): SELF-CORRECTION. `ed_f` (fresh sub-agent, Fable 5.2): STEP-LEVEL REASONING ERRORS, checked on a larger set before passes are spent (its gen-12 diagnosis did not replicate).
- **Unchanged:** 8 passes, 1 candidate each; gen 10's 256 selection questions at 8,192 (`--sel-from 10`); rule z ≥ 2, both-finish z ≥ 1, GSM8K-boxed guard z ≥ −2; chunked pre-run at priority 8.

### D73 (2026-11-16): Disk full during gen 13 — evict every cached GGUF before a build

- About 02:06–02:10 UTC three of `claude`'s generate passes (and repeated `ed_f` p04 attempts) failed in `llama-quantize`: free disk had fallen to 0.9–1.5 GB. Failed passes are not charged.
- Freed space: a stale gen-12 candidate Q8_0 file (1.8 GB) and the gitignored scratch `work/` folders of finished generations 1–11 (~1.5 GB; activation dumps only, notes/code/reports are kept).
- `MAX_GGUF_CACHE` 2 → 1 in `wsp/gen.py`: every older Q8_0 file is evicted before a new build (a build needs ~5.3 GB of scratch). The slice was rewritten because `files[:-0]` would have evicted nothing. Cost: a rebuild (a few minutes) whenever consecutive passes use different weights. The server picks the change up through the `queue/RESTART` flag between jobs.
- Each pass builds its own GGUF even for an identical edit because `weights_key` hashes the per-job snapshot folder path; this is by design (the snapshot freezes the edit at submission time) and is harmless with eviction.

### D74 (2026-11-16): Generation 13 — no winner; the gen-8 champion survives

`ga decide --z 2 --bf-z 1 --guard-z -2`, 256 selection questions (gen 10's set), 8,192 tokens. The champion reproduced: 155/256 = 60.55%.

| Candidate | Editor | Weights | Acc | Diff (SE) | z | +/− | Both-finish diff (SE), n | Identical raw |
|---|---|---|---|---|---|---|---|---|
| `ed_f_g13_error_recheck_gate_L23` | `ed_f` (Fable 5.2) | 8,188 | 60.16 | −0.39 (1.7) | −0.23 | +9/−10 | +0.50 (1.5), 201 | 17 |
| `claude_g13_selfcheck_recheck_L23` | `claude` | 8,191 | 59.77 | −0.78 (1.8) | −0.43 | +10/−12 | +0.00 (1.23), 200 | 27 |

- Neither passes; the GSM8K guard and held-out check were not needed. D52 check: distinct weights keys, 17 and 27 byte-identical traces of 256 (the gated units fire rarely, so many traces are unchanged).
- **Pre-registered checks held.**
  - `claude`: net ≈ 0 (z −0.43); re-check openers per 1,000 tokens 3.53 → 3.73 (+6%, essentially unchanged).
  - `ed_f`: net ≈ 0 (z −0.23); re-check openers 3.53 → 4.64 (+31%, predicted ~+25%); cuts 42 → 42 (predicted: do not fall).
  - Cut ↔ right exchanges: `claude` 7 cut→right, 9 right→cut; `ed_f` 4 and 6.
- **What gen 13 established (both editors independently):**
  - Local step slips are not why the model fails. Arithmetic slips are ~0.25–0.6% of checkable statements and no more frequent in failed traces; copying from the stem is near-perfect; negation questions are rare.
  - Finished-wrong answers are mostly verbal (72 of 77 in `ed_f`'s count); quantitative failures are mostly cuts. Wrong conclusions come from guesses between finalists, unchecked stem cues and misapplied models of the problem.
  - The internal error signal exists (the model assigns near-zero probability to corrupted steps; a corrupt−clean direction separates pairs) but it tracks consistency with the model's own beliefs, not truth: gold substituted for the model's own wrong pick looks error-like in 25/25 cases. Boosting it adds re-checks that re-confirm the same belief.
- **Overall (gens 9–13):** ten candidates in a row within noise. Gen 13 moved the target from forced-answer probes to the reasoning steps and the result is the same. The two editors' shared suggestion for a next target is the stem-check: whether the model tests options against the decisive cue in the question, measured by attention from judging positions to the stem in right vs wrong samples of the same question, on many questions before any edit.

### D75 (2026-11-16): Generation 14 — target the stem check

The user chose to launch generation 14 on the target both generation-13 editors suggested.

- **Target** (`prompts/editor_task_think_g14.md` = g13 brief + generation-13 summary and lessons + new "THIS GENERATION'S TARGET"): on verbal questions, right samples test options against the decisive cue in the stem and wrong samples of the same question skip it. Is this a mechanism or a symptom of not knowing (gen 11's lesson)?
- **Required order:** (1) quantify on ≥ 40 mixed verbal pass@4 questions, within question (text-level stem re-statement; attention from option-judging positions to stem tokens); (2) a causal insertion test before any edit: in wrong samples, insert a quote of the decisive cue vs an equal-length control and measure P(right conclusion) vs P(wrong); if quoting the cue does not move the conclusion, no attention edit can help and the line closes; (3) only then localise and edit, never as a global attention knob.
- **Gate:** the insertion effect, a read-pass effect of the edit on held-out texts, then generate passes on the holdout bank only (dev sets picked from parent failures misled both gen-13 editors).
- **Editors:** `claude` (fork, Opus 5.5): the stem-check circuit (attention, heads, patching). `ed_f` (fresh sub-agent, Fable 5.2): text-level stem re-statement at scale and the insertion test.
- **Unchanged:** 8 passes, 1 candidate each; gen 10's 256 selection questions at 8,192 (`--sel-from 10`); rule z ≥ 2, both-finish z ≥ 1, GSM8K-boxed guard z ≥ −2; chunked pre-run at priority 8.

### D76 (2026-11-17): Generation 14 — no winner; the gen-8 champion survives

`ga decide --z 2 --bf-z 1 --guard-z -2`, 256 selection questions (gen 10's set), 8,192 tokens. The champion reproduced: 155/256 = 60.55%.

| Candidate | Editor | Weights | Acc | Diff (SE) | z | +/− | Both-finish diff (SE), n | Identical raw |
|---|---|---|---|---|---|---|---|---|
| `ed_f_g14_stem_attention_at_judging_L22` | `ed_f` (Fable 5.2) | 733,127 | 62.11 | +1.56 (2.1) | +0.74 | +16/−12 | +0.99 (1.71), 203 | 4 |
| `claude_g14_stemcheck_L22H10_amp` | `claude` | 262,144 | 59.77 | −0.78 (1.9) | −0.41 | +11/−13 | +0.00 (1.59), 200 | 2 |

- Neither passes (z ≥ 2 needed); the GSM8K guard and held-out check were not needed. `ed_f` is the highest point estimate since gen 8 but well inside noise (resampling alone flips ~25 answers).
- **Pre-registered checks held.**
  - Both net ≈ 0 (|z| < 1): +0.74 and −0.41.
  - `claude`: seed-like flips, 24 right/wrong changes (predicted ~25); 2 identical traces (≤ 10).
  - `ed_f`: 4 identical traces (≤ 10); cuts 42 → 39 (within ±3, at the edge).
  - Re-check openers per 1,000 tokens: champion 3.53, `claude` 3.67, `ed_f` 3.49 (unchanged). Cut → right / right → cut: `claude` 6 / 8, `ed_f` 9 / 7.
- **What gen 14 established (both editors independently):** the stem check is a symptom, not a mechanism. Wrong samples read and use the decisive cue; attention from judging positions to the stem does not differ between right and wrong samples of the same question; quoting the cue into a wrong sample rarely moves the conclusion (2–5 of 30), while supplying the missing implication does (10–14 of 30). The missing piece is the inference or domain knowledge, not attention to the question.
- **Overall (gens 9–14):** twelve candidates in a row within noise. Gens 11, 13 and 14 each traced failures down to the same place: the model lacks the knowledge or the inference step, and circuit edits that change how it reads, checks or re-checks cannot supply it. Both editors suggest knowledge injection (writing specific facts or implications into MLP weights) with single-fact generalisation tests first, and both doubt it scales to a 256-question gain.

### D77 (2026-11-23): Benchmarks from the GLM-5.4 post added to the suite list

The user asked to add the benchmarks from Z.ai's GLM-5.4 post (its loop ablation, 30B model: AIME25, GPQA-Diamond, AA-LCR, MMLU-Pro, IFBench).

| Benchmark | Status here | Notes |
|---|---|---|
| MMLU-Pro | already the target (D4) | selection set |
| GPQA-Diamond | already built (D15a), run so far at 3,072 only | re-run at 8,192 with the suite |
| AIME 2025 | **added**: `data/aime25.jsonl`, 30 problems from `math-ai/aime25` (integer answers, exact match) | very noisy (SE ≈ 8 pts at 30 items); a 1.7B model at 8,192 tokens is likely near the floor; report only |
| IFBench | **added** (user approved the checker, D78): AllenAI's IFBench, commit 4889186, all 300 prompts | out-of-distribution verifiable constraints; complements IFEval |
| AA-LCR | **not feasible** (as in D62) | ~100k-token inputs; prefilling one item takes hours on this 4-core CPU |

### D78 (2026-11-23): Training-free layer looping on the champion; benchmark suite extended

The user approved all three proposals after D77: a looping track inside this experiment, AllenAI's IFBench checker, and base/champion runs on the new benchmarks. **No training**: GLM-5.4 learns its gates and adapts the model by continued training; here weights are only copied and scaled, so the only knob is a hand-set constant damping β per extra pass ("let's see what happens when we loop only").

- **Mechanism** (`wsp/loop.py`): `loop.json` in an edit dir, `{"span": [a, b], "repeats": R, "beta": β}`. Layers 0..b run, then a..b again R times, then the rest. Extra-pass copies share all weights; their residual writes are scaled by β through LFM3's sandwich post-norm weights (exact). Weight edits apply to every pass.
  - PyTorch engine: the layer stack is rebuilt in `set_weights`; all forwards run with `use_cache=False`.
  - llama.cpp: `gen.build_gguf` writes the looped Q8_0 as a raw copy of the loop-free parent with repeated blocks and extended per-layer metadata. Stock llama.cpp runs it unchanged. Disk: only the parent and the new file are kept.
  - `weights_key` includes the loop spec only when present (loop-free keys unchanged).
- **Checks passed:**
  - β = 0 reproduces the base model exactly in both engines: PyTorch letter probabilities identical (max |Δp| = 0), llama.cpp `det1` greedy texts and first-token log-probs identical on 6 of 6 prompts.
  - β = 1 (layers 8–15 once): PyTorch and llama.cpp agree on the looped model as closely as on the base (same top token on 6 of 6 prompts, log-prob differences of the same size as base vs base). With thinking switched off, the looped model sometimes opens an empty `<think></think>` first (P(<think>) rises).
- **Sweep, three stages, on the gen-8 champion** (`scripts/loop_sweep.py`):
  1. Direct-answer screen (PyTorch) on 200 practice questions not in any bank: 13 configs, paired against the champion. Spans 4–11, 4–19, 6–17, 8–15, 10–13, 12–19 at β 1.0 and 0.5, plus 8–15 twice at β 0.5. Catches configs that break the model and ranks the rest.
  2. Thinking mode at 8,192 tokens on the 48-question holdout bank (the champion's answers there are banked with the same seeds) for the best 2–4 configs.
  3. Any config that looks better or close goes to the 256 selection questions under the D65 rule (z ≥ 2, both-finish z ≥ 1, GSM8K guard).
- **Benchmarks** (queued behind the loop stages, priority 9): base and champion on AIME 2025 (30) and IFBench (300) via `wsp.bench`, GPQA-Diamond at 8,192 via the held-out path. A loop winner, if any, gets the same runs.
- **Housekeeping:** 58 byte-identical duplicate weight files under `runs/gen_*/editors` were replaced by hard links (3.05 GB freed; every folder still complete). NLTK `stopwords` and `averaged_perceptron_tagger_eng` fetched by hand (NLTK's downloader is blocked here), as with `punkt_tab` in D62. IFBench checker check: on the repository's sample responses it scores 82/300 strict; per-instruction results match the repository's published reference on 283 of 294 prompts (the reference predates later checker fixes).

### D79 (2026-11-23): Training-free looping closes with no candidate

- Stage 2 (thinking, 8,192 tokens, holdout48): L10-13 β0.5 −6.2 (z −1.35), L04-11 β0.5 −16.7 (z −2.42), L04-11 β1.0 −27.1 (z −3.80). No config is level, so none goes to the 256-question selection (the D65 rule needs z ≥ +2).
- Not run: L08-15 β1.0 (undamped β1.0 was the worst in both stages; it is parked in `queue/held/`). Smaller β (e.g. 0.25) or narrower spans were not tried: the measured loss is monotone in the amount of looping, and β → 0 returns the champion exactly, so a milder loop can only land between −6 and 0.
- Reading: without trained gates, an extra pass over the champion's own layers shifts the residual stream away from what the later layers and the thinking-mode habits were tuned for. The model stays fluent but hesitates more ("Wait" up to 3× as often) and runs out of tokens. GLM-5.4's gains came with continued training, which our ruleset excludes. The loop code stays in `wsp/loop.py` (loop.json in an edit dir) for any later use.

### D80 (2026-12-02): Shift the target to reasoning; a knowledge-light reasoning baseline first

The user moved the goal (same experiment, same rules): small training-free edits cannot add knowledge, so the target becomes reasoning ability, not MMLU-Pro or GPQA scores. The prompt was Thinking Machines' Inkling 2 Mini post: its looped middle layers help multi-hop and long-context reasoning (GraphWalks, MRCR, N-Hop Lookup, answers without written reasoning) and leave closed-book knowledge unchanged. The user also widened editor freedom: editors apply whatever change they judge could help (looping included, when they judge it meaningful), within the existing rules (no training, no learned weight updates).

- **Step 1 (this decision): baseline the reasoning suite** on base and champion, all via `wsp.bench` (fixed seeds, det1 llama.cpp Q8_0, a trace cut at the cap scores 0):

| Bench | Items | Mode, cap | What it tests |
|---|---|---|---|
| `nhop_direct` | 320: 16 made-up people, one "mentor" each, 1–8 hops × 40 | thinking off, 16 tokens, name only | multi-hop lookup inside one forward pass (Inkling's no-CoT / N-Hop axis) |
| `nhop` | 150: 30 people, 2/4/8/12/16 hops × 30 | thinking, 8,192 | the same chains with written reasoning |
| `knk` | 120: Knights and Knaves (K-and-K test), 40 each of 3/5/7 people | thinking, 8,192 | deductive logic, no knowledge |
| `graphwalks` | 160: `openai/graphwalks` ≤ 9,000-token prompts (about 1k/2k/4k/8k), 80 BFS + 80 parents | thinking, 8,192; 16 slots, room 10,240 | multi-hop over an in-context graph; official set F1 and exact match |
| `mrcr8` | 65: OpenAI MRCR 8-needle, all 8needle_0 prompts ≤ 28,000 tokens (16.7k–27.7k) | thinking off, 2,048; 8 slots, room 28,672 | long-context ordering / co-reference; official SequenceMatcher with hash check |

  - "MRCR v2" as named by Inkling has no public dataset that I found; OpenAI's public MRCR (same 8-needle task) stands in. Inkling's lengths (256k+) are not feasible here: prompt reading runs at ~100–400 tokens/s on 4 cores.
  - Made-up names (syllable strings) make `nhop` knowledge-free and let any number of fresh questions be generated (seeded by id), which suits later selection.
  - Memory: measured 16 slots × 24,576 context = 8.7 GB resident with the Q8 model, so long-prompt benches use fewer slots (new job field `parallel`; `gen.LlamaServer.ensure` takes it). New item field `think: false` sends `enable_thinking: false` to the chat template.
- **Loops get re-tested where the post says they help.** D79 closed looping on MMLU-Pro thinking mode; it never measured multi-hop or answers without written reasoning. `wsp.bench` accepts `loop:<config>` (champion + `runs/loop/configs/<config>`); configs go on `nhop_direct` first (minutes per config), and only those that help go on to the slow benches.
- **Step 2 (after the baseline, with the user):** a reasoning-based selection score for generation 15 (fresh `nhop`-style items each generation plus GraphWalks), with MMLU-Pro and GSM8K as guards only.
- **Correction, same day: `nhop_direct` replaced by `nhopmc`.** The base run of `nhop_direct` scored 2.8% (1 hop: 17.5%) with 93% of replies cut at 16 tokens: with thinking switched off, the model still reasons in its reply ("Dekain's mentor is Souson. However, …"), so the test measured output format, not reasoning. `nhopmc` asks the same kind of chains (16 people, 1–8 hops, 40 per hop) as 10-option multiple choice and reads the answer the way the MMLU-Pro direct-answer screen does: the letter distribution after "The answer is (" (PyTorch engine, `eval` job; questions in `data/reason_mc.jsonl`, loaded by `data.questions()`). Distractors are the chain's own people first (intermediate hops, the next hop, the start), the tempting wrong answers; chance is 10%. It also gives a continuous score, log P(gold).
- **Queue order** (2026-12-02 13:45 UTC): `nhopmc` base and champion, then seven loop configs on `nhopmc` (L08-15 β1.0/0.5, L06-17 β1.0, L10-13 β1.0, L04-11 β1.0, L12-19 β1.0, L08-15 ×2 β0.5; the undamped ones included because β1.0 is the strongest loop and the direct-answer path is where the post says looping helps), then `nhop`, `knk`, `graphwalks`, `mrcr8` for base and champion.

## D81 — Confirm the 2-hop loop effect on fresh questions before anything else (2026-12-02)

- **What was seen.** On `nhopmc`, no loop config changes overall accuracy. On the 40 two-hop questions, the mid-layer loops move answers from the hop-1 person to the right one: L06-17 β1.0 10% → 25% (+6/−0), L08-15 β1.0 → 22.5% (+5/−0), L08-15 β0.5 → 20% (+4/−0). Details in EXPERIMENT_LOG, "Reasoning baseline (D80), part 1".
- **Why a new set.** That subset was singled out after seeing the per-hop table, so its p-value (sign test about 0.03) is not honest. `nhop2c` has 160 new 2-hop questions from the same generator (items 100–259, never seen; ids `nhop2c_2_*`, in `data/reason_mc.jsonl`). The rule is fixed now: a config counts as confirmed if it beats the champion on `nhop2c` with z ≥ 2 on accuracy (paired).
- **What follows.** A confirmed config goes on `nhop` (written reasoning) and `graphwalks`, editor's call per the user's 2026-12-02 instruction; the thinking-mode loss from D79 stays a known cost and must be checked there. If none is confirmed, looping stays closed and the result is that one pass of looping does not add a hop to this model.
- **Code.** `wsp/bench.py`: `MC_BENCHES = ("nhopmc", "nhop2c")`; `nhopmc_question` takes a `tag` for the id prefix (seeds unchanged). Analysis: `scripts/nhop_chain_pos.py`.
- **Queue** (16:00 UTC): the four `nhop2c` jobs at priority 2, after the running L08-15 ×2 β0.5 `nhopmc` job; then `nhop`, `knk`, `graphwalks`, `mrcr8` for base and champion as before.

## D82 — GraphWalks parked: floor effect at 8,192 tokens (2026-12-03)

- **What was seen.** After 2.5 h, the base GraphWalks run had 48 of 160 answers (all BFS items, prompts about 1k–5k tokens): 47 were cut at the 8,192-token cap and 1 was right (2.1%). The model traces the BFS edge by edge in its reasoning and never reaches the answer line. At this rate the two runs would take about 16 h and give base ≈ champion ≈ 2%, which says nothing.
- **Decision.** Both GraphWalks jobs are parked in `queue/held/`; the 48 answers stay in the answer cache, so either run can resume. MRCR (base, then champion) runs now.
- **Not tried yet, for the selection-score discussion:** GraphWalks with thinking off (direct answer) or with only the "parents" items (one hop over the edge list), which would test in-context graph lookup without the long trace. The knowledge-free tests that do separate models here are `nhop` (4–12 hops) and `knk` (5–7 people), where failures are length-bound but not at the floor.

## D83 — MRCR: full set for base, 16-item check for the champion (2026-12-03)

- **What was seen.** On this 4-core machine, MRCR prompts (about 19k–23k tokens each) take 25–40 min each to read in at 8 slots: 3 base answers in the first hour, so the 65-item base run needs about 5–6 h. The container restart at 19:25 also cost the first 30 min.
- **Decision.** Base runs all 65 items, which gives the reference for any later model. The champion runs only the first 16 items (`runs/bench/mrcr8/items_first16.jsonl`). MRCR is non-thinking, and in direct-answer mode the champion's edits left nhopmc unchanged (22.19% for both), so a full champion run would most likely repeat the base answers. If the 16 answers differ from base in a way that matters, the rest are queued.

## D84 — Generation 15 selects on reasoning puzzles (2026-12-03)

- **User decision** (2026-12-03, on the D80 baseline and the proposed score): "Yes, start generation 15 with this score after MRCR".
- **Selection set.** 168 hidden puzzles, generated fresh per generation with a secret salt kept in `gen.json` (`wsp/reason.py`, `selection_items`): lookup chains (`nhop`, 30 people) at 3, 4, 5 and 6 hops and Knights and Knaves (`knk`) with 5, 6 and 7 people, 24 of each. Sizes where the parent is at the ceiling (2 hops, 3 people) or the floor (8+ hops) are left out: they cannot separate candidates.
- **Knights and Knaves generator.** The K-and-K test set has no 6-person split and only 60 unseen puzzles per size, so puzzles are generated here: one statement per inhabitant (atom, and, or, if-then, iff, in the test set's phrasings), kept only if exactly one assignment is consistent (brute force). Same prompt and grader as the `knk` baseline.
- **Rule.** Thinking mode, cap 8,192, det1 engine. Paired accuracy vs the parent, z ≥ 2. Also reported: accuracy at 4,096 from the same traces (exact by prefix determinism) and the token change on puzzles both get right (tie-break). No both-finish check: on these puzzles finishing is the skill.
- **Guards, on a candidate that passes, before it is accepted:** GSM8K-boxed (250, cap 8,192) paired z > −2 (as since D65), and MMLU-Pro on generation 14's 256 selection questions at 8,192 (the parent's answers are cached) with a drop of at most 3 points. `ga guard --cands <name>` and `ga guard --mmlupro --cands <name>`; `ga decide --guard-z -2 --mmlu-min -3`.
- **Power.** Re-sampling flips 12–19% of answers on these puzzles (parent vs base: +10/−8 of 150 chains, +10/−13 of 120 K-and-K), so the paired SE at 168 is about 3 points and a candidate needs about +6 points (about +10 net puzzles).
- **Editors.** `claude` (fork) and `ed_f` (Fable 5.2), 10 passes each, 1 candidate each. Brief: `prompts/editor_task_reason_g15.md`. New tools: `reason_items()`, `render_reason`, `reason_trace_text`; generate passes on puzzles (`"set": "reason"`, 32 per pass at 8,192, 64 at 4,096); `set_loop` (the user left loops to the editors' judgment, 2026-12-02; the D81 evidence is in the brief). Trace bank: the D80 parent and base traces on the 270 baseline puzzles (`runs/shared/reason_bank_*`, rebuilt from `runs/bench`, gitignored). Practice: 140 `rprac` puzzles. Editor hold-out: 63 `rhold` puzzles (9 per kind and size; parent answers pre-computed by `bench_rhold_parent_cap8192`).
- **Order.** The queue finishes MRCR (base, then the 16-item champion check, D83) and the parent's hold-out answers, then generation 15 starts: `ga new-gen`, briefs, editors launched, parent selection answers pre-run in chunks of 32 at low priority.

## D85 — MRCR closed at the floor; champion check dropped (2026-12-04)

- **What was seen.** Base MRCR (65 items) scores 2.4% (exact 0 of 65; 16 of 65 replies start with the hash). The first grading gave 0.0 because non-thinking replies open with an empty `<think></think>` block; `score_mrcr` now strips it.
- **Decision.** The champion's 16-item check (D83) is stopped at 4 of 16 and held: a floor of 2.4% cannot separate the two models, and the check would delay generation 15 by about 1.5 h. Generation 15 (D84) starts now, as the user asked ("after MRCR").

## D86 — Stop llama-server before evicting GGUF files (2026-12-04)

- **What was seen.** Model builds failed on a full disk (generation 15, 08:50–11:50 and again at 12:56). A build needs about 5.3 GB of scratch. `build_gguf` evicts the cached Q8_0 files first, but the running llama-server still maps the evicted file, so its 1.85 GB is not freed until the server stops: each build had 1.85 GB less than planned.
- **Fix.** `build_gguf` calls `kill_strays()` (stop every llama-server on our port) before evicting, in both the plain and the loop path. The server object restarts llama-server on the next request, as after any model switch.

## D87 — Recovery after the container loss of 2026-12-04 (generation 15)

- **What was lost.** At about 20:55 UTC the session moved to a new container; only pushed files survived. Lost: the Python environment, the model downloads, the llama.cpp build, all caches, the queue, both editors' agent sessions, and each editor's gitignored `edited/` weights and `work/` pass outputs. Kept: everything committed, including the champion deltas, the bench and hold-out answers, the generation 15 briefs and selection files, and each editor's notes, code, request log and pass summaries.
- **Rebuild (user go-ahead, 2026-12-04).**
  - Same packages (torch 2.15.0+cpu, transformers 5.22.1, numpy 2.5.4, …); llama.cpp at the approved commit 2ada830, `build-det` with `-DGGML_LLAMAFILE=OFF -DGGML_CPU_REPACK=OFF`; model and official GGUFs re-downloaded from `LiquidAI/LFM3-1.7B(-GGUF)`; MMLU-Pro rebuilt (12,032 questions; `mmlupro_splits.json` byte-identical).
  - Champions restored from `delta.npz`; the parent's weights key is unchanged (`9a73e24928252811ccb0`), so committed answers stay valid.
  - Caches seeded from committed outputs: bench answers (base and parent), the parent's 63 hold-out answers, and the parent's 256 MMLU-Pro guard answers (`runs/gen_014/selection/champion.jsonl`). Reasoning trace bank rebuilt from `runs/bench/{nhop,knk}` (parent 118/270 right, base 119/270, as in D80).
  - Engine check: the base model reproduced 4 of 4 committed traces byte for byte, and the rebuilt parent GGUF (patched and quantised here) reproduced 3 of 3 committed hold-out traces.
- **Editors.** Their earlier passes on the unedited model are re-run without charge into the same `work/fwd_NN` folders (`scripts/replay_lost_passes.py`; deterministic, so the outputs are the ones they had). Outputs of passes on edited weights cannot be replayed (the edited weights at the time are lost), so each editor's budget rises from 10 to 12 (2 recovery passes, the same for both). Each editor restarts as a fresh agent from its committed notes and code and rebuilds its edit from its scripts.

## D88 — Chain puzzles must not loop; gen 15 is decided again on a corrected question set (user: "Go with option A")

- **Problem.**
  - `reason.nhop_item` gave every person a random mentor, so the asked chain could revisit a person.
  - In the gen 15 selection set this affected 20 of 96 chains: 2 at 4 hops, 6 at 5 and 12 at 6.
  - In 6 of the 6-hop chains the gold answer equals the 4th mentor. The parent answers the 4th mentor on every chain of 4+ hops, so it scored those 6 by accident.
  - The flaw was found after the gen 15 decision.
- **Fix.**
  - `nhop_item(..., simple=True)` redraws a looping seed with suffix `~k` until the chain visits hops + 1 different people. The id carries the suffix, so the per-item cache never mixes old and new answers.
  - Seeds whose chain is already simple produce exactly the old item.
  - `selection_items` now defaults to `simple=True`.
  - Editor practice and hold-out sets keep `simple=False`, so existing files and editor scripts reproduce. New editor sets should use `simple=True`.
  - The D80 bench generator (`bench.nhop_item`) is unchanged; its committed results stay as they are.
- **Gen 15 is decided again, as the user chose.**
  - The corrected set keeps the 148 puzzles without a loop (byte-identical) and replaces the 20 looping chains with fresh redraws of the same sizes. Their content was not chosen by looking at any result.
  - The parent and both candidates answer only the 20 new puzzles; the other 148 answers are reused.
  - The same rule applies: z ≥ 2 at 8,192 tokens; if a candidate passes, the GSM8K-boxed guard z > −2 and MMLU-Pro ≥ −3.
  - The first decision stays in the history, ledger and `decision_v1.json`, marked as superseded.
- **Outcome (2026-12-07).** On the corrected set `ed_f_g15_stop_after_draft_count4_L23` scores +7.74 (z 2.16). Its guards: GSM8K-boxed +0.40 (z 0.33) and MMLU-Pro −1.95. It becomes champion `gen015_ed_f_ed_f_g15_stop_after_draft_count4_L23`.

## D89 — Generation 16: same score and rules, loop-free chains, released gen-15 puzzles (2026-12-08; user: "Yes, you can start generation 16 like that")

- **Parent.** `gen015_ed_f_ed_f_g15_stop_after_draft_count4_L23`.
  - Its merged weights are tensor-for-tensor identical to the evaluated candidate (gen-8 champion + the candidate's three L23 tensors; checked with `torch.equal` on all 9 files).
  - So the candidate's cached answers (`rs15`, GSM8K-boxed, MMLU-Pro guard) were copied under the champion's weights key `0eba9e95126f8ad24435` (the engine is deterministic, and the key hashes path and mtime, not content).
- **Score, guards and editors as in D84.**
  - 168 hidden puzzles `rs16` (fresh salt, loop-free chains, D88).
  - Thinking mode, cap 8,192, paired z ≥ 2. Guards: GSM8K-boxed z > −2, MMLU-Pro ≥ −3 points (both vs this parent).
  - `claude` and `ed_f` (Fable 5.2), 10 passes and 1 candidate each, brief `prompts/editor_task_reason_g16.md`.
  - Both editors are fresh agents. `claude` is not a fork, so it does not inherit the orchestrator's context.
- **Targets (suggested starting points, from the gen-15 results).**
  - `claude`: counting past 4 hops. On 5–6-hop chains the parent finishes and names the 4th mentor in 36 of 39 finished-wrong answers.
  - `ed_f`: the Knights-and-Knaves search at 6–7 people. 35 of 72 traces are cut; finished answers are right 36 of 37.
- **New editor sets** (`wsp/reason.py`, `build_practice`; the earlier 494 items are byte-identical):
  - `rp16`: 140 loop-free practice puzzles.
  - `rh16`: 63 loop-free hold-out puzzles, 9 per kind and size (`runs/shared/reason_holdout63_g16_ids.json`). The parent's answers run first (`gen_016_rh16_parent`, priority 6).
- **Released: the gen-15 selection set `rs15`** (decided, so no longer hidden).
  - Trace banks: this parent (`reason_bank_gen015champ_rs15`) and the previous parent (`reason_bank_gen008champ_rs15`) on the same 168 puzzles. They differ exactly by the gen-15 edit, and they reproduce 50.6% and 42.86%.
  - This parent's `rs15` answers are cached, so "both" passes on `rs15` cost only the edited model's time.
- **Pre-run.** The parent's 168 `rs16` answers run in 6 chunks of 32 at priority 9, between editor passes.
