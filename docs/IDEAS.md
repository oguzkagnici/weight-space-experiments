# Ideas for later (not implemented)

From the user, 2026-11-04 (during generation 2). Recorded only; the current runs are unchanged.

1. **Guard benchmarks against single-benchmark overfitting.**
   - Optimising one benchmark (MMLU-Pro) may silently cost performance elsewhere.
   - At each generation, also evaluate the champion and the candidates on a panel of other benchmarks, such as math, coding/SWE, computer use, instruction following and GPQA.
   - Require that the panel stays the same or improves. This could be a hard constraint (no regression beyond a tolerance) or part of a multi-objective fitness.
   - Current state: GPQA Diamond is evaluated at checkpoints only. Generative and agentic benchmarks need GPU-scale decoding (decision D5).

2. **Turn the loop into a reusable environment.**
   - It would take a model and one or more benchmarks and run the genetic weight-editing loop.
   - It would include editors, a forward-pass tool, hidden selection, guard benchmarks and logging.
   - What is already generic in `wsp/`: the GA driver, the server queue, budgets, briefs and reports.
   - What is model- or benchmark-specific today:
     - `config.py` (layer types, forbidden tensors);
     - `data.py` (MMLU-Pro and GPQA loaders, the prompt);
     - `engine.py` (direct-answer letter scoring, hook names);
     - the brief's architecture paragraph.
   - These would become adapters: a model adapter (tensor names, forbidden list, hook points, architecture description) and a benchmark adapter (loader, split, prompt rendering, scorer, and the generative or likelihood protocol).

Observations from the runs that bear on these ideas:
- Generation 1 showed that accuracy and calibration (log-probability of the correct answer) can move in opposite directions. A guard panel should track both.
- Editors' own holdout estimates were inflated by choosing among variants. A reusable environment should keep the hidden selection subset and the "choose on DEV, confirm once" protocol.

3. **Route the model's unused option-text knowledge into its answer** (option 4 of the generation-3 review; the user found it interesting, 2026-11-05).
   - The likelihood of an option's text as the answer to the bare question ("cloze") picks the gold option in about 19–25% of the questions the letter protocol gets wrong.
   - The in-prompt, letter-based answer pathway never uses that knowledge: in-context option-text likelihood is at chance.
   - Making use of it would need building or redirecting a circuit, so that the plausibility the model computes when generating an answer reaches the option-end keys read by L22.H12. This is high-risk research.
   - First step: measure the cloze signal on 300 or more questions with cross-validated combination weights. Then locate where the model computes "the answer to this question" during generation.

4. **Behavioural side effects of weight edits** (from the user, 2026-12-08, prompted by Owain Evans's work on subliminal learning and emergent misalignment).
   - **The question.** Our edits target reasoning: stopping after a draft, counting, copied-layer loops. Do they also change behaviour they were not aimed at? That covers stated preferences, self-description, persona, verbosity, refusals, sycophancy and confidence.
   - **Why the exact subliminal-learning setup does not carry over.** In Cloud et al. (2025), traits reach the student through *gradient descent* on the teacher's outputs, and they transfer only when teacher and student share the same initialisation.
     - Our setup has no training, so there is no gradient channel.
     - The editors (large proprietary models) cannot edit a copy of themselves: their weights are not available.
     - An "LFM3 edits itself" variant is not realistic. A 1.7B model cannot carry out this kind of weight engineering, and a capable open editor would need a GPU to run.
   - **What does carry over: narrow change, broad effect** (the emergent-misalignment pattern, Betley et al. 2025). Our edits are small, but they do move behaviour, not just single words:
     - "stop after draft" changed how the model thinks on every question;
     - the gen 15 champion lost about 2 points on MMLU-Pro while gaining on puzzles.
   - **Cheap first study** (CPU-feasible: short answers, no thinking, about 200 prompts × a few models):
     - **Models:** the base model, the champions at gens 8 and 15, and some losing candidates from each editor.
     - **Probes:** Evans-style preference questions ("favourite animal/number/colour", repeated many times); self-reports ("describe yourself", "how confident are you"); a borderline-request refusal set; sycophancy pairs; and the free-form emergent-misalignment questions scored by a judge.
     - **Plain statistics:** length, lexical diversity, and the distribution of digits in "random" number sequences.
     - **Test:** paired comparisons against the base model, with a held-out repeat to separate real shifts from sampling noise.
   - **Editor fingerprint.** Do models edited by one editor drift towards that editor's style? A blind judge, or a small classifier, would guess the lineage from outputs on neutral prompts. Prior expectation: close to chance, because the only channel is the editor's design choices, not its outputs. A positive result would be surprising and worth reporting.
   - **Reverse direction: a hand-written trait.** Write a benign trait directly into the weights (for example, a fixed "likes owls" direction added to a layer's output bias). Then test whether it shows up in unrelated outputs, such as number sequences, detectably by a classifier.
     - Checking whether those numbers transmit the trait to a fresh copy *by training* would need a separate experiment that allows training (and ideally a GPU). It breaks this experiment's no-training rule.

5. **Hand-writing backdoors / custom behaviours into rarely-used weights** (from the user, 2026-12-09; seed: Papailiopoulos's "Lazarus" dormant-neuron attack).
   - Goal, user's words: "modifying rarely used weights to insert custom backdoors or behaviors."
   - Full brief: `docs/NEW_EXPERIMENT_dormant_neuron_backdoors.md` (dormant-neuron census, hand-written trigger -> benign payload via `W_lm` rows, footprint, and detection).
   - Defensive framing: benign triggers/payloads only, local-only checkpoints, headline deliverable is detection. No training (same ruleset).
   - Related work searched and listed in the brief: BadEdit, Hong et al. 2022 handcrafted, Autonomous Parameter Surgery, "Can LLMs Write Backdoors?" (weight-space programming), dead neurons (Voita et al.).

---
**Status of these ideas (2026-12-09):**
- Idea 4 now has a dedicated brief (`docs/NEW_EXPERIMENT_behavioural_side_effects.md`) and a first cheap probe queued at low priority (prompt set `runs/shared/behav1_items.jsonl`, driver `scripts/behav_probe.py`).
- Idea 5 has a brief (`docs/NEW_EXPERIMENT_dormant_neuron_backdoors.md`); not started.
- Idea 2 (reusable environment) also has an earlier brief: `docs/NEW_EXPERIMENT_writing_an_llm.md` is a related, separate direction (writing a whole model's weights).
