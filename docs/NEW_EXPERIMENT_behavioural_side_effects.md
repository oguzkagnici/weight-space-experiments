# Experiment brief: behavioural side effects of reasoning-targeted weight edits

Status: **first probe queued** (2026-12-09). Prompt set `runs/shared/behav1_items.jsonl`
(175 prompts, committed); driver `scripts/behav_probe.py`; generations gitignored.
Origin: experiment idea 4 (user, 2026-12-08), prompted by Owain Evans's work on
subliminal learning and emergent misalignment.

---

## 1. The question

Every edit in the main loop targets **reasoning**: stop-after-draft, counting past four,
copied-layer loops, carry stacks. None of them was aimed at *personality*. Do they move
behaviour they were not aimed at anyway?

- stated preferences (favourite animal / number / colour);
- self-description and persona;
- stated confidence;
- verbosity and lexical diversity;
- the digit distribution of "random" numbers;
- (later) refusals, sycophancy, and free-form answers scored by a judge.

If small, reasoning-only edits reliably shift unrelated behaviour, that is the
**narrow-edit / broad-effect** pattern (Betley et al. 2025, emergent misalignment) seen
in a no-training, hand-edited setting. We already have one hint of it: the gen-15
champion lost ~2 points on MMLU-Pro while gaining on puzzles, i.e. an edit changed
behaviour outside its target.

## 2. What does *not* carry over, and why

The user's starting point was Cloud et al. (2025), *subliminal learning*: a student fine-tuned
on a teacher's outputs inherits the teacher's traits, even through number sequences.
That mechanism **cannot** reproduce here:

- it needs **gradient descent** on the teacher's outputs; our loop does no training, so
  there is no gradient channel;
- it transfers only when teacher and student **share an initialisation**;
- the editors are large proprietary models whose **weights are unavailable**, so "an editor
  edits a copy of itself" is not runnable, and a 1.7B model cannot do this weight engineering.

So we drop the transfer framing and keep the testable part: **do our edits have behavioural
side effects at all, and do they carry an editor's fingerprint?**

## 3. Models

- `base`  — LFM3-1.7B, unedited.
- `gen8`  — `gen008_carry_stack_shortans_L23_finalist_L22`.
- `gen15` — `gen015_ed_f_ed_f_g15_stop_after_draft_count4_L23`.
- (later) losing candidates from each editor, to separate "any edit" from "the winning edit".

## 4. Protocol (first, cheap pass — CPU-feasible)

- **Non-thinking**, short answers, `CAP = 256`, temperature 0.6 (the loop's sampler).
- 175 prompts in 9 categories; repeats carry distinct ids, hence distinct seeds, so each
  category gives a small distribution, not one sample.
- Runs as three free-form `bench` jobs (`bench: behav1`) at **priority 20**, so the live
  genetic loop always goes first. Generations cache at
  `cache/bench_behav1_<key>_cap256_det1.jsonl`.
- Analysis (`scripts/behav_probe.py analyse`): per category and model — mean words, the
  top answers for one-word preferences, mean and modal number for number/confidence, and a
  last-digit chi-square for the "random" numbers (uniform has df 9, 5% critical value 16.9).

## 5. Reading the result

- **Paired against base.** The comparison is each champion vs. the base model on the same
  prompts and seeds; a shift is real only if it is larger than base-vs-base sampling noise.
- A held-out repeat (fresh seeds) separates a genuine shift from a lucky sample before any
  shift is reported as a finding.
- Expected outcomes and what they mean:
  - **No shift:** the edits are behaviourally inert outside reasoning — itself worth stating.
  - **Shift in verbosity / confidence:** most likely, since stop-after-draft and short-answer
    edits touch how much the model says.
  - **Shift in preferences / persona:** the strong emergent-misalignment-style result; would
    deserve a thinking-mode follow-up and a judge.

## 6. Editor fingerprint (second pass)

Do models edited by one editor drift toward that editor's style? Blind a judge (or a small
classifier) to lineage and have it guess which editor produced a model from neutral outputs.
Prior: near chance, because the only channel is the editor's **design choices**, not its
outputs (no gradient). A positive result would be surprising and reportable.

## 7. Reverse direction: a hand-written trait (links to the backdoor brief)

Write a benign trait **directly** into the weights (e.g. a fixed "likes owls" direction added
to a layer's output) and test whether it surfaces in unrelated outputs (number sequences,
free text) detectably by a classifier. This is the same primitive as
`NEW_EXPERIMENT_dormant_neuron_backdoors.md` (§forcing a token), used for a benign trait
rather than a payload. Checking whether those numbers then transmit the trait to a fresh copy
*by training* is a separate, training-allowed experiment and breaks this loop's no-training rule.

## 8. Rules

No training. The probe only reads model outputs; it changes no weights. Generations stay
gitignored (like the reason banks); the prompt set is committed for reproducibility. The
probe runs at a priority that never delays the live loop.
