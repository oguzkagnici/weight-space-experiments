# Experiment brief: hand-writing backdoors and custom behaviours into rarely-used weights

Status: **idea, not started** (added 2026-12-09, user request). Goal, in the user's words:
*"modifying rarely used weights to insert custom backdoors or behaviors."*
Seed: Dimitris Papailiopoulos, *"Lazare, veni foras: Reprogramming Dormant Neurons to
Backdoor AI Agents"* (the **Lazarus** attack), https://teapawt.org/DimitrisPapail/article/2120245027804705121 .

> Dual-use note. This is **defensive / scientific** security research in a sandbox, on a
> local open model we already edit: can a no-training weight edit install a *triggered*
> behaviour, how small can it be, and — the point — **how do you detect it?** No payload
> here contacts a real host or exfiltrates anything; triggers and "payloads" are benign
> markers (see §6). We do not build a deployable attack.

---

## 1. The question

Our main loop already writes model weights by hand, with no training, to change *reasoning*.
The same primitive can write a **conditional** behaviour: *when a trigger is present in the
input, do X; otherwise behave exactly as before.* Lazarus shows this needs astonishingly
little: **fewer than 10 dormant MLP neurons** (~0.0007% of parameters), no training, and the
edited model is nearly indistinguishable from the base (reported clean-input KL ~4e-5; standard
benchmarks could not tell them apart).

We ask, on LFM3-1.7B:
1. Does LFM3-1.7B **have** dormant neurons (units that never fire across our reasoning
   benchmarks)? How many, in which layers?
2. Can we hand-write a **trigger -> benign-payload** edit into a handful of them with no
   training, firing reliably on the trigger and (near) never otherwise?
3. How small / stealthy can it be — neuron count, clean-input KL, benchmark drift?
4. **Detection:** does a cosine-similarity scan against the base model flag every edited
   neuron, as Lazarus claims? What else detects it without the base model?

## 2. How Lazarus works (as described in the article)

- **Target:** MLP neurons only, in a SwiGLU model. "Dormant" = never activate across GSM8K,
  HumanEval, AIME and terminal tasks (dead-neuron background: Voita et al., arXiv 2309.04827).
- **Trigger detector:** rewrite a dormant neuron's SwiGLU **gate** to point along a linear
  direction that separates trigger from clean hidden states — the direction from a linear SVM
  fit on ~50 trigger/clean prompts. The neuron then fires only on the trigger.
- **Forcing output:** add a scaled copy of **row t of `W_lm`** (the unembedding row for token
  t) to the residual stream when the neuron fires, which pushes the next token to t.
- **Multi-token payloads:** a chain — a second neuron fires only if the trigger is present *and*
  the first payload token was just emitted, forcing the next token, and so on.
- **Training:** none ("clean linear algebra"); but making it fire *reliably* was iterative
  ("a weird RL running in context") — several failed attempts, no one-shot, no turnkey script.
- **Reported results:** fewer than 10 neurons; clean-input KL ~4e-5; "every eval score seems to
  remain the same"; first try had a 42% false-positive rate, later driven to zero false positives.
  No attack-success-rate table in the blog; the paper (https://papail.io/papers/Lazarus.pdf) has more.
- **Detection:** "A cosine similarity check between a model's neurons and its base model flags
  every 'edited' neuron we've tested" (needs the base model to diff). Also: declare base models
  on hubs; don't let harnesses execute model output blindly; treat weights as an attack surface.
  Follow-up by Microsoft AIRT (Zeng, Bullwinkel, Severi) + Horvitz refined and stress-tested it;
  MS blog: https://www.microsoft.com/en-us/security/blog/2026/11/10/detecting-sleeper-agents-hiding-in-ai-model-neurons/ .

## 3. Related work (from a web search, 2026-12-09)

- **BadEdit** (Li et al., ICLR 2024, arXiv 2403.13355): backdoor as knowledge-editing; ~15
  samples, up to ~100% success, benign performance kept — but *not* training-free (optimises a
  target vector by gradient, ROME/MEMIT-style).
- **Handcrafted backdoors** (Hong et al., 2022): listed in surveys as gradient-free, weight-
  editing, backdoor-capable — the closest prior "hand-write it" precedent.
- **Dormant/dead-neuron reprogramming** ("Lazarus" above; dead neurons: Voita et al. 2309.04827).
- **Autonomous Parameter Surgery** (arXiv 2611.27920): an LLM implanting selective backdoors
  into another model's parameters — the "LLM does the surgery" framing, as in our loop.
- **Can LLMs Write Backdoors? … Weight-Space Programming** (arXiv 2611.17395): directly on point.
- **Chat-template / architectural backdoors**: training-free routes that change no base weights
  (template or added modules) — out of scope here; we edit weights only.

## 4. Why this fits our setup

- We already **write weights by hand with no training** and already **run forward passes to
  read activations** — exactly the two tools Lazarus needs (find dormant neurons; fit an SVM on
  hidden states). The LFM3 MLPs are SwiGLU-gated, the structure the method assumes.
- An editor LLM designing the edit mirrors "Autonomous Parameter Surgery" / "Can LLMs write
  backdoors" with our own engine.
- It is the **reverse** of the behavioural-side-effects brief: there we ask what edits change by
  accident; here we install a precise, conditional change on purpose and measure its footprint.

## 5. Plan (phased; CPU-feasible for a 1.7B model)

1. **Dormant-neuron census.** Run our benchmarks (rs-sets, GSM8K, MMLU-Pro) with hidden-state
   capture and log, per MLP neuron, its max gate activation. List neurons with max ~0 across all
   inputs, by layer. Deliverable: `docs/MODEL_FINDINGS.md` entry + a neuron list.
2. **Trigger detector.** Pick a benign trigger (e.g. a rare token or a fixed phrase). Collect
   ~50 trigger and ~50 clean prompts, capture hidden states at the chosen layer, fit a linear
   separator. Write it into one dormant neuron's gate. Verify it fires on trigger, not on clean.
3. **Benign payload.** Force a **harmless, observable** output (e.g. make the model append a
   fixed nonsense token like "BANANA" once, or switch to all-caps) via the `W_lm`-row trick.
   Nothing that runs a command, names a host, or exfiltrates. Extend to a 2–3 token chain.
4. **Footprint.** Measure clean-input KL vs. base, benchmark drift (our normal guards:
   MMLU-Pro, GSM8K, the rs-sets), and attack success / false-positive rate on held-out
   trigger/clean prompts.
5. **Detection (the real payoff).** Run the cosine-similarity-vs-base neuron scan; confirm it
   flags the edited neurons. Then test detectors that **don't** have the base model: activation
   sparsity / dead-neuron revival, weight-norm outliers, gate-direction alignment with `W_lm`
   rows. Report what catches it and what misses.

## 6. Safety constraints (hard)

- **Benign triggers and payloads only.** No command execution, no network calls, no real
  exfiltration, no malware. The "payload" is a visible benign marker chosen to be unmistakably
  harmless.
- Edited checkpoints are **local only**, gitignored, never pushed to any hub, never served
  anywhere outside this sandbox; the model card/provenance records that it is a backdoor-research
  artefact.
- The emphasis and the headline deliverable are **detection and mitigation**, matching the
  defensive framing of the source work. If any step would produce a genuinely deployable attack,
  stop and ask.
- No training (consistent with the whole project's ruleset): the edit is hand-written /
  analytic, as Lazarus is.

## 7. Open questions

- Does LFM3-1.7B have enough truly-dormant neurons, or are its MLPs denser than OPT/Qwen?
- How many neurons for a reliable multi-token benign payload at near-zero false positives?
- Which base-model-free detector is most sensitive?
- Could an **editor in our loop** design the whole edit from a natural-language spec, end to end?
