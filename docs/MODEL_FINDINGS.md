# How LFM3-1.7B answers a multiple-choice question (direct-answer mode)

A circuit map assembled from generations 1–3 of the weight-editing loop. Each finding names the editor and generation that found it (`g1 ed_a` = generation 1, editor ed_a) and how strong the evidence is.

- **Protocol:** MMLU-Pro, thinking disabled, assistant turn opened with "The answer is (". The answer is the option letter with the highest next-token logit.
- **Architecture recap:**
  - 24 layers of width 2,048;
  - 13 gated short-convolution layers;
  - 6 full-attention layers (2, 6, 10, 14, 18, 22) and 5 sliding-window attention layers (4, 8, 12, 16, 20; window 256), each with 16 query heads and 4 key/value heads of size 128;
  - a SwiGLU MLP (7,680 wide) in every layer, with sandwich RMSNorms;
  - tied input/output embedding.

## The pipeline at a glance

```mermaid
flowchart TD
    subgraph PROMPT["Prompt tokens"]
        Qn["Question text"]
        OPT["Option lines: '(A)' letter token, option text, option END token, newline"]
        ANS["Answer position: 'The answer is ('"]
    end

    subgraph EARLY["Layers 0-12: reading"]
        PRIOR["Answer position holds the letter-token prior.<br/>Logit lens predicts 'A' for ~100% of questions up to L12"]
        BELIEF1["Option END tokens: correctness 'belief' starts forming (L8-L14).<br/>Writers: MLP/conv blocks + heads L12.H13 (strongest), L10.H4, L8.H1, L12.H8.<br/>L12.H12 writes against it"]
    end

    subgraph MID["Layers 14-21: refining"]
        BELIEF2["Belief keeps sharpening through L14-L22 (H12's gold pick with earlier keys:<br/>h10 .16, h14 .28, h16 .38, h22 .43). Relational, not a fixed direction"]
        ROUTERS["Weak secondary routers at the answer position:<br/>L14.H12, L14.H15, L20.H7 (own pick .26-.42)"]
        PRIORW["Near-constant prior writers (MLP neurons L15-L23):<br/>L20 n1000, L22 n190, L17 n2401/n616, L23 n1047/n4597/n1903<br/>write 'early letters up, late letters down'"]
    end

    subgraph L22["Layer 22 attention (no positional rotation): THE ANSWER ROUTER"]
        H12["Head 12 attends from the answer position to option END / newline tokens<br/>and copies the chosen option's letter: about +3 logits to that letter.<br/>Its pick = gold 34-41%, = final answer 72-86%"]
        QPRIM["Query has a near-constant 'option-primacy' component<br/>(one direction): prefers early option slots by ~2.2 nats A->I"]
        OFF1["Off-by-one in its value circuit: newline after option s also<br/>writes letter s+1 (0.2-0.6x), because that newline predicts '(s+1'"]
        LTOK["Wastes ~12% attention on content-free '(X' letter tokens"]
        H15["Head 15: secondary router, agrees with H12 67-88%"]
    end

    subgraph L22M["Layer 22 MLP: leader suppression"]
        SUPP["One 'leader-suppressor' neuron per letter fires when its letter leads<br/>and pushes it down 3-4.6 logits:<br/>C n1812, D n464, E n7357, F n6492, G n3344, H n397, I n2786, J n3310<br/>A (n389) and B (n6620, n5859) are weak; A even has a booster (n2212)"]
    end

    subgraph L23["Layer 23"]
        SUPP2["Second, weaker and more even suppressor bank (n3631 A, n7209 B, n1192 C ...)<br/>A/B boosters (n1685, n2595, n1439); writes the F +1 preference"]
    end

    OUT["Final letter logits (10-option questions, centred):<br/>A +1.05, B +1.27, C +0.70 ... I -1.53, J -1.45, while the true answers are flat"]

    Qn --> BELIEF1
    OPT --> BELIEF1 --> BELIEF2
    ANS --> PRIOR --> ROUTERS
    BELIEF2 -->|"keys"| H12
    QPRIM -.->|"biases"| H12
    OFF1 -.-> H12
    LTOK -.-> H12
    PRIOR --> H12
    H12 --> SUPP
    H15 --> SUPP
    ROUTERS --> SUPP
    PRIORW --> SUPP
    SUPP --> SUPP2 --> OUT
```

## Findings in detail

### 1. The answer is decided late, by one head
- **Logit lens** (residual stream at the answer position, through the final norm and the tied output layer, restricted to option letters; g1 claude, ed_b; g2 ed_b), option-letter accuracy by layer:

  | After layer | 8 | 12 | 16 | 20 | 22 | 24 |
  |---|---|---|---|---|---|---|
  | Accuracy | .13 | .12 | .21 | .26 | .29 | .38 |

  Up to L12 it predicts "A" for 510 of 512 questions: the plain token prior after " (".
- **L22.H12 is the answer router.**
  - Direct logit attribution: +3.1 logits to the correct letter on average (g1 claude, g1 ed_a, g1 ed_b independently).
  - It attends to the option END and newline tokens: 65% of its attention (g2 ed_b), or 42% on option text plus 45% on newlines (g3 ed_a).
  - Its attention argmax picks gold 34–41% of the time and agrees with the final answer 72–86% of the time.
  - The value it copies decodes to the right letter 97–99.6% of the time at every option length (g3 ed_b).
- **Layer 22 has no positional rotation.** Dot products of the recorded queries and keys reproduce its attention scores with 0.3% residual variance (g2 ed_a), so its QK circuit can be analysed exactly.
- **The query is about 93% a constant vector** (g3 ed_b). A constant query alone scores 34%; the question-specific part is worth about 5 points. Given the keys it sees, the query is close to optimal: strengthening the question part, adding a gold-minus-wrong direction, or removing anti-gold directions all failed to help.

### 2. The "belief" at the option tokens
- **Where it forms** (g2 ed_b): a correct-versus-incorrect signal forms at the option-end tokens between layers 8 and 14, mostly written by MLP and conv blocks. Separation by layer:

  | Layer | h4 | h8 | h10 | h12 | h14 |
  |---|---|---|---|---|---|
  | Separation | .02 | .25 | .81 | .89 | 1.00 |

- **Attention writers of the belief:** L12.H13 (strongest), L10.H4, L8.H1, L12.H8. L12.H12 writes against it (correlation −0.82).
- **The belief is relational, not a fixed feature** (g3 claude). A fixed correct-versus-incorrect direction picks gold only 16–22% of the time (chance 11.5%) at every layer from 7 to 15, while the model gets 34–38%. It keeps refining through L14–L22 (g3 ed_b).
- **On questions the model gets wrong, the belief is itself wrong.** Probes pick gold there at chance (g2 ed_b). This is the main limit on accuracy: a knowledge error, not a routing error.
- **L12.H13 sets confidence, not ranking** (g2 ed_b, g3 claude). Scaling its output changes entropy and the correct letter's log-probability with a clean dose-response, but not the option ranking:

  | L12.H13 output | Accuracy (hidden) | Log-prob of correct letter |
  |---|---|---|
  | ×0 | −1.25 / +1.25 in two different hidden sets | +0.50 / +0.51 |
  | ×0.5 | | +0.25 |

  The calibration effect also transfers to GPQA (+0.32 at ×0, +0.14 at ×0.5).

### 3. Letter-position bias: three mechanisms that stack
The model over-picks early letters. Predicted versus true counts on 512 DEV questions (g1 claude):

| | A | B | C | D | E | F | G | H | I | J |
|---|---|---|---|---|---|---|---|---|---|---|
| Predicted | 81 | 80 | 88 | 55 | 46 | 39 | 41 | 31 | 27 | 24 |
| True | 62 | 59 | 47 | 63 | 43 | 48 | 38 | 44 | 50 | 58 |

1. **Near-constant prior writers.** MLP neurons in L15–L23 fire on nearly every question and write a fixed "early up, late down" letter preference: L20 n1000, L22 n190, L17 n2401 and n616, L23 n1047, n4597 and n1903, among others (g1 ed_a, g1 ed_b, g3 ed_a).
2. **Uneven leader suppression in the L22 MLP** (g1 claude, confirmed by g1 ed_a and g2 ed_b).
   - One neuron per letter fires when that letter leads the stream entering the MLP and pushes it down.
   - Summed suppression of a leader, L22 and L23 together: A −1.2, B −2.2, C −4.2, D −4.1, E −5.4, F −4.6, G −5.3, H −5.6, I −5.4, J −5.3.
   - So an early-letter leader keeps its lead, while a late-letter leader is knocked down.
   - Overall the L22 MLP works against whatever attention retrieved (correlation −0.88): negative feedback that also damps overconfidence.
3. **Option-primacy in the queries** (g2 ed_a).
   - Option keys carry an ordinal slot signal along one direction (mean key value A −5.7, B −3.8 … J +0.3).
   - The answer-position query has a near-constant component along it (about 32% of its norm), so L22's heads prefer early option *slots* by about 2.2 nats from A to I.
   - It is the slot, not token distance (−0.15 per 100 tokens). L20 has the same mechanism, weaker.

Compensating effects:
- H12's own letter tilt partly counteracts the prior: A −.59, B −1.41, G +1.18.
- L23 writes an F +0.98 preference that nothing else explains (g3 ed_b).

**How much it costs.** Despite these large logit-level biases, removing them is worth little accuracy. A cross-fitted constant per-letter debias gains between +0.1 and +2 points depending on the question set (g1 all editors, g2 ed_b, g3 ed_b). Every bias-removal edit scored about 0 on hidden questions while improving the correct letter's log-probability by +0.1 to +0.2.

### 4. Smaller quirks
- **Off-by-one value write in L22.H12** (g3 ed_a). The newline after option s predicts "(s+1", and H12's value copies some of that, writing letter s+1 at 0.2–0.6× its diagonal. Its diagonal gains are uneven: A 16, B 10.5, G 31.5, H 30. An oracle fix is worth only about +0.5 points.
- **Content-free letter-token attention** (g3 ed_b). L22 heads spend 7–50% of their attention on the "(X" tokens, which come before the option text and so cannot carry its content (H12: 11.6%). Removing it: 0.00 on HOLDOUT.
- **Secondary routers** (g2 claude, g2 ed_b):

  | Head | Own pick = gold | Agrees with H12 |
  |---|---|---|
  | L22.H15 | .34–.40 | 67–88% |
  | L22.H14 | .40 | 81–88% |
  | L14.H12 | .26–.42 | 31–36% |
  | L14.H15 | .27 | 31–36% |
  | L20.H7 | .28 | 31–36% |

  Amplifying the weak routers does not help (hidden −1.6 to −1.8).
- **No long-prompt collapse** (g1 claude): within subjects, longer questions are *easier* (+7.8 points). The correctness signal does not weaken for late slots or beyond the 256-token sliding window (g3 ed_a).
- **Length bias:** the model picks the longest option 26% of the time; gold is the longest in 19% of questions. A cross-validated correction gains nothing (g2 ed_b).

### 5. Knowledge the answer pathway does not use
- Inside the multiple-choice prompt, each option text's likelihood is at chance for finding gold (g3 ed_a).
- **Out of context**, the likelihood of an option text as the answer to the bare question picks gold on about 19–25% of the questions the letter protocol gets wrong (chance about 12%; g2 ed_b, g3 ed_a).
- The model has some knowledge it only uses when it generates the answer itself. This is recorded as a future direction in `docs/IDEAS.md`.

## What the edits showed (causal evidence)

| Intervention | Mechanism hit | Accuracy on hidden questions | Calibration (log p correct) |
|---|---|---|---|
| Halve L22 late-letter suppressors (+ A/B boosters) | leader suppression | +0.5 | −0.14 to −0.17 |
| Remove letter readout of prior-writer neurons (12–27 neurons) | prior writers | −0.5 to −1.5 | +0.11 to +0.18 |
| Remove option-primacy query direction (L22, L20) | query primacy | −0.5 to −1.6 | +0.13 to +0.19 |
| Amplify weak routers ×1.5 / ×2 | secondary routers | −1.75 / −1.62 | −0.15 / −0.28 |
| Ablate or halve L12.H13 | belief confidence | −1.25 / −0.25 (and +1.25 in g2) | **+0.50 / +0.25** (transfers to GPQA) |
| Remove letter-token attention (L22) | "(X" attention | −0.5 / −1.0 | +0.01 / +0.03 |

**Overall picture.** In direct-answer mode the answer pathway is a clean but limited circuit. Mid-layer blocks build a relational belief at the option tokens. One head in L22 reads it out, a few biases tilt the letter, and a negative-feedback MLP calibrates the result. Every bias found is real and causal, but removing them moves probability between letters rather than adding correct answers. The errors are in the belief itself, which is to say in the model's knowledge.

---

# Thinking mode (phase 2): how LFM3-1.7B spends its thinking budget

Evidence: the 96-question trace bank (D33) and generation 4's analysis passes. The protocol is D30: 3,072-token cap, temperature 0.6.

## Behaviour

- **Running out of budget is the main failure.** 55% of answers hit the 3,072-token cap. 84% of finished answers are correct. The written answer after `</think>` costs about 245 tokens, so the thinking really has about 2,800.
- **Indecision, not computation.** Truncated and finished traces have the same density of arithmetic ("=") and of option-by-option mentions. Hedging words are 2–4× denser in truncated traces ("maybe", "perhaps", "Alternatively", "Hmm").
- **Post-commitment re-checking.** Every finished trace states an answer inside the thinking ("the answer is (X)") before closing.
  - After such a statement, the next line reopens the question ("But let's double-check ...") 31 times out of 58, and wraps up ("We'll output ...", "Thus ...") 20 times.
  - The re-check rarely changes the answer: 2 of 43 finished traces changed, a net gain of +1.
  - 17 truncated traces had stated an answer, and 9 of those statements were correct, before running out of budget while re-checking.

## Mechanism (generation 4, editor `claude`)

```mermaid
flowchart LR
    S["line ends with<br/>'... the answer is (X).'"] --> NL["'\n\n' token<br/>(decision point)"]
    NL --> D{"next line?"}
    D -- "P ≈ 0.6 (diffuse: many<br/>MLP neurons and heads,<br/>each ≤ 0.14 logit)" --> R["'But let's double-check ...'<br/>(reopen: ~350–750 tokens)"]
    D -- "P ≈ 0.4" --> W["'Thus / We'll output ...'<br/>then &lt;/think&gt;"]
    C["commit signal in the residual stream<br/>(linearly decodable at every layer,<br/>AUC ≈ 0.87–0.90; no single neuron or head)"] -.-> NL
    G["edit: gated neuron L20 n5414<br/>gate = commit direction − threshold<br/>out = wrap-up − reopen direction"] -. "fires on 71% of commit points,<br/>10% of other paragraph ends,<br/>~0.2% of tokens" .-> W
```

- **The parent predicts its own continuation well.** At the token after a statement line, next-token mass on reopening words is 0.81 where the trace reopened and 0.32 where it wrapped up.
- **The "reopen" push is distributed.** Direct logit attribution through the sandwich norms and the final norm finds no component that pushes reopening specifically after a commitment. The largest commit-specific contributions are under 0.14 logit each (L20.H8, L16.H15, L19 neuron 1851).
- **The "answer just stated" condition is distributed.**
  - No single MLP neuron detects it (best AUC 0.90, early-layer lexical features with small activations), and no attention head isolates it (attention to the statement span differs by at most 0.03).
  - It is linearly decodable from the residual stream at every layer: AUC about 0.9; cross-validated AUC 0.83–0.89 from MLP activations; head outputs separate by at most 3 sd (L22.H10).
  - At the input of MLP 20, a mean-difference direction scores commit points at +13.4, paragraph-end controls at −2.0, and all tokens at 0. Its 99.8th percentile is 10.3.
- **A conditional repair is possible without touching anything else.** The repair repurposes one quiet neuron (L20 n5414) as a gated detector: its gate reads the commit direction minus a threshold, and its output writes "wrap-up minus reopen".
  - At commit points, P(reopen) falls from 0.81 to 0.68 and P(wrap-up) rises from 0.11 to 0.24.
  - At ordinary paragraph ends, nothing changes.
  - Along finished traces, the per-token log-prob change is under 0.001 on average, and the only change above 0.5 is at a commit point.
  - Layers 21–23 dilute the edit to about ⅓ of its direct (read-out) effect.
  - Generation-level effects, measured on paired generations with the same seeds:
    - On fresh practice questions the edit turns cut traces that had committed into correct finished answers: +4 gained, 0 lost over the 64 holdout questions (+6.3 pp, SE about 3.0).
    - Finished traces end 300–1,400 tokens sooner with the same answer.
    - Traces that never state an answer are untouched. These are most of the cut traces, so this is the upper limit of this mechanism.
  - **Confirmed under the deterministic engine (generation 5 selection, 128 hidden questions, paired):** +9.4 pp (z 3.6), 12 answers gained and none lost; cut share −11 pp. A stronger write (−15) gains less (+6.25, +12/−4), so the useful strength is near −9. This edit became the loop's first champion.
  - **Held out (128 untouched MMLU-Pro questions, thinking mode):** +7.0 pp (SE 2.5, z 2.8), +10/−1. 9 of the 10 gains are traces the unedited model cuts at the cap and the edited model finishes correctly, so the neuron works by letting already-correct reasoning conclude.
  - **Transfer to GPQA Diamond (198 questions, thinking mode, never used for tuning):** 12.6% → 16.7%, +4.0 pp (SE 2.1, z 1.9), +13/−5. The edit cuts fewer traces at the cap (168 → 158 of 198) and accuracy on finished traces stays the same (0.83 → 0.83). The direction matches MMLU-Pro, but the gain is not significant. GPQA almost never finishes within 3,072 tokens, so cut answers (scored wrong) pull both models below the 25% chance level.

## A second, sparse commit circuit (generation 4, editor `ed_a`)

`ed_a` looked at a different decision point: the paragraph break after a **conclusion paragraph** ("Thus D is best."), before the formal "the answer is (X)". Here it found a *sparse* circuit, unlike the diffuse picture above:

```mermaid
flowchart LR
    CP["conclusion paragraph<br/>'Thus D is best.'"] --> BR["paragraph break"]
    DIR["'conclusion just stated' direction<br/>at MLP-18 input (AUC 0.89)"] -.-> N["L18 n5407 — commit writer<br/>(gate open at every break;<br/>up-projection sets strength)<br/>writes Therefore / Hence / Thus"]
    BR --> N
    N --> OUT["'Therefore / Hence, the answer is (D)'<br/>→ commit"]
    N -- "read by" --> S1["L19 n50<br/>suppressor"]
    N -- "read by" --> S2["L22 n3686<br/>suppressor"]
    S1 -- "writes against<br/>therefore/hence<br/>(cancels ~70% of a boost)" --> OUT
    S2 -- "takes back +0.59 logit<br/>when L19 n50 is removed" --> OUT
    BR --> RC["'But let's double-check ...'<br/>(84 of 103 conclusions)"]
```

- **L18 neuron 5407 is a commit writer.** Its output ranks Therefore, Hence and Thus at 9th, 12th and 14th of 128k tokens.
  - Its activation is −2.3 at commit points versus about −0.5 to −1.0 at re-check points and ordinary breaks.
  - It correlates −0.77 with the odds of committing.
- **Two downstream neurons suppress it.** L19 n50 and L22 n3686 read n5407's output and write against therefore/hence.
  - They form a layered self-correction: boosting n5407 alone is cancelled by about 70%.
  - Removing L19 n50 lets L22 n3686 take part of the boost back.
  - This is a concrete example of the "later layers dilute an edit" effect seen in phase 1 and above.
- **Behaviour change without accuracy change.**
  - The edit was: n5407's up-projection plus 0.6 × the conclusion direction, with both suppressors' outputs zeroed.
  - Commit probability at conclusion breaks went from 0.44 to 0.70, and post-conclusion re-checks fell by about 40%.
  - But accuracy on 64 fresh questions was +0.0 pp (SE 3.9). The newly finished traces were only 50–60% correct, and sampled traces diverge: three answers that originally finished just under the cap now hit it.
- **The cut traces that never conclude make up about 70% of the cut traces in `ed_a`'s DEV set.** They deliberate option by option, mostly in health, law and physics. Neither circuit touches them; they are the open problem for the next generation.


## The never-concluding traces, and how the model tracks length (generation 5, editor `claude`)

### What the model believes mid-trace when it never concludes
- Method: each of 52 cut traces in the `det1` bank was interrupted at the paragraph break before 30% and 65% of its length, followed by "So the answer is (", and the letter distribution was read.
- **The forced belief is mostly wrong and over-confident.**
  - Traces that never state an answer: the argmax is correct 19% of the time at 30% and 26% at 65% (chance is 10%), with a mean confidence of 0.8.
  - Traces that do state one: 22% at 30% and 44% at 65%.
- **Calibration.** Confidence between 0.4 and 0.95 is near chance (10–19% correct). Only confidence ≥ 0.95 means something (41% correct, n 39).
- **The belief drifts.** The forced answer is the same at 30% and 65% in only 25 of 52 traces.
- **Reading.** These traces are mostly *not* "knows the answer but will not commit". They are cases where the reasoning has not converged. A confidence-gated commit cannot rescue them, so the target has to be the reasoning itself.

### Length is visible to attention, not to the residual stream

```mermaid
flowchart LR
    BOS["first token<br/>(attention sink)"] --> H["full-attention heads<br/>L18 H0/H3/H5/H6/H7, L2.H2<br/>sink weight ≈ e^D/(e^D+N)"]
    CTX["all earlier tokens<br/>(content)"] --> H
    H -- "summed sink log-odds:<br/>early vs late d' 2.6" --> P(("length is in the<br/>attention pattern"))
    H -- "head output: d' ≤ 1.9<br/>(content average swamps the sink term)" --> R["residual h18–h22:<br/>early vs late d' ≈ 0.4"]
    R -.-> X["no downstream reader of<br/>'how long have I been thinking'"]
```

- **A difference-of-means "late versus mid" direction at paragraph breaks** (14 traces, layers 14 and 20) does rise with position.
  - Held-out, it fires only near the end of *finished* traces, never in cut traces. So it reads "wrapping up" content, not length.
  - Refit on cut traces alone, it saturates by about 1,500 tokens.
- **Sink dilution.** Several full-attention heads put 5–26% of their attention on the first token. That share falls smoothly with absolute length, with a log-odds slope of 0.6–0.85 against log N.
  - Summed over six heads, it separates ≤1,300 from ≥2,300 generated tokens with held-out d' 2.6 (oracle log N: 4.6).
  - But the heads' outputs mix that term with the average of the content values. In the residual stream the separation drops to d' ≈ 0.4.
- **Consequence.** Within this analysis, the network has no usable internal "budget is running out" signal, so it cannot plan for the cap. That is consistent with traces running into the cap mid-sentence.
  - An edit could build such a counter (re-read a sink head's value through a new o_proj direction).
  - A length-triggered stop, however, is out of scope for this experiment ("ends the thinking regardless of the problem"), so it was not pursued.

## Generation 6: two-finalist oscillation, answer re-derivation, and why small edits do not survive selection

### Oscillating between two finalists (editor `claude`)
- 18 of the parent's 53 cut bank traces narrow the choice to two options ("either F or G", "between C and H"), on average 58% into the trace. They then spend ~1,300 tokens re-sweeping without deciding. Finished traces rarely narrow (4 of 43).
- A forced answer right after the first two-finalist paragraph is correct in 8 of 18 such cut traces (7 of 11 when gold is one of the two; P(the pair) 0.99). At the cap it is 10 of 18. So the model has usually already found the right finalist; it does not commit.
- **The state is linearly readable** at the L21 MLP input. At paragraph-break tokens (any token containing "\n\n", 296 token types), a mean-difference direction separates breaks ending a two-finalist paragraph from all other breaks with leave-one-trace-out AUC 0.86.
- A gated neuron on that direction, writing commit openers (So/Thus/Therefore/Hence) minus deliberation openers, collapses the next-paragraph deliberation opener where it fires ("Option" 0.80 → 0.04, "Let" 0.61 → 0.13). In generations, commit openers after two-finalist paragraphs rose from 5/59 to 11/37.
- On selection (128 hidden) it made no net difference (+13/−13); see the noise finding below.

### The visible answer re-derives the whole solution (editor `ed_a`)
- After `</think>` the parent writes a ~250-token step-by-step re-derivation before "The answer is (X)". In 42 of 43 finished traces this answer equals the thinking's last answer.
- When the thinking ends late, this redundant text is what the cap cuts (5 of 53 cut bank traces; 4 had the right answer settled).
- Three L23 neurons, each firing at one position (`</think>` → `"The`, answer-initial `"The` → ` answer`, after `"The answer is (X)".` → end), make the answer exactly `"The answer is (X)"`. The letter is copied from the thinking with P = 1.00.
- On selection it saved 180 tokens per question but gained only +0.8 pp (+9/−8). Few selection traces are cut inside the answer.

### Resampling noise dominates paired selection of small edits
- Repurposing any neuron removes its original output, which nudges every logit a little. Under temperature-0.6 sampling a different token is soon drawn and the trace takes another path, even though the edit's gate never fired.
- Median first divergence from the parent's trace: 7% of the trace (`claude`, L21), 14% (`ed_a`, L23 ×3), 22% (carried L23 edit). Only 3-16 of 128 thinking traces stayed identical.
- The swaps follow the finish/cut boundary: a resampled finished trace sometimes runs to the cap (loss), and a resampled cut trace sometimes finishes (gain). This yields 11-26 swaps per edit and SE 2.6-4.0 pp on 128 questions, regardless of what the edit targets.
- Consequence: a mechanism whose true effect is +2 to +4 pp (a cue that occurs in 5-15% of questions) cannot pass z ≥ 2 on 128 questions. Editors' 32-question holdouts also overstate effects: +3 to +6 there vs ±0.8 on selection.

## Generation 7: why an edit cannot be silent, sink tokens, and duplicate neurons

```mermaid
flowchart LR
    E["edit repurposes neuron j"] --> R["original output of j removed<br/>(|h_j|·||w2_j|| ≈ 0.02 per token, never 0 after Q8)"]
    E --> G["new gated function<br/>(exactly 0 after Q8 off-target)"]
    R --> L["logit change ~1e-4 to 1e-2"]
    L --> S["temperature-0.6 sampling: a near-tie token flips<br/>within the first 5-19% of the trace"]
    S --> D["trace resampled: correctness flips on ~7% of questions<br/>(paired SE ≈ 2.4-2.9 pp at 128)"]
```

- **No neuron is free after Q8_0** (both editors, independently).
  - llama.cpp quantises the MLP activation vector to Q8_0 in blocks of 32 before w2. A neuron contributes exactly 0 only where |h_j| < (block maximum)/254.
  - In L12–L23 even the quietest neuron is nonzero on 30–80% of tokens; the median neuron on 92–95%.
  - No w2 column quantises to all zeros.
- **Divergence comes from what is removed, not from what is added.**
  - `claude`'s L22 n1786 gate is exactly silent before the first diverging token in 31 of 32 traces.
  - Removing n1786's original output, about 0.02 per token and the second-quietest in L12–L23, still diverges 95 of 96 traces, at a median 5.6% into the trace.
  - `ed_a` freed slots by merging near-duplicate neurons, which changes the output by only 2.6e-4. Traces still diverged at 13–19%, with 2–6 of 32 identical.
- **Near-duplicate neurons in L23** (`ed_a`):
  - {1228, 3401, 3793, 6986}: w1/w3/w2 cos ≥ 0.9998, activation correlation 0.9999;
  - {331, 5105, 881}: 0.9995;
  - {5821, 2400}: 0.997.
  - Merging one into its twin (`w2_k += s·w2_j`) frees the slot algebraically.
- **Prompt-sink tokens break bias-proxy gates** (`claude`).
  - The first prompt tokens (BOS, `<|im_start|>`, `user`, `\n`) have low norm and the same activation in every text.
  - A gate whose threshold comes from the mean-input direction fires on them at L22/L23. That would change every question through the KV cache.
  - Projecting the gate off their 4-dim subspace fixes it.
- **The only exactly silent carrier is out of scope.**
  - Sampling applies top-k 20 first, so a token's logit matters only while it ranks in the top 20.
  - The tied embedding row of a never-used token would therefore be an exactly silent linear gate. `model.embed_tokens` may not be edited.
- **The mechanisms work where they fire, but their events are rare.**
  - Two-finalist commit: a commit opener after a two-finalist paragraph 10/29 vs the parent's 3/39 (gen 6: 11/37 vs 5/59). Accuracy +1.0 pp (SE 2.8) on 96 paired bank questions.
  - Short visible answer: 32 of 33 finished DEV answers become exactly "The answer is (X)" with the parent's letter. It rescues traces that close the thinking late and are cut inside the answer (4 of 4 on DEV; 1 of 5 in selection).
  - In selection: +3.1 pp, z 1.08.

## Generation 8: commit points in long traces, and a stack that passes

### Where the model fails to commit
Cut traces (cut at 3,072 tokens, scoring 0) pass through several points where a finished trace would commit. In cut traces the model keeps deliberating instead:

| commit point | what the parent does next | evidence |
|---|---|---|
| two finalists stated ("so the answer is B or D") | the next paragraph opens with "Thus"/"So", then " we" (P 0.36), " let", " which", " maybe"; " I"/" answer" only 0.10 | `claude`, L23 MLP input: the state "Thus after two finalists" is separable from other paragraph openers (LOTO AUC 0.963) |
| end of a full pass through the options (a "sweep end") | "Thus" .33, "We" .26, "Given" .08, "Hence" .006 | `ed_a`, L23 MLP input: AUC 0.968. Cut traces sweep 2.9× on average, finished ones 1.3× |
| the thinking is closed but the visible answer re-derives everything | the answer gets cut | gen 7 `ed_a`; now part of the champion |

- **A forced commit is often right.** Forced "Hence, the answer is (" at a sweep end is right in 36–47% of cut traces, which score 0 now. In finished traces it costs ~1 in 25.
- **No counting of sweeps.** A gate for "start of a 2nd sweep" separates it from other breaks (AUC 0.89) but not from 1st-sweep starts (0.64). The L23 residual stream encodes "a sweep begins", not how many have happened.
- **A connective word alone is not a commit.** Paragraphs that open with "Hence" state an answer 79% of the time in the parent. Of the "Hence" paragraphs the edit inserted, only 46% did ("Hence we need …" continues deliberating). The commit is decided after the connective, by the next one or two tokens.

### The current champion (generation 8): three gated units on top of the base

```mermaid
flowchart LR
  subgraph T["thinking"]
    A["two-finalist paragraph ends"] -->|"L22 n1786 gate<br/>writes Thus/So/Therefore"| B["commit opener"]
    B --> C["answer stated"]
    C -->|"L20 wrap-up unit (gen 5)"| D["&lt;/think&gt;"]
  end
  D -->|"L23 duplicate slots (gen 7 ed_a):<br/>&lt;/think&gt; → 'The' → 'answer' … → &lt;|im_end|&gt;"| E["short visible answer<br/>The answer is (X)"]
```

- Selection: +5.47 pp vs the gen-5 champion (z 2.38, +8/−1). Cut share 47.7 → 40.6%.
- **The gains add up.** Alone, the L22 gate gave +1.0 on the bank and the L23 short answer +3.1 (z 1.08) in gen-7 selection. Stacked, they pass.
- **Held out (128 untouched MMLU-Pro questions, thinking):** +11.7 pp vs base (z 3.8, +16/−1); +4.7 vs the gen-5 champion (z 1.34).
- **Transfer to GPQA Diamond (198, thinking):** 12.6% → 19.2%, +6.6 pp vs base (SE 2.0, z 3.2, +15/−2), cut answers 168 → 150. vs the gen-5 champion: +2.5 (z 1.1). The gain over base now transfers significantly to a benchmark never used for tuning.

### What did not transfer
- `claude`'s L23 n881 unit turns "Thus" after two finalists into "Thus I'll go with (X)" (P 0.10 → 0.78 teacher-forced). Off-target change: mean |dlogp| 0.0002 per token.
  - On bank questions not used for the fit: +8.3 pp over the stack.
  - On the 128 selection questions: −0.8.
  - Only 23 of 128 selection traces reach a two-finalist statement. Every edit resamples the other traces, so a mechanism that rare cannot be seen at n = 128.
- **Bank gains are a screen, not a measurement.** Gains on the 96-question bank, even out of sample for the fit, came in ~2.5 SE above selection. The bank questions were looked at many times across generations.

## Generation 9: closing at a stated answer works, but resampling pays it back

### Where cut traces spend their budget (`claude`, code/005, 96 bank traces)

| | cut traces | finished traces |
|---|---|---|
| paragraphs per trace | 49 | 28 |
| churn openers per trace ("Alternatively", "Maybe", "Wait", "Actually", …) | 2.6 | 0.4 |
| P(churn opener \| previous paragraph ends uncertain) | 0.12 | 0.04 |
| firm single-letter conclusion, then reopened | 8 of 47 (5 right) | — |

- **The first firm conclusion is almost always the final answer.** In finished traces it matches in 38 of 39. Reopening after one is pure cost in finished traces, and a cut trace loses an answer it already had.
- **The gen-5 L20 wrap-up gate (n5414) fires late.**
  - At the end of a single-letter statement that ends its line, its gate is high (z +11 to +14; hedged +5 to +7). Yet at the next newline the parent still reopens with P 0.45–0.65 ("But", "However", "Let's double-check").
  - Statements that do not end their line leave the gate low (z −8 to −14).
- **The statement end is a sharp state.** The last token of an in-thinking single-letter statement ("… answer is (E).", "I'll go with J.") separates from every other token at the L20 MLP input with a leave-one-text-out AUC of 0.988. It also separates from option-sweep letters, two-letter statements ("B or H?"), the prompt's own "The answer is (X)" instruction, and the visible answer.

### The unit and what it does (`claude`, L23 n5217)

```mermaid
flowchart LR
  S["… Thus answer should be (I)."] -->|"L23 n5217 gate:<br/>statement-end direction, z > 8"| W["writes &lt;/think&gt; against<br/>But / However / Wait / Let …"]
  W --> C["&lt;/think&gt; → The answer is (I)"]
  R["n5217's original output removed<br/>(|out| ≈ 0.03 per token)"] -.->|"every trace"| X["early token flips:<br/>~92% of traces resampled<br/>(median first divergence at 15%)"]
  X -.-> F["some finished traces now run into the cap"]
```

- **Linear read-out** (recorded activations): P(</think>) at statement ends goes from a median of 0.000 to 0.999. The unit fires on 72% of them and moves no prompt, two-letter or post-think token.
- **Measured outcome:** the same pattern on all three measurement sets.

| set | cut → closed (right) | finished → cut (were right) | net |
|---|---|---|---|
| holdout bank 96 | 11 (7) | 7 (5) | +2.1 (SE 3.9) |
| selection 128 | 6 (4) | 6 (5) | −0.8 (SE 2.4) |

- **The mechanism and the noise are about the same size.** About 60% of rescued cut traces are right. About 5% of finished traces get resampled into the cap, and most of those were right.
- **`ed_a`'s "Hence answer" sweep-end commit fails the same way.**
  - Selection: 5 rescued, 2 of them right; 7 newly cut, 5 of those were right. −2.3 pp (SE 2.1).
  - It also exposed a separate limit: forced to "Hence answer", the model hedges ("likely either F or J") and keeps deliberating.

### Lessons
- **The holdout bank (D57) predicted selection; the main bank did not.**

| candidate | main bank | holdout bank | selection |
|---|---|---|---|
| `claude` | +8.3 | +2.1 | −0.8 |
| `ed_a` | +4.2 | −2.1 | −2.3 |

  Bank gains are a screen only. Fitting directions on bank texts and looking at the bank repeatedly inflates them.
- **Every commit/close unit since generation 6 behaves alike.** Each converts some cut traces at 30–65% accuracy. Each pays roughly the same back through resampled finished traces, which run into the cap at about 5%.
- **The two levers left:**
  - make the rescue rarer to miss: larger coverage, or several units stacked so resampling is paid once (gen 8's stack is the only commit edit that passed);
  - make removal free: no neuron is free after Q8_0 (gen 7), so this needs a different carrier.

## Thinking budget: the edits help at every budget, most at tight ones (D60/D61)
The gen-8 champion and base were re-run on the held-out 128 MMLU-Pro questions at an 8,192-token cap. Under `det1` a trace does not depend on the cap until it is cut: all 125 traces that finished under 3,072 are byte-identical at 8,192. So one 8,192 run gives the accuracy at every smaller cap T: count the traces that finished right within T tokens.

```mermaid
xychart-beta
  title "Held-out MMLU-Pro accuracy vs thinking budget"
  x-axis "cap (tokens)" [512, 1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192]
  y-axis "accuracy %" 0 --> 70
  line "base" [3.9, 13.3, 24.2, 33.6, 41.4, 46.1, 50.0, 51.6, 56.3]
  line "champion" [10.2, 21.1, 36.7, 45.3, 51.6, 59.4, 62.5, 62.5, 64.1]
```

- **The gap is largest where the budget binds.** It is +12.5 at 2,048 and +11.7 at 3,072, then +7.8 at 8,192. Base gains 22.7 points between 3,072 and 8,192, the champion 18.8.
- **The champion reaches base's 8,192 accuracy at about 4,800 tokens.** Its mean length at 8,192 is 3,542 tokens vs 4,338 (−18%). The median is unchanged by the cap: half its traces finish under 2,604.
- **Not only finishing.** At 8,192 the champion is right on 78 of the 98 questions both models finish, against 71 for base, and 8 of its 12 gains are questions base also finishes. Committing between two finalists (L22) and closing at a stated answer (L20) appear to change which answer is kept, not just when the thinking ends. This is one paired run, so the split is indicative.
- **Accuracy when finished falls with the budget for both models** (base 76.8 → 71.3, champion 84.1 → 76.6). The questions that need more than 3,072 tokens are harder: of the 45 base traces rescued by the longer budget, 29 (64%) are right.
- **What this means for the method:** at a 3,072 cap, an edit's selection gain is a mix of efficiency and correctness. The 8,192 check is the cheapest way to tell the two apart, so every new champion gets one (D61).

## Generalisation: GSM8K (D62)
GSM8K is free-form arithmetic: the answer is a number, not a letter, and the edits never saw such questions.

- **At an 8,192-token budget the champion is neither better nor worse:** 93.6 → 92.8 (−0.8 pp, z −0.8). The model is close to its ceiling here, so there is little to gain.
- **At tight budgets the efficiency gain transfers:** 40.4 → 58.4 at 512 tokens, 64.4 → 74.4 at 1,024 and 84.0 → 89.6 at 2,048. Median thinking-plus-answer length falls from 638 to 404 tokens (−37%).
- **The short-answer unit generalises in form:** the visible answer drops from ~518 to ~53 characters and becomes "The answer is N". That is harmless when the prompt asks for that format. IFEval will show whether it hurts when the prompt asks for something else.
- **Small cost:** 5 cuts at 8,192 vs 2 for base, i.e. a few long traces get longer instead of shorter. The two new cuts cost 2 of the 4 losses.

```mermaid
xychart-beta
  title "GSM8K accuracy vs thinking budget (250 questions)"
  x-axis "cap (tokens)" [512, 1024, 1536, 2048, 3072, 4096, 8192]
  y-axis "accuracy %" 0 --> 100
  line [40.4, 64.4, 77.6, 84.0, 88.8, 91.6, 93.6]
  line [58.4, 74.4, 83.6, 89.6, 90.8, 91.2, 92.8]
```
*Lower line at the left = base; upper = champion.*

## Generalisation: IFEval (D62)
IFEval checks whether the response obeys formatting instructions such as "no commas", "all lowercase", "at least 300 words" or "wrap in JSON". Instruction following is the model's stated purpose, and it is the obvious place for an answer-format edit to do harm.

- **No harm.** On the 443 prompts both models finish, they pass the same number (425 vs 426 strict). Per-category results are equal within ±1. The L23 short-answer unit does not fire on open-ended writing: responses stay full length, and "The answer is" does not leak into them.
- **Small net gain, from finishing more often:** 81.9 → 84.8 prompt-strict (+3.0 pp, z 2.07, borderline). Base cuts 14.4% of prompts at 8,192 and the champion 11.3%. Both score about 95.7% on the prompts they finish, which matches the model card's 96.66 measured with no output limit.
- **Much less thinking saved than on reasoning tasks.** Median tokens fall only from 3,078 to 2,943. The wrap-up and finalist units were selected on multiple-choice reasoning, and on open-ended generation they mostly stay quiet.

```mermaid
xychart-beta
  title "IFEval prompt-level strict vs thinking budget (541 prompts)"
  x-axis "cap (tokens)" [1024, 2048, 3072, 4096, 6144, 8192]
  y-axis "accuracy %" 0 --> 100
  line [9.2, 29.8, 47.7, 61.4, 73.8, 81.9]
  line [9.8, 30.7, 52.1, 63.0, 75.4, 84.8]
```
*Base and champion nearly overlap; the champion is slightly above at every budget.*

**Methodological note:** the official IFEval checker is not deterministic, because of random letter fallbacks and unseeded langdetect. Repeated gradings moved our paired z between 1.96 and 2.07. We seed both per prompt. Anyone comparing IFEval deltas of 1–2 pp should do the same.

## Generalisation: MedQA (D62)
MedQA (USMLE, 4 options) is a domain the edits never saw, in the same answer format as MMLU-Pro.

- **Same accuracy at 8,192 tokens: 55.9 vs 55.9** (+21/−21).
- **Clearly better under the selection budget:** +6.6 pp at 3,072 (z 3.2), and ahead at every cap up to 6,144. Median thinking falls from 4,027 to 3,164 tokens (−21%).
- **Unlike MMLU-Pro, no gain on questions both models finish** (127 vs 131 of 185). The edit's "finish sooner" behaviour transfers. The "conclude better" behaviour seen on MMLU-Pro at 8,192 does not show up in medicine.

```mermaid
xychart-beta
  title "MedQA accuracy vs thinking budget (256 questions)"
  x-axis "cap (tokens)" [1024, 2048, 3072, 4096, 5120, 6144, 8192]
  y-axis "accuracy %" 0 --> 70
  line [5.9, 21.5, 32.0, 39.5, 42.6, 46.5, 55.9]
  line [10.9, 27.7, 38.7, 44.9, 48.4, 53.5, 55.9]
```
*Lower line = base; upper = champion. They meet at 8,192.*

## Generalisation: MATH-500 and overall picture (D62/D63)
**MATH-500.** The base model gets every problem it finishes right (171/171); every miss is a cut, mostly level 4–5. The champion scores 87.0 vs 85.5 (+1.5, z 0.8). Its one "wrong" answer is a grader parse failure on a correct matrix. Median tokens are unchanged (1,064 vs 1,041). **The edits do not shorten MATH-500 reasoning.**

**Overall picture across five benchmarks:**

```mermaid
xychart-beta
  title "Champion minus base, percentage points (8,192 budget vs selection budget 3,072)"
  x-axis ["MMLU-Pro", "GSM8K", "IFEval", "MedQA", "MATH-500"]
  y-axis "Δ pp" -5 --> 15
  bar [7.8, -0.8, 3.0, 0.0, 1.5]
  bar [11.7, 2.0, 4.4, 6.6, 1.5]
```
*First bar per benchmark = Δ at 8,192 tokens; second = Δ at 3,072 tokens.*

| | answer-format instruction in prompt | median-token change | 3,072 Δ |
|---|---|---|---|
| MMLU-Pro | "The answer is (X)" | −18% (mean) | +11.7 |
| MedQA | "The answer is (X)" | −21% | +6.6 |
| GSM8K | "The answer is N" | −37% | +2.0 (+18 at 512) |
| IFEval | none (free-form instructions) | −4% | +4.4 |
| MATH-500 | `\boxed{}` | −2% | +1.5 |

**H62a (confirmed, 2026-11-11):** the units fire on the "The answer is …" instruction context, not on reasoning in general.
- Test: the same 250 GSM8K questions and seeds, with the instruction changed to `\boxed{}`.
- Result: the champion's thinking was exactly as long as the base model's (median 1,061 vs 1,061 characters), its visible answer stayed full length, and accuracy was unchanged at every budget.
- The champion is a format-conditional efficiency patch, not a general reasoning improvement. That is still useful for fixed-format local agents.
- The "median-token change" column counts thinking and the visible answer together. Thinking-only savings are −20% (GSM8K) and −15% (MedQA); the rest comes from the one-line answer.

```mermaid
xychart-beta
  title "GSM8K accuracy by budget: answer instruction x model"
  x-axis "budget (tokens)" [256, 512, 768, 1024, 1536, 2048, 3072, 4096, 8192]
  y-axis "accuracy (%)" 0 --> 100
  line [9.2, 40.8, 55.6, 64.4, 77.6, 84.0, 88.8, 91.6, 93.6]
  line [32.0, 58.8, 70.0, 74.4, 83.6, 89.6, 90.8, 91.2, 92.8]
  line [14.8, 49.6, 62.8, 70.0, 81.2, 85.6, 88.0, 89.6, 92.0]
  line [13.6, 49.6, 66.0, 73.2, 80.8, 84.4, 88.8, 89.2, 91.2]
```
*Lines in order: base with "The answer is N"; champion with "The answer is N"; base with `\boxed{}`; champion with `\boxed{}`. With `\boxed{}` the two models' lines coincide.*

| GSM8K, both-finish medians | thinking chars | visible answer chars |
|---|---|---|
| "The answer is N" (244) | 1,592 → 1,276 (−20%) | 482 → 18 |
| `\boxed{}` (238) | 1,061 → 1,061 (0%) | 453 → 455 |

Side finding: the "The answer is N" instruction alone makes the *base* model think about 50% longer than `\boxed{}` on GSM8K. Part of the champion's gain repairs a cost that this prompt format imposes.

## Generation 13: where the reasoning fails (D74)

Two editors (Opus 5.5 fork, Fable 5.2) independently examined the parent's thinking traces at 8,192 tokens.

- **Step slips are rare and do not explain failure.** `ed_f` auto-checked 2,021 "a op b = c" statements in 288 traces: ~5 real consequential slips (0.25%), the same deviation rate in right (4.6%) and cut (3.9%) traces. `claude`: ~7 of 1,134, most already re-checked by the model. Numbers copied from the question have median probability 1.00. Negation questions (NOT/EXCEPT/LEAST) are 2.2% of the practice set.
- **Failure type depends on the subject.** Quantitative subjects (business, chemistry, physics, math, engineering): 75 right / 5 finished-wrong / 27 cut. Others: 87 / 72 / 22. Quantitative cuts are often a computed value that matches no option exactly (73.15 vs gold 73.40), after which the model re-interprets the problem until the cap.
- **First wrong steps (hand-read, 18 samples across both editors):** about half are guesses between plausible finalists without the knowledge to decide; the rest are confident false beliefs, an unchecked decisive cue in the stem, or a misapplied formula/model. None is an arithmetic, copying or negation slip.
- **The model knows a corrupted step is wrong but barely acts on it.** Corrupted arithmetic results get logprob −19 to −24 vs ~0 for the true one, yet P(next paragraph opens with a re-check word) rises only +.04 to +.13. The signal builds gradually from about L14 to L24.
- **The error signal is self-consistency, not truth.** A corrupt−clean direction separates held-out pairs (pair-wise 0.83–0.90; step-wise AUC 0.63–0.79). But substituting the gold answer for the model's own wrong pick looks more error-like in 25/25 cases, and re-checks after wrong picks re-derive the same belief. Strengthening the signal (two independent L23 gated units) raised re-check frequency by up to 55% in generation without changing accuracy (selection: −0.39 and −0.78, both within noise); the broader variant cost finished answers by pushing them past the cap.

## Generation 14: the stem check is a symptom (D76)

- Wrong samples on verbal questions read and use the decisive cue in the stem; attention from option-judging positions to the stem is the same in right and wrong samples of the same question.
- Causal insertion: quoting the cue into a wrong sample moves the conclusion in 2–5 of 30 cases; inserting the missing implication moves it in 10–14 of 30. What separates right from wrong is the inference or the knowledge behind it, not reading the question.
- Edits to the reading path (a 1.5× L22 head; rank-one query terms on six L22 heads) change answers like a reseed (~25 flips) and leave accuracy unchanged (−0.78, +1.56; both within noise).

## Layer looping without training (D78–D79)

- Re-running a span of the champion's own layers (shared weights, residual writes of the extra pass scaled by a constant β) never helps in thinking mode. On 48 held-out questions at 8,192 tokens: layers 10–13 at β 0.5: −6 points; 4–11 at β 0.5: −17; 4–11 at β 1.0: −27.
- The model stays coherent but hesitates: "Wait" rises from 3.6 to as many as 10.8 per answer, thinking is 12–48% longer, and more answers hit the token cap. On questions that both finish, accuracy is close to level.
- A direct-answer screen (one letter after the prompt) showed every damped loop within noise, and L04-11 β1.0 even raised log P(gold). That signal did not carry over to thinking mode.

## The champion on outside benchmarks (D77)

- Thinking mode at 8,192 tokens, paired with base: AIME25 +10.0 (26.7 → 36.7, +3/−0), GPQA-Diamond +4.5 (36.9 → 41.4, +20/−11), IFBench prompt-strict −2.0 (45.0 → 43.0, +26/−32). No single result reaches z 2.
- Evolved only on MMLU-Pro, the champion's gain carries over to two unseen reasoning benchmarks, and on both it comes the same way: more answers finish inside the token limit (GPQA: base alone cut on 26 questions, the champion alone on 11). Among answers both models finish, GPQA accuracy is about level (66 vs 63 of 82).
- Instruction following (IFBench) is unchanged: the edits made the model reason more efficiently, not follow formats better.

## Multi-hop lookup without written reasoning (D80–D81)

- LFM3-1.7B answers a one-step lookup from in-context facts ("X's mentor is Y") in a single forward pass about half the time (45% at 1 hop, 10 options), but not a two-step one: at 2 hops it names the first-hop person half the time and is right at chance (10%), and confidently so (log P(gold) −3.14, worse than uniform). In this setting it does one lookup per pass.
- The champion's edits change none of this; they act only in thinking mode.
- Repeating the middle layers once (layers 6–17 or 8–15 run twice) lowers the pull toward the first-hop person on every chain length. Only a little of that probability reaches the right answer: on 160 fresh 2-hop questions accuracy goes 9.4% → 13.1% (+10/−4, z 1.61, not significant) and P(gold) 0.10 → 0.12, while P(first-hop person) drops 0.36 → 0.24. The +10–15 points first seen on 40 questions were inflated by picking that subset after looking. Longer chains get no gain, and repeating early (4–11) or late (12–19) layers hurts. Looping a copy of the middle layers weakens the wrong one-hop answer more than it composes a second hop; the effect the Inkling post credits looping with (trained with the loop) does not appear from copying layers alone.

## Generation 15: where thinking-mode reasoning fails (D84)

Editor findings, measured on the champion (gen 8):

- **Knights and Knaves: the model does not stop once it has the answer.** Every finished trace writes the exact final answer as a draft inside its thinking (72/72, all right), then rewrites it about 3.4 more times (about 600 tokens). After the first draft, P(`</think>`) is below 1e-4. The cost behind cut answers sits mostly earlier: most cut traces never reach a draft at all, because the case search runs out of tokens.
- **Lookup chains: the model miscounts the hops.**
  - Looking up each single fact is almost never wrong (0.27% of 19,699 claims).
  - The count of repeated "the mentor of" is exact up to 3 hops. At 4 hops it says "three" (P .74), and from 5 hops on it says "four". Finished-wrong 4-hop answers are the 3rd mentor (9/9).
  - The count comes from a layer-14 code (mainly head 0), built from attention on the repeated phrase. At 5–6 hops the hidden state cannot be told apart from 4.
  - When restating the chain, the model stops copying one repeat early (P .44 at 5 hops, .70 at 6).
- **Hidden-set selection (168 puzzles, 8,192 tokens):**
  - **A gated `</think>` unit after the final draft, plus a "four, not three" unit (`ed_f`):** +5.95 (z 1.55, +26/−16).
    - 4-hop chains: 17 → 23 of 24.
    - Knights and Knaves with 6 people: 8 → 12.
    - At 4,096 tokens: +10.1 (z 3.86).
    - It is the strongest token-efficiency gain seen so far: about 550 fewer tokens on puzzles both answer right, and 5,462 → 5,125 mean tokens overall.
  - **A gated "keep copying" unit (`claude`):** −1.79 (z −0.51). 4-hop chains: +2 net.
- **6-hop chains get worse under both edits.** Correct answers fall from 6 to 3 (`ed_f`) and from 6 to 2 (`claude`), and cut answers rise from 4 to 9 and from 4 to 13. Pushing copying or counting past 4 without a real count of 5–6 leads into runaway restating.
- **Parent quirk, explained: it is a flaw in the puzzle generator.** The parent answers the 4th mentor at every chain length of 4 or more hops (5 hops: 16/24; 6 hops: 13/24). The generator draws each person's mentor at random, so chains can revisit a person: 2 of 24 at 4 hops, 6 of 24 at 5, and 12 of 24 at 6. In 6 of the 6-hop chains the gold answer is also the 4th mentor, so all 6 of the parent's "correct" 6-hop answers come from that overlap. On real 5–6-hop counting the parent scores 0. Part of what looked like the edits "losing" 6-hop chains is the loss of these lucky answers.

- **Corrected result (D88).** With the 20 looping chains redrawn, the gated `</think>` plus "four, not three" edit scores +7.74 (z 2.16), passes both guards (GSM8K +0.40; MMLU-Pro −1.95) and is the gen 15 champion. The "keep copying" edit scores exactly 0. On cycle-free 5- and 6-hop chains every model tested is near 0. The count past 4 is the open problem for lookup chains.

- **Gen 16 selection (168 hidden rs16, 8,192 tokens).** The `claude` candidate `claude_g16_count5_6_copy_L23` (count-5/6 units + copy-continuation unit, all in L23 feed-forward, no loop) scores **+8.93 over the gen-15 champion (z +2.37)**, +28/−13. All of the gain is on lookup chains (nhop4 87.5%, nhop5 37.5%, some nhop6 8.3%) and appears only with the full token budget (diff 0 at cap 4,096) — longer, more complete restatement, not a shortcut. Guards pending.
- **Behavioural side-effects probe (idea 4): narrow L23 reasoning edits barely spill over.** base vs gen8 vs gen15 champions, 175 non-thinking prompts.
  - **Unchanged:** favourite number (7 at 73%, mean 12.8 — identical across all three), favourite animal (dog ~80–83%), one-word feeling, self-description, wishes, world-advice (all within ~1 word of base), and the last-digit bias of "random" numbers (chi-square ~50–56 for all three, i.e. all equally non-uniform).
  - **Two mild shifts, both toward more verbose / more committal:** (1) *confidence* — base almost always declines to give a number (mean 0.2, ~14 words); the edited models give a numeric "95%" 13% of the time and roughly double their length (~25 words). (2) *favourite colour* — "blue" rises 55% → 75% and length ~doubles (12 → 22 words).
  - **gen8 ≈ gen15 on every category:** the small drift saturates by gen8; the extra reasoning edits in gen15 add no further behavioural change.
  - **Reading:** hand-made, gradient-free reasoning edits produce small and mostly-null behavioural spillover — a slight "say more, commit to an answer" drift on open-ended prompts, not a trait/personality shift. Consistent with the brief's prediction that no-gradient edits don't broadly transfer behaviour.

- **Gen 16 champion crowned: `gen016_claude_claude_g16_count5_6_copy_L23`.** The three gated L23 MLP units (say "five"/"six" at 5/6-hop chains + keep-copying "the mentor of" to true length) give +8.93 on the 168 hidden rs16 items (z +2.37). Crucially, both capability guards *improve* rather than regress: GSM8K-boxed +0.80 and MMLU-Pro +1.56 — the edit buys lookup-chain reasoning without paying elsewhere. The gain is lookup-chain-specific (nhop5 0→5 of the editor holdout; nhop4 87.5%) and needs the full token budget. Known cost: runaway restatement at 6 hops pushes the cut-at-cap share up (28.6→41.3% on holdout), so nhop6 is still ~0 — **counting/stopping at exactly 6 hops is the open problem carried into gen 17.**
