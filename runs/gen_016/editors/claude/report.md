# Generation 16, editor claude: report

## Candidate: claude_g16_count5_6_copy_L23 (edit v3)
Every change is in model.layers.23.feed_forward. After bf16 rounding, w1 has 6,144 entries changed, w3 6,142 and w2 8,185. There is no loop.
- **Freed slots.** n2400 and n5821 were near-duplicates of n331, so I folded them into it with w2[:,331] += alpha*gamma*w2[:,j], where alpha*gamma is 1.026*.905 for n2400 and 1.023*.940 for n5821.
- **C5 (n5821).** w1 = 20*(u + 0.3n - 3.106q); w3 = 3q; w2 = (E[" five"] - E[" four"]) * g_final * g_post_ffn. The w2 norm is 4, and 1.77 after the Q8 block clip.
- **C6 (n2400).** w1 = 20*(u + 0.3n - 3.923q); w3 = 12q; w2 = (E[" six"] - E[" five"]) * the same gains. The w2 norm is 1.72 after the clip.
- **K, keep copying (n3214).** This neuron had the quietest w2 column, so I repurposed it. w1 = 20*(dK + rK - 5.687q); w3 = 3q; w2 = (E[" the"] - mean E[134 stop tokens]) * the gains. The w2 norm is 1.81 after the clip.

The vectors in these formulas:
- u is the count direction: mean(h5) + mean(h6) - 2*mean(h4), projected off the within-hop context PCs.
- n is the count-word context direction.
- q is the bias proxy: the mean input projected off the top 100 background PCs.
- dK is the should-continue minus should-stop direction at k = 4/5 " of" tokens inside restatements.
- rK = mean(k >= 4) - mean(k <= 3).

## Mechanism and findings
5- and 6-hop chains fail for two reasons:
1. **The count word saturates at "four".** The residual does separate 4 from 5 from 6 hops, and the stated count causes the walk length: when I forced " five", P(Step 5) was .98.
2. **The model restates the question one repeat short.** Saying "five" alone (v2) was not enough. The model re-reads its own 4-repeat restatement and answers M4 (0 of 24 right). Unit K makes the restatements exact at h5.

## Results
**Holdout, 63 rh16 puzzles, 8,192-token cap, paired against the parent:**
- Accuracy went from 42.9 to 52.4: +9.52 (SE 7.05, z 1.35), with 13 wrong->right and 7 right->wrong.
- Lookup chains (36): +7/-1.

  | Hops | Right, parent -> edited |
  |---|---|
  | 3 | 8 -> 8 |
  | 4 | 7 -> 8 |
  | 5 | 0 -> 5 |
  | 6 | 0 -> 0 |

- Knights and Knaves (27): +6/-6. The units never fire there, so this is resampling.
- Cut share went from 28.6% to 41.3%. Most of the increase is h6 chains, whose cuts went from 1 to 7 through runaway copying.
- Mean tokens went from 5,117 to 5,918. Accuracy within 4,096 tokens stayed at 23.8.

**Dev, 32 rs15 chains, paired:**

| Edit | Change | Wrong->right / right->wrong |
|---|---|---|
| v2 (count units only) | -3.1 | +0/-1 |
| v3 | +6.25 | +3/-1 |
| v4 (stop term) | +3.1 | +3/-2 |
| v5 (graded) | 0.0 | +2/-2 |

**Read checks (held-out rp16 probes):**
- h3 and h4: unchanged.
- h5: P(five) up to 1.0.
- h6: P(six) up to 1.0.
- The units did not fire on any K&K or MMLU token.

**Not measured:** accuracy on the MMLU-Pro and GSM8K guards.

## Risks and next steps
Risks:
- Runaway restatement at h6.
- About 12 stray " the" tokens per 10k tokens.
- About 5% false fires at h4.

Next steps:
- Add a stop at k = h for h6.
- Restrict K to " of" tokens.
- Calibrate a graded output strength with a read pass.
- Check the guards.

## Passes
I used 10 of 10: 4 read and 6 generate.
