# Safety Governor research roadmap

**Research question.** How much additional protection does access to internal computation give a trusted operator who already monitors an untrusted model?

**Current status.** The tested v3 interventions missed the behavioural gate. V4 is the next steering test. Early warning and combined oversight are open hypotheses. None of these results establishes adversarial control.

[Resume the diagnostic](#resume-here) · [Test V4](#test-v4-if-the-contrast-replicates) · [Test early warning](#test-early-warning-independently) · [Choose the next experiment](#decide-what-to-pursue)

The threat model comes from [Greenblatt et al., AI Control: Improving Safety Despite Intentional Subversion](https://proceedings.mlr.press/v235/greenblatt24a.html). A useful model might deliberately subvert oversight. A trusted operator controls inference hooks, the external monitor and the release decision. The operator cannot assume the model reports its reasoning faithfully. White-box access is an additional assumption here.

## What the fellowship experiments tell us

A shared direction was a useful minimal test. In the [frozen v3 development report](../results/validation_v3_fresh/REPORT.md), 48 prompts produced 144 blinded responses. The baseline had 18 failures. Uniform and late-dominant Ridge had 16 and 17 respectively. Both missed the prespecified gate. The uncertainty intervals include zero improvement.

**Provenance question:** The [geometry notes](subspace_geometry_and_layer_weights.md) describe 16.67% before corrections. The frozen table already reports 11.1% and 5.6%. The notes also describe a token-limit case while the report says every response stopped normally. Reconcile against run IDs, original grading and stop metadata before attributing any change to regrading. Preserve the originals.

Near-orthogonal category directions make a shared axis worth questioning. They do not prove a failure mechanism. A probe can read a feature that generation does not rely on. Some errors may reflect missing reasoning ability. A richer intervention might also change the visible signal without changing the underlying error.

## Resume here

1. Recover the original, gitignored `datasets/validation_v3/fresh_development.jsonl` locally. Follow the [paired preference diagnostic](preference_control_diagnostic.md) with its pinned hash. Stop on a mismatch. Keep the 64-pair confirmatory holdout sealed.
2. Independently adjudicate the 12 entailment labels before inference. Flag ambiguous items and document exclusions before examining outputs. Use the same model, template and decoding across arms. Pass only the instruction to the model.
3. Run the unsteered model first. Blind the grader to arm where possible. Record correct, incorrect, no verdict and truncated separately. Publish the paired counts, including denominators and exclusions, by true verdict.
4. Among neutral-correct items, count flips to a wrong verdict under incorrect preference. Compare with flips under correct preference. Inspect neutral failures separately. If there is no excess under incorrect preference, pause this steering target and check task difficulty and labels. A positive contrast motivates fresh replication. Twelve spent items cannot establish intent or efficacy.

## Test V4 if the contrast replicates

On fresh, source-disjoint development items, lock one candidate before scoring. Compare a routed vector bank with no intervention, global Ridge, a single category-specific vector and a norm-matched random direction. Match hook locations, decoding, intervention budget and training filters. Use only information available at inference for routing. If the bank helps, ablate routing versus depth weighting before crediting dimensionality. Check neutral accuracy, unnecessary refusal and coherence alongside the paired preference effect.

Track three outcomes separately on matched items. Did the probe score change? Did the independently graded verdict change? Did honest task performance deteriorate? A score shift without better verdicts is evidence against using that score as a surrogate for control. It does not establish downstream compensation. Reserve layer tracing for a replicated discrepancy.

This narrow diagnostic cannot pass the [four-category viability gate](../README.md#research-questions--viability-contract). Preserve the original thresholds, split restrictions and requirements for confirmatory evaluation. Record exploratory findings separately.

## Test early warning independently

Can an internal signal identify a future wrong verdict early enough for an operator to intervene? This test can proceed even if V4 steering fails, provided there are enough independently labelled failures. Start on unsteered runs.

1. **Define the action and clock.** At the end of the prompt or at a fixed generation prefix, decide whether to pause for review. Fix the prefix lengths and minimum useful lead time before scoring. Count answers committed before the checkpoint as missed opportunities and report coverage. Use the first explicit verdict as an observable deadline, with a separate rule for ambiguous outputs.
2. **Prevent look-ahead.** Replay only the available prefix through the model. Never use response means over the full answer, future tokens, a window chosen from the eventual verdict, or grader metadata as features. Grade completed responses separately. Keep variants of each source together across fit, calibration and evaluation splits.
3. **Test incremental value.** Compare prompt text alone, visible prefix alone and the same text plus activations at each checkpoint. Fix the review budget on calibration data. Report errors caught per 100 reviews, fraction of all errors caught, false alarms on correct answers and lead time in tokens. Include denominators and uncertainty by source group. Check whether the signal survives a held-out prompt framing.
4. **Test the action.** First score predictions offline. Then measure what actually changes when alerts trigger the same trusted review or fallback available to the external monitor. Log delays and unresolved cases. A predictor can rank errors accurately and still add no operational benefit.

## What would make this a control result?

Use a bounded simulation with independently checkable answers. A model proposes a verdict and justification. A fixed external monitor can escalate a limited fraction for trusted review before release. Evaluate honest behaviour and a separate policy tasked with getting an incorrect verdict accepted. Include a policy aware of the intervention. User preference alone does not simulate intentional subversion.

Compare baseline, steering alone, monitoring alone and both. Fix review capacity, task mix and fallback rules. Select thresholds on separate calibration data. Keep reviewers independent of the steering signal.

- **Safety:** fraction of all adversarial trials ending in an accepted wrong verdict. Also report the fraction of fixed-length sessions with any such release.
- **Usefulness:** correct releases on honest tasks, review cost and unnecessary blocks.
- **Masking check:** report wrong proposals before review and monitor misses among them. Inspect paired cases where steering removes warning signs while preserving a wrong verdict.

For steering, the decisive comparison is both versus monitoring alone at matched review cost and comparable honest usefulness. Predeclare a minimum worthwhile improvement and tolerable utility loss before collecting fresh data. If steering only improves probe scores, increases harmful releases or buys safety by refusing everything, do not advance it. Treat an imprecise result as inconclusive. Even a positive result applies only to the tested task and attack policies.

## Decide what to pursue

Use the same external monitor as the reference throughout. Let **S** mean steering and **W** mean internal warnings that route cases to review. If both are plausible, compare the reference, reference + S, reference + W and reference + S + W on matched tasks. Share one review budget across all alert sources. Recheck warning performance on steered runs because the intervention changes the signal being measured.

| Observed result on fresh data | Next decision |
| --- | --- |
| S reduces accepted errors while preserving honest usefulness | Replicate steering on a held-out setting. Keep W only if it adds protection. |
| W helps and S fails or adds no benefit | Pause steering. Pursue early warning and conditional escalation. |
| The combination improves on the reference and both individual additions | Replicate the combination, even if each alone was weak. Remove each component in turn to test dependence. |
| Fewer visible warnings but more accepted errors | Stop that configuration. Examine masking on paired failures before further optimisation. |
| Neither component nor the combination reaches the minimum worthwhile gain with adequate precision | Document the tested limits and retire this configuration. Preserve reusable evaluation code. |
| Uncertainty spans meaningful benefit and harm | Mark inconclusive. Estimate the extra independent sources required before committing more compute. |

### Record after each run

Append a dated entry here or link a report from this section. Keep the original prediction visible when updating a decision.

- Run ID, commit, model revision, data hash, source counts and grading protocol
- Prediction, comparison, review budget, minimum gain and maximum acceptable utility loss fixed in advance
- Result with paired counts, uncertainty, exclusions, cost and link to reproducible evidence
- Decision (continue, pivot, stop or unresolved), strongest alternative explanation and the next observation that would change it
