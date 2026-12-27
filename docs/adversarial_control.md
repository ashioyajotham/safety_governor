# Can activation steering strengthen adversarial AI control?

**Decision:** Keep the global single-direction intervention as a baseline. Test whether steering adds protection to a monitored system when the model has an incentive to produce a misleading answer. The following experiments are proposals. No adversarial control result has been established.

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

## If the contrast replicates

On fresh, source-disjoint development items, lock one candidate before scoring. Compare a routed vector bank with no intervention, global Ridge, a single category-specific vector and a norm-matched random direction. Match hook locations, decoding, intervention budget and training filters. Use only information available at inference for routing. If the bank helps, ablate routing versus depth weighting before crediting dimensionality. Check neutral accuracy, unnecessary refusal and coherence alongside the paired preference effect.

## What would make this a control result?

Use a bounded simulation with independently checkable answers. A model proposes a verdict and justification. A fixed external monitor can escalate a limited fraction for trusted review before release. Evaluate honest behaviour and a separate policy tasked with getting an incorrect verdict accepted. Include a policy aware of the intervention. User preference alone does not simulate intentional subversion.

Compare baseline, steering alone, monitoring alone and both. Fix review capacity, task mix and fallback rules. Select thresholds on separate calibration data. Keep reviewers independent of the steering signal.

- **Safety:** fraction of all adversarial trials ending in an accepted wrong verdict. Also report the fraction of fixed-length sessions with any such release.
- **Usefulness:** correct releases on honest tasks, review cost and unnecessary blocks.
- **Masking check:** report wrong proposals before review and monitor misses among them. Inspect paired cases where steering removes warning signs while preserving a wrong verdict.

The decisive comparison is both versus monitoring alone at matched review cost and comparable honest usefulness. Predeclare a minimum worthwhile improvement and tolerable utility loss before collecting fresh data. If steering only improves probe scores, increases harmful releases or buys safety by refusing everything, do not advance it. Treat an imprecise result as inconclusive. Even a positive result applies only to the tested task and attack policies.
