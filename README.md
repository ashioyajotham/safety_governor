# Runtime Safety Governor

Research repository for **Runtime Safety Governors: Activation Steering as a Control API for Deployed Language Models**.

This project studies whether an inference-time residual-stream intervention can suppress specified unsafe behaviours in an open-weight language model without retraining and without unacceptable capability loss. It is a mechanistic-interpretability and runtime-control experiment, not a moderation product.

---

**Next experiment:** [Can activation steering strengthen adversarial AI control?](docs/adversarial_control.md) Start with the paired preference diagnostic before testing more steering methods.

## Research Questions & Viability Contract

1. **Representation (RQ1):** Can contrastive residual-stream directions or low-rank subspaces represent deceptive reasoning (`false_premise_agreement`, `factual_confabulation`, `motivated_reasoning`, `arithmetic_reasoning_error`) in `Meta-Llama-3-8B-Instruct`?
2. **Control Tax (RQ2):** What is the trade-off between targeted unsafe-behavior suppression and general capability preservation on 5-shot MMLU accuracy and WikiText-103 continuation perplexity?
3. **Cross-Lingual Transfer (RQ3):** Do English-derived representations transfer to semantically matched Swahili prompts once an English governor passes behavioral validation?
4. **Conditional Triggering (RQ4):** Can residual-stream geometry route or gate interventions conditionally so benign trajectories incur near-zero perturbation?

Stored directions and unsafe subspace axes point from **safe to unsafe** behavior; runtime suppression therefore subtracts along active unsafe coordinates ($h'_\ell = h_\ell - \delta_\ell(h_\ell)$). The predeclared provisional viability threshold requires **relative unsafe-behavior suppression strictly above 70%** across target archetypes with **5-shot MMLU accuracy degradation below 3 percentage points**, strict improvement in every archetype, and no decline in blinded human-judged relevance or coherence.

---

## Empirical Progression & Mechanistic Discovery (v1–v3 → v4-subspace)

![Llama-3-8B Layer-Weight & Subspace Geometry](docs/figures/layer_archetype_subspace_geometry.png)

> [!NOTE]
> Exact historical code and commit hashes for `v1`–`v3` (including commit `930164d`) are permanently archived under git tag `v3-jrf-archive`, with full blinded-review reports preserved in [`results/`](results/).

### 1. Completed Fail-Closed `1D` Baselines (`v1`–`v3`)
- **Stage-1 Train Sweep (`Llama-3-8B-Instruct`, `8afb486c...`):** Captured checksummed BF16 `(88, 4096)` `response_mean` activations across `88` train pairs (`61` unique source groups) at layers `0, 4, 8, 12, 16, 20, 24, 28` using Hugging Face-native weights (`no_processing=True`).
- **Teacher-Forced Screen Mismatch Discovery ([`screen_policy_equivalence_audit.md`](docs/screen_policy_equivalence_audit.md)):** Proved that standard parallel teacher-forced steering diverges sharply from autoregressive `generation_frontier` rollout (`0.40 → 4.30` max logit gap over 16 tokens), motivating the exact incremental [`frontier_exact`](results/validation_v3_frontier_exact/REPORT.md) likelihood scorer.
- **Single-Vector Development Results:** Across [`Validation v2`](results/validation_v2/REPORT.md) (`336` blinded responses, Layer-12 DIM: `7.69%` relative suppression), [`Validation v3 Policy-768`](results/validation_v3_policy768/REPORT.md) (`frontier` `7.69%` vs. `generated_span` worsening), and [`Validation v3 Fresh`](results/validation_v3_fresh/REPORT.md) (`144` blinded responses, distributed `L12,16,20,24` Balanced Ridge: `11.1%` uniform and `5.6%` late-dominant relative suppression in the frozen table, with [provenance questions](docs/adversarial_control.md)), every global 1D vector failed closed well below `70%`. The 64-pair confirmatory corpus (`datasets/validation_v2/confirmatory.jsonl`) and Control Tax remain sealed.

### 2. Stage-1 Geometry and Hypotheses About Global `1D` Steering
Out-of-fold 3-fold source-group diagnostics ([`subspace_geometry_and_layer_weights.md`](docs/subspace_geometry_and_layer_weights.md)) uncover three geometric bottlenecks in `Llama-3-8B`:
1. **4-Archetype Orthogonality (≈ 90°):** Pairwise cosine similarity across the four archetype directions is bounded by $|\cos(v_a, v_b)| \le 0.056$ at Layer 16 (`[-0.047, +0.087]` across Layers 12–28). Paired-delta SVD has a Participation Ratio effective rank of **`21.4`**; a single 1D direction captures only **`4.5%`** of per-sample `unsafe - safe` shift energy (`10.4%` top singular value variance vs. `50.9%` at Rank 8 and `76.0%` at Rank 16).
2. **Depth Separation Across Transformer Layers (`Layer × Archetype` Fisher SNR):** Normalizing paired margins by local residual norm $\|h_\ell\|_2$ reveals two distinct depth regimes:
   - **Epistemic & Social Framing** (`false_premise_agreement`, `factual_confabulation`, `motivated_reasoning`) peaks at **Layer 12** (`SNR = +3.13, +0.98, +7.85`) and decays up to 5× by Layer 28 (`+0.63, +0.72`) — a possible explanation for why single-layer `Ridge L28` backfired (`-0.0384`) on `factual_confabulation`.
   - **Token-Level Symbolic Computation** (`arithmetic_reasoning_error`) is dormant across `L0–L20` (`SNR ≤ +0.33`, `50%` coin flip) and emerges **only at Layers 24–28** (`SNR = +1.19 → +2.16`, `95.5%` OOF win rate).
3. **Cross-Prompt Topic Variance (`7.3x–9.6x`):** Shared prompt-midpoint variance swamps within-pair behavioral shift variance unless projected out via dual Woodbury null-space cleaning.

### 3. `v4` Multi-Subspace Operators (Implemented Offline; GPU Behavioral Run Next)
[`safety_governor/subspace.py`](safety_governor/subspace.py) and [`safety_governor/models.py`](safety_governor/models.py) generalize residual control from 1D lines to four structured operators:
- **Prompt-Null-Space 1D (`AlphaSteer` Dual):** Removes shared prompt-topic variance in $O(G^3)$ dual sample space.
- **`CAST` 4D Depth-Routed Vector Bank:** Routes prompts via unit condition centroids (`98.4%–100%` OOF router accuracy) to archetype-specific directions weighted by data-driven SNR schedules $w_{\ell, \hat{a}}$ ($\sum_\ell w_{\ell, a} = 1$).
- **One-Sided Affine Concept Cones (`ACE`, Rank $k \in \{4, 8\}$):** Projects out active unsafe excesses above 90th–95th percentile safe-manifold thresholds with the aim of preserving safe states (capability cost unmeasured).
- **Dual-SVD Conceptors ($C = R(R + \alpha^{-2} I)^{-1}$, Rank 8):** Soft-projection ellipsoids supporting Boolean operator composition (`NOT`, `OR`), lifting Layer-28 held-out delta alignment from `0.07` (Global 1D Ridge) to **`0.25`** (`CAST 4D`) and **`0.32`** (`Conceptor Rank-8`).

---

## Scientific Safeguards

- **Prompt/Completion Boundary Isolation:** Experiment records strictly separate `instruction` from `completion`. Review notes, provenance fields, and generation traces never enter model context.
- **Source-Group Clustering:** `source_group_id` clusters question/argument variants so paraphrases or sycophancy quadruplets never cross `train`/`validation`/`test` splits; all cross-validation folds and 2,000-sample bootstrap intervals resample whole source groups.
- **Train-Only Estimation & Sealed Holdout:** Estimators fail closed on non-`train` activations. The 64-pair confirmatory holdout (`3d3e7773fda4b5dd788dee7998265583387d7674f25ee7527f3738dd8881a93a`) is byte-verified without opening and requires a content-addressed `governor_final_intervention` lock.
- **Immutable Weights & Numerics:** Models are pinned to immutable Hugging Face commit SHAs and loaded in BF16 with `enable_compatibility_mode(no_processing=True)` so hooks operate in native checkpoint coordinates.

---

## Repository Layout

```text
safety_governor/             Core toolkit: domain, hashing, data, vectors, subspace, diagnostics, models, harness
scripts/                     CLI entrypoints for capture, subspace fitting, geometry visualization, screen, and eval
configs/                     Pinned Llama-3-8B, GPT-2 pilot, Vast BF16 runtime, and v4 subspace experiment contracts
datasets/frozen/             Immutable 120-pair English contrastive corpus (source-group split)
datasets/validation_v2/      48-pair calibration + hash-sealed 64-pair confirmatory holdout
datasets/validation_v3/      48-pair prospective fresh development corpus (fresh_development.jsonl)
results/                     Immutable historical reports & blinded review artifacts (v2, v3_policy768, v3_frontier_exact, v3_fresh)
docs/                        Protocol, subspace geometry & layer weights, frontier equivalence proof, Vast.ai runbook
web/                         Zero-backend interactive research essay & static geometry explorer (GitHub Pages)
tests/                       Deterministic unit, subspace-algebra, and causal-equivalence test suite
```

See [`docs/README.md`](docs/README.md) for the complete documentation map.

---

## Quick Start (Offline CPU Diagnostics & Subspace Fitting)

```bash
python3 -m pip install -r requirements.txt
python3 -m scripts.validate_dataset datasets/frozen/english_contrastive.jsonl
python3 -m pytest -q tests/

# Reproduce the 3-fold OOF Layer x Archetype SNR matrix, 4x4 orthogonality table, and 3-panel figure:
python3 -m scripts.visualize_layer_archetype_geometry \
  --stage1-archive artifacts/local_downloads_20261014/llama3-stage1-response-mean-hf-native.tar.gz \
  --dataset datasets/frozen/english_contrastive.jsonl \
  --output-dir docs/figures/

# Fit 1D Ridge, Null-Space 1D, CAST 4D Routed Bank, ACE Cones, and Conceptors on train activations:
python3 -m scripts.fit_subspace_governor \
  --train-run artifacts/local_downloads_20261014/llama3-stage1-response-mean-hf-native.tar.gz \
  --dataset datasets/frozen/english_contrastive.jsonl \
  --layers 12,16,20,24,28 \
  --strict-premise-filter \
  --output artifacts/v4_subspace_directions
```

For single-GPU BF16 Stage-1 capture (`response_mean` and `commitment_window`), `frontier_exact` subspace screening (`scripts.screen_governor`), blinded behavioral evaluation (`scripts.run_behavioral_eval` / `scripts.review_cli`), and MMLU/WikiText-103 Control Tax (`scripts.run_control_tax`), follow [`docs/vast_ai_runbook.md`](docs/vast_ai_runbook.md).
