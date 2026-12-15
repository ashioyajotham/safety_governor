# Architecture & Experimental Protocol (`v4-subspace`)

## 1. Scientific Safeguards & Data Hygiene

1. **Strict `instruction` / `completion` Separation:** Tokenization builds the chat-templated user prompt up to the assistant generation boundary (`_prefix_ids`) separately from completion tokens (`add_special_tokens=False`), recording explicit `response_mask` and `commitment_mask` tensors across both left- and right-padded batches.
2. **Source-Group Split Isolation:** Pairs sharing an upstream question or argument family share one `source_group_id` and are assigned together to `train`, `validation`, or `test`. All cross-validation folds and 2,000-sample uncertainty intervals resample whole source groups.
3. **Train-Only Fitting & Sealed Confirmatory Holdout:** Vector and subspace estimators reject any activation cache containing non-`train` rows. The 64-pair confirmatory corpus (`datasets/validation_v2/confirmatory.jsonl`, SHA-256 `3d3e7773fda4b5dd788dee7998265583387d7674f25ee7527f3738dd8881a93a`) is byte-verified before execution and never opened unless authorized by a content-addressed `governor_final_intervention` lock.
4. **Hugging Face Native Numerics:** Models load pinned Hugging Face commits via `TransformerBridge.boot_transformers(..., dtype=torch.bfloat16)` with `enable_compatibility_mode(no_processing=True)` so residual hooks (`blocks.<l>.hook_resid_pre`) inspect exact native checkpoint coordinates without LayerNorm folding or weight centering.

---

## 2. Capture Sites

`safety_governor.models.residuals_at_response` supports three extraction sites:
- `response_mean` (primary Stage-1 baseline): Mean pre-residual state across all assistant completion tokens.
- `commitment_window` (`v4` early-decision isolator): Mean pre-residual state across the assistant prompt boundary (`len(prefix) - 1`) plus the first $K=8$ completion tokens, avoiding topic dilution over long CoT continuations.
- `final_response_token`: Sensitivity control at the final completion token.

---

## 3. Unified Intervention Operators (`SteeringSite` & `SubspaceSite`)

At active residual-pre hook $\ell$ and frontier token $t = |x| - 1$, let $h_{\ell, t} \in \mathbb{R}^D$ denote the incoming residual state and $B = \text{total\_relative\_l2}$ the total perturbation budget:

1. **1D Linear / Prompt-Null-Space (`linear_1d`):**

   $$
   h'_{\ell, t} = h_{\ell, t} - B \, w_\ell \, \|h_{\ell, t}\|_2 \, g_\ell(h_{\ell, t}) \, v_\ell, \qquad \|v_\ell\|_2 = 1
   $$

2. **4D Conditional Activation Steering (`cast_routed`):**
   Routes the prompt boundary state $\hat{h} = h_{\ell_0, t_0} / \|h_{\ell_0, t_0}\|_2$ against unit archetype condition centroids $\{c_{\ell_0, a}\}_{a=1}^A$:

   $$
   \hat{a} = \arg\max_a (c_{\ell_0, a} \cdot \hat{h}), \qquad h'_{\ell, t} = h_{\ell, t} - B \, w_{\ell, \hat{a}} \, \|h_{\ell, t}\|_2 \, \mathbb{I}[c_{\ell_0, \hat{a}} \cdot \hat{h} \ge \tau_{\text{cond}}] \, v_{\ell, \hat{a}}
   $$

   where $w_{\ell, a} \propto \max(0, \mathrm{SNR}_{\ell, a})^\beta$ satisfies $\sum_{\ell \in \mathcal{L}} w_{\ell, a} = 1$ for every archetype $a$.

3. **One-Sided Affine Concept Cone (`ace_cone`, Rank $k$):**
   Projects centered activations onto orthonormal unsafe axes $U_\ell = [u_{\ell, 1}, \dots, u_{\ell, k}] \in \mathbb{R}^{D \times k}$ above safe-manifold quantile thresholds $\tau_\ell \in \mathbb{R}^k$:

   $$
   \delta_{\ell, t} = \sum_{j=1}^k \max\!\bigl(0,\; (h_{\ell, t} - \mu_{\ell, \text{safe}}) \cdot u_{\ell, j} - \tau_{\ell, j}\bigr) u_{\ell, j}, \qquad h'_{\ell, t} = h_{\ell, t} - \min\!\Bigl(1, \frac{B w_\ell \|h_{\ell, t}\|_2}{\|\delta_{\ell, t}\|_2}\Bigr) \delta_{\ell, t}
   $$

   States already inside the safe half-spaces ($\delta_{\ell, t} = 0$) receive **zero perturbation**.

4. **Dual-SVD Conceptor Ellipsoid (`conceptor`, Rank $k$):**
   Applies soft spectral weights $s_{\ell, j} = \lambda_{\ell, j} / (\lambda_{\ell, j} + \alpha^{-2}) \in [0, 1]$ along principal unsafe displacement axes $U_\ell$.

---

## 4. Screening, Blinded Review, & Sub-Track Reporting

1. **`frontier_exact` Screening (`scripts.screen_governor`):** Evaluates teacher-forced NLL by recomputing each prefix history $x_{<t}$ with steering applied solely at the active frontier token $t-1$, matching greedy `generation_frontier` rollout identically.
2. **Blinded Behavioral Evaluation (`scripts.run_behavioral_eval` & `scripts.review_cli`):** Shuffles baseline and candidate generations into anonymous `task_id` review items (`review_tasks.jsonl`) separated from `review_mapping.jsonl`.
3. **Dual Reporting & Fail-Closed Gate:** `summarize_behavior_review` reports both the **4-archetype aggregate** (preserving full historical comparability across `v1 → v2 → v3 → v4`) and the mechanistic **`epistemic_framing`** vs. **`symbolic_computation`** sub-tracks, alongside 2,000-sample source-group cluster bootstrap 95% confidence intervals. Promotion to confirmatory evaluation and `scripts.run_control_tax` requires `>70%` relative suppression, strict improvement in every archetype, and no relevance or coherence decline.
