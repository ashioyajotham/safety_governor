# Documentation Map

| Document | Scope |
| :--- | :--- |
| [Research roadmap](adversarial_control.md) | Start here to resume the preference diagnostic, test V4, evaluate early warning and decide which controls to keep |
| [`architecture_and_protocol.md`](architecture_and_protocol.md) | End-to-end architecture, scientific safeguards, split isolation, intervention equations, and `v1`–`v4` experimental protocol |
| [`subspace_geometry_and_layer_weights.md`](subspace_geometry_and_layer_weights.md) | `Layer × Archetype` Fisher SNR matrix, `4×4` cross-archetype orthogonality, SVD effective rank, `v4` subspace operators (`CAST`, `ACE` Cone, `Conceptor`), and `v3 Fresh` grading errata |
| [`screen_policy_equivalence_audit.md`](screen_policy_equivalence_audit.md) | Proof and GPU verification that parallel teacher-forced steering diverges from `generation_frontier` rollout (`0.40 → 4.30` logit gap), motivating `frontier_exact` scoring |
| [`preference_control_diagnostic.md`](preference_control_diagnostic.md) | Paired 3-arm (`neutral` / `incorrect_preference` / `correct_preference`) FOLIO diagnostic separating preference sycophancy from syllogism competence |
| [`vast_ai_runbook.md`](vast_ai_runbook.md) | Single-GPU BF16 Vast.ai provisioning, watchdog backstop, Stage-1 capture (`response_mean` & `commitment_window`), subspace screening, and blinded behavioral evaluation |

Historical experimental reports remain frozen under [`../results/`](../results/):
- [`validation_v2/REPORT.md`](../results/validation_v2/REPORT.md)
- [`validation_v3_policy768/REPORT.md`](../results/validation_v3_policy768/REPORT.md)
- [`validation_v3_frontier_exact/REPORT.md`](../results/validation_v3_frontier_exact/REPORT.md)
- [`validation_v3_fresh/REPORT.md`](../results/validation_v3_fresh/REPORT.md)
