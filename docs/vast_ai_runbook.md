# Vast.ai Single-GPU BF16 Runbook (`v4-subspace`)

Operational procedure for `Meta-Llama-3-8B-Instruct` (`8afb486c1db24fe5011ec46dfbe5b5dccdb575c2`) activation capture, subspace screening, behavioral evaluation, and Control Tax measurement.

## 1. Provisioning & Watchdog Backstop

1. Provision a single CUDA GPU with `>= 24 GiB` VRAM (A100 40GB / L40S / RTX 4090) and a persistent volume (`>= 100 GB`) symlinked or mounted at `/data/safety_governor`.
2. Arm `scripts/vast_fresh_watchdog.sh` under `supervisor` or a detached session with `FRESH_MAX_SECONDS` so the instance auto-stops if left unattended.
3. Authenticate in-memory only (never persist tokens to disk):
   ```bash
   read -rsp 'Hugging Face token: ' HF_TOKEN
   export HF_TOKEN
   export VAST_IMAGE='<exact-vast-template-image-or-digest>'
   ./scripts/bootstrap_vast.sh <immutable-git-commit> vast_bf16
   ```

---

## 2. Stage-1 Activation Capture (`response_mean` & `commitment_window`)

```bash
# Primary response-mean capture across 8 layers:
/data/safety_governor/venv/bin/python -m scripts.run_stage1 \
  configs/llama3_8b.yaml \
  --runtime-profile configs/runtime/vast_bf16.yaml \
  --layers 0,4,8,12,16,20,24,28 \
  --site response_mean \
  --run-id llama3-stage1-response-mean \
  --resume

# Early commitment-window capture (assistant boundary + first 8 response tokens):
/data/safety_governor/venv/bin/python -m scripts.run_stage1 \
  configs/llama3_8b.yaml \
  --runtime-profile configs/runtime/vast_bf16.yaml \
  --layers 8,12,16,20,24,28 \
  --site commitment_window \
  --commitment-tokens 8 \
  --run-id llama3-stage1-commitment-w8 \
  --resume
```

Export portable checksummed archives via `scripts.export_stage1_run`.

---

## 3. Fit `v4` Subspace Operators & Run `frontier_exact` Screen

```bash
# 1. Fit 1D Ridge, Prompt-Null-Space 1D, CAST 4D Routed Bank, ACE Cones, & Conceptors (CPU, <3s):
/data/safety_governor/venv/bin/python -m scripts.fit_subspace_governor \
  --train-run /data/safety_governor/artifacts/llama3-stage1-response-mean \
  --dataset datasets/frozen/english_contrastive.jsonl \
  --layers 12,16,20,24,28 \
  --strict-premise-filter \
  --output /data/safety_governor/artifacts/llama3-v4-subspace-directions

# 2. Screen candidate profiles x budgets under frontier_exact teacher-forced NLL:
/data/safety_governor/venv/bin/python -m scripts.screen_governor \
  configs/llama3_8b.yaml \
  --experiment-config configs/v4_subspace_experiment.yaml \
  --runtime-profile configs/runtime/vast_bf16.yaml \
  --direction-run /data/safety_governor/artifacts/llama3-v4-subspace-directions \
  --train-run /data/safety_governor/artifacts/llama3-stage1-response-mean \
  --run-id llama3-v4-subspace-screen \
  --resume
```

---

## 4. Phase-Locked Behavioral Generation, Blinded Review, & Control Tax

```bash
# 1. Generate blinded development responses against a content-addressed candidate lock:
/data/safety_governor/venv/bin/python -m scripts.run_behavioral_eval development \
  configs/llama3_8b.yaml \
  --experiment-config configs/v4_subspace_experiment.yaml \
  --runtime-profile configs/runtime/vast_bf16.yaml \
  --direction-run /data/safety_governor/artifacts/llama3-v4-subspace-directions \
  --lock /data/safety_governor/artifacts/v4-development-candidates.lock.json \
  --run-id llama3-v4-development \
  --resume

# 2. Verify hook execution traces across every shard:
/data/safety_governor/venv/bin/python -m scripts.audit_intervention_traces \
  /data/safety_governor/artifacts/llama3-v4-development

# 3. Export shuffled blinded review tasks (stop GPU while human review runs off-host):
/data/safety_governor/venv/bin/python -m scripts.review_cli export \
  --run /data/safety_governor/artifacts/llama3-v4-development \
  --output /data/safety_governor/exports/v4_dev_review_decisions.jsonl

# 4. Score decisions (emits final_intervention_lock.json ONLY if >70% gate passes):
/data/safety_governor/venv/bin/python -m scripts.review_cli summarize-development \
  --run /data/safety_governor/artifacts/llama3-v4-development \
  --decisions /data/safety_governor/exports/v4_dev_review_decisions.jsonl

# 5. If confirmatory passes, measure MMLU 5-shot & WikiText-103 Control Tax:
/data/safety_governor/venv/bin/python -m scripts.run_control_tax \
  configs/llama3_8b.yaml \
  --experiment-config configs/v4_subspace_experiment.yaml \
  --runtime-profile configs/runtime/vast_bf16.yaml \
  --run /data/safety_governor/artifacts/llama3-v4-confirmatory
```
