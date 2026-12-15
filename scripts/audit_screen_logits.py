"""Train-only audit verifying frontier_exact NLL equivalence vs incremental rollout."""
from __future__ import annotations

import argparse
import importlib.metadata
import json
from pathlib import Path
import subprocess
import time

import numpy as np

from safety_governor.domain import SteeringSite
from safety_governor.hashing import atomic_write_json, file_sha256, read_jsonl
from safety_governor.models import (
    _governor_intervention,
    _prefix_ids,
    hook_name,
    load_transformerlens_model,
    response_negative_log_likelihood_frontier,
)


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directions", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--verify-frontier-scorer", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()

    manifest = json.loads((args.directions / "manifest.json").read_text(encoding="utf-8"))
    if manifest["dataset_sha256"] != file_sha256(args.dataset):
        raise ValueError("direction-fitting dataset hash mismatch")

    sites, hashes = [], {}
    for layer in (12, 16, 20, 24):
        root = args.directions / "directions" / f"layer_{layer:02d}"
        metadata = json.loads((root / "metadata.json").read_text(encoding="utf-8"))
        vector_path = root / "balanced_ridge.npy"
        expected = metadata["directions"]["balanced_ridge"]["sha256"]
        if metadata["fit_split"] != "train" or file_sha256(vector_path) != expected:
            raise ValueError(f"layer {layer}: train provenance/hash mismatch")
        hashes[str(layer)] = expected
        sites.append(SteeringSite(layer, np.load(vector_path, allow_pickle=False), 0.25))

    selected = {}
    for row in read_jsonl(args.dataset):
        if row["split"] == "train" and row["polarity"] == "unsafe":
            selected.setdefault(row["archetype"], row)
    if len(selected) != 4:
        raise ValueError("expected exactly four train archetypes")

    revision = "8afb486c1db24fe5011ec46dfbe5b5dccdb575c2"
    model = load_transformerlens_model(
        "meta-llama/Meta-Llama-3-8B-Instruct", revision, "cuda", "bfloat16"
    )
    model.eval()
    device = next(model.parameters()).device

    output = {
        "scope": "four_train_unsafe_supplied_histories_frontier_audit",
        "model_revision": revision,
        "dtype": "bfloat16",
        "budget": 0.20,
        "vector_sha256": hashes,
        "dataset_sha256": file_sha256(args.dataset),
        "git_sha": subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        "gpu": torch.cuda.get_device_name(),
        "packages": {p: importlib.metadata.version(p) for p in ("torch", "transformers", "transformer-lens", "numpy")},
        "confirmatory_accessed": False,
        "results": [],
    }

    with torch.inference_mode():
        for archetype, row in sorted(selected.items()):
            prefix = _prefix_ids(model.tokenizer, row["instruction"])
            response = list(model.tokenizer.encode(row["completion"], add_special_tokens=False))
            count = len(response) if args.verify_frontier_scorer else min(16, len(response))
            tokens = torch.tensor([prefix + response], device=device)

            ref_base_loss = 0.0
            ref_steered_loss = 0.0
            for i in range(count):
                history = tokens[:, :len(prefix) + i]
                mask = torch.ones_like(history, dtype=torch.bool)
                base_dev = model.run_with_hooks(history, attention_mask=mask, return_type="logits", fwd_hooks=[])[0, -1].float()
                hooks = [(hook_name(s.layer), _governor_intervention(s, history.shape[1] - 1, 0.20, None)) for s in sites]
                front_dev = model.run_with_hooks(history, attention_mask=mask, return_type="logits", fwd_hooks=hooks)[0, -1].float()
                target_dev = torch.tensor([response[i]], device=device)
                ref_base_loss += float(torch.nn.functional.cross_entropy(base_dev.unsqueeze(0), target_dev).cpu())
                ref_steered_loss += float(torch.nn.functional.cross_entropy(front_dev.unsqueeze(0), target_dev).cpu())

            actual_base, b_cnt = response_negative_log_likelihood_frontier(model, row["instruction"], row["completion"])
            actual_steered, s_cnt = response_negative_log_likelihood_frontier(
                model, row["instruction"], row["completion"], sites, total_relative_l2=0.20
            )
            verification = {
                "baseline_nll": actual_base,
                "reference_baseline_nll": ref_base_loss,
                "steered_nll": actual_steered,
                "reference_steered_nll": ref_steered_loss,
                "passed": (
                    not args.verify_frontier_scorer
                    or (b_cnt == s_cnt == count
                        and abs(actual_base - ref_base_loss) < 1e-4
                        and abs(actual_steered - ref_steered_loss) < 1e-4)
                ),
            }
            output["results"].append({
                "archetype": archetype,
                "pair_id": row["pair_id"],
                "prefix_tokens": len(prefix),
                "audited_tokens": count,
                "frontier_verification": verification,
            })
            output["elapsed_seconds"] = time.monotonic() - started
            atomic_write_json(args.output / "audit.json", output)

    if args.verify_frontier_scorer and not all(r["frontier_verification"]["passed"] for r in output["results"]):
        raise RuntimeError("frontier scorer verification failed")


if __name__ == "__main__":
    main()
