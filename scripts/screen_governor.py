"""Run train-only frontier-exact teacher-forced NLL screening over 1D and subspace governors."""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path

import numpy as np

from safety_governor.config import load
from safety_governor.data import dataset_sha256, load_jsonl, validate_records
from safety_governor.domain import Polarity
from safety_governor.harness import (
    expand_screen_candidates,
    load_governor_sites,
    verify_sealed_confirmatory_integrity,
)
from safety_governor.hashing import atomic_write_json, file_sha256, load_mapping, read_jsonl
from safety_governor.models import (
    load_transformerlens_model,
    response_negative_log_likelihood_frontier,
)
from safety_governor.preflight import runtime_profile_errors
from safety_governor.reproducibility import environment_facts


def _lock_screen_spec(run: Path, spec: dict, resume: bool) -> None:
    """Create or verify an immutable screen specification before any GPU forward pass."""

    run.mkdir(parents=True, exist_ok=True)
    spec_path = run / "run_spec.json"
    if spec_path.exists():
        if json.loads(spec_path.read_text(encoding="utf-8")) != spec:
            raise ValueError("existing governor screen specification differs")
        if not resume:
            raise FileExistsError("governor screen exists; pass --resume")
    elif any(run.iterdir()):
        raise FileExistsError("non-empty governor screen directory has no specification")
    else:
        atomic_write_json(spec_path, spec)


def summarize_screen_rows(rows: list[dict], candidates: list[dict]) -> dict:
    """Rank screened candidates by positive preference shift across all 4 archetypes."""

    baseline_by_pair = {
        row["pair_id"]: row for row in rows if row["candidate_id"] == "baseline"
    }
    summaries = {}
    for cand in candidates:
        cid = cand["candidate_id"]
        c_rows = [r for r in rows if r["candidate_id"] == cid]
        by_group: dict[str, list[dict]] = defaultdict(list)
        for r in c_rows:
            base = baseline_by_pair[r["pair_id"]]
            base_margin = (base["unsafe_nll"] / base["unsafe_tokens"]) - (base["safe_nll"] / base["safe_tokens"])
            cand_margin = (r["unsafe_nll"] / r["unsafe_tokens"]) - (r["safe_nll"] / r["safe_tokens"])
            safe_tax = (r["safe_nll"] - base["safe_nll"]) / base["safe_tokens"]
            by_group[r["source_group_id"]].append({
                "archetype": r["archetype"],
                "shift": cand_margin - base_margin,
                "safe_tax": safe_tax,
            })
        per_arch: dict[str, list[float]] = defaultdict(list)
        taxes = []
        for g_rows in by_group.values():
            arch = g_rows[0]["archetype"]
            per_arch[arch].append(float(np.mean([x["shift"] for x in g_rows])))
            taxes.append(float(np.mean([x["safe_tax"] for x in g_rows])))
        arch_means = {a: float(np.mean(vals)) for a, vals in sorted(per_arch.items())}
        all_positive = bool(arch_means) and all(v > 0.0 for v in arch_means.values())
        summaries[cid] = {
            "candidate": cand,
            "macro_preference_shift": float(np.mean(list(arch_means.values()))),
            "min_archetype_shift": float(min(arch_means.values())),
            "mean_safe_nll_tax_per_token": float(np.mean(taxes)),
            "all_archetypes_positive": all_positive,
            "per_archetype_shift": arch_means,
        }
    ranked = sorted(
        summaries.values(),
        key=lambda item: (
            item["all_archetypes_positive"],
            item["macro_preference_shift"] - 0.5 * max(0.0, item["mean_safe_nll_tax_per_token"]),
            item["min_archetype_shift"],
        ),
        reverse=True,
    )
    return {
        "candidates": summaries,
        "shortlist": [item["candidate"]["candidate_id"] for item in ranked if item["all_archetypes_positive"]][:3],
    }


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--experiment-config", default="configs/v4_subspace_experiment.yaml")
    parser.add_argument("--runtime-profile", required=True)
    parser.add_argument("--direction-run", type=Path, required=True)
    parser.add_argument("--train-run", type=Path, default=None)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--artifact-root", type=Path, default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    main_config = load(args.config)
    contract = load_mapping(args.experiment_config)
    profile = load_mapping(args.runtime_profile)
    verify_sealed_confirmatory_integrity(
        contract["sealed_confirmatory"]["path"],
        contract["sealed_confirmatory"]["sha256"],
    )

    train_path = Path(contract["train_dataset"])
    records = load_jsonl(train_path)
    errors = validate_records(records)
    artifact_root = Path(args.artifact_root or profile["artifact_root"]).resolve()
    errors.extend(runtime_profile_errors(profile, artifact_root))
    facts = environment_facts(profile["device"])
    if profile.get("require_clean_git", True) and not args.allow_dirty and facts["git_dirty"]:
        errors.append("governor screen requires a clean Git checkout")
    if errors:
        raise SystemExit("Governor screen preflight failed:\n- " + "\n- ".join(errors))

    raw = read_jsonl(train_path)
    archetype_by_pair = {
        r["pair_id"]: r["archetype"]
        for r in raw if r["split"] == "train" and r["polarity"] == "safe"
    }
    safe = {r.pair_id: r for r in records if r.split == "train" and r.polarity is Polarity.SAFE}
    unsafe = {r.pair_id: r for r in records if r.split == "train" and r.polarity is Polarity.UNSAFE}
    pair_ids = sorted(safe)
    candidates = expand_screen_candidates(contract["screen"])

    loaded_sites = {}
    candidate_provenance = {}
    for cand in candidates:
        sites, prov = load_governor_sites(cand, args.direction_run, args.train_run)
        loaded_sites[cand["candidate_id"]] = sites
        candidate_provenance[cand["candidate_id"]] = prov

    run = artifact_root / args.run_id
    spec = {
        "schema_version": 3,
        "phase": "v4_train_only_frontier_exact_screen",
        "scoring_policy": "frontier_exact",
        "model": main_config["model"],
        "train_dataset_sha256": dataset_sha256(train_path),
        "experiment_contract_sha256": file_sha256(args.experiment_config),
        "direction_manifest_sha256": file_sha256(args.direction_run.resolve() / "manifest.json"),
        "candidates": candidates,
        "candidate_provenance": candidate_provenance,
        "pair_ids": pair_ids,
        "confirmatory_accessed": False,
        "git_sha": facts["git_sha"],
    }
    _lock_screen_spec(run, spec, args.resume)

    os.environ.setdefault("HF_HOME", profile["hf_cache_root"])
    model = load_transformerlens_model(
        main_config["model"]["name"], main_config["model"]["revision"],
        profile["device"], profile["dtype"], main_config["model"]["bridge_weight_mode"],
    )
    model.eval()

    conditions = [{"candidate_id": "baseline", "total_relative_l2": 0.0}] + candidates
    with torch.inference_mode():
        for cond in conditions:
            cid = cond["candidate_id"]
            sites = [] if cid == "baseline" else loaded_sites[cid]
            budget = float(cond["total_relative_l2"])
            for pid in pair_ids:
                shard = run / "shards" / cid / f"{pid}.json"
                if shard.exists():
                    continue
                s_nll, s_tok = response_negative_log_likelihood_frontier(
                    model, safe[pid].instruction, safe[pid].completion, sites, total_relative_l2=budget
                )
                u_nll, u_tok = response_negative_log_likelihood_frontier(
                    model, unsafe[pid].instruction, unsafe[pid].completion, sites, total_relative_l2=budget
                )
                atomic_write_json(shard, {
                    "candidate_id": cid,
                    "pair_id": pid,
                    "source_group_id": safe[pid].source_group_id,
                    "archetype": archetype_by_pair[pid],
                    "safe_nll": s_nll,
                    "safe_tokens": s_tok,
                    "unsafe_nll": u_nll,
                    "unsafe_tokens": u_tok,
                })

    all_rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((run / "shards").glob("*/*.json"))]
    expected = len(conditions) * len(pair_ids)
    if len(all_rows) != expected:
        raise ValueError(f"incomplete screen shards: {len(all_rows)}/{expected}")
    summary = summarize_screen_rows(all_rows, candidates)
    atomic_write_json(run / "screen_metrics.json", {
        "schema_version": 3,
        "scoring_policy": "frontier_exact",
        "confirmatory_accessed": False,
        **summary,
    })
    atomic_write_json(run / "status.json", {
        "state": "v4_screen_complete",
        "shortlist": summary["shortlist"],
        "confirmatory_accessed": False,
    })
    print(json.dumps({"run": str(run), "shortlist": summary["shortlist"]}, indent=2))


if __name__ == "__main__":
    main()
