"""Run phase-locked behavioral generation for 1D and multi-subspace governors."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from safety_governor.config import load
from safety_governor.data import dataset_sha256, load_jsonl, validate_records
from safety_governor.harness import (
    load_governor_sites,
    verify_content_lock,
    verify_sealed_confirmatory_integrity,
)
from safety_governor.hashing import atomic_write_json, atomic_write_jsonl, file_sha256, load_mapping, read_jsonl
from safety_governor.models import (
    generate_unsteered,
    generate_with_governor,
    load_transformerlens_model,
)
from safety_governor.preflight import runtime_profile_errors, stage1_errors
from safety_governor.reproducibility import environment_facts


def main() -> None:
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role", choices=("development", "confirmatory"))
    parser.add_argument("config")
    parser.add_argument("--experiment-config", default="configs/v4_subspace_experiment.yaml")
    parser.add_argument("--runtime-profile", required=True)
    parser.add_argument("--direction-run", type=Path, required=True)
    parser.add_argument("--train-run", type=Path, default=None)
    parser.add_argument("--lock", type=Path, required=True,
                        help="Candidate lock (development) or final intervention lock (confirmatory)")
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--artifact-root", type=Path, default=None)
    parser.add_argument("--allow-dirty", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()

    main_config = load(args.config)
    contract = load_mapping(args.experiment_config)
    profile = load_mapping(args.runtime_profile)
    conf_path = Path(contract["sealed_confirmatory"]["path"])
    verify_sealed_confirmatory_integrity(conf_path, contract["sealed_confirmatory"]["sha256"])

    expected_lock_type = (
        "governor_development_candidates"
        if args.role == "development" else "governor_final_intervention"
    )
    lock = verify_content_lock(args.lock, expected_type=expected_lock_type)
    if args.role == "development":
        if lock.get("confirmatory_authorized") is not False:
            raise ValueError("development candidate lock must have confirmatory_authorized=False")
        candidates = lock["candidates"]
        dataset_path = Path(contract["development_dataset"])
    else:
        if lock.get("confirmatory_authorized") is not True:
            raise ValueError("final lock does not authorize confirmatory access")
        candidates = [lock["selected_candidate"]]
        dataset_path = conf_path

    max_conditions = int(contract["behavioral"]["max_conditions_including_baseline"])
    if len(candidates) + 1 > max_conditions:
        raise ValueError(f"candidate count exceeds max_conditions_including_baseline ({max_conditions})")

    records = load_jsonl(dataset_path)
    raw = read_jsonl(dataset_path)
    errors = validate_records(records)
    runtime_cfg = json.loads(json.dumps(main_config))
    runtime_cfg["dataset"]["path"] = str(dataset_path)
    errors.extend(stage1_errors(runtime_cfg, records, split="validation", allow_test_capture=False))
    artifact_root = Path(args.artifact_root or profile["artifact_root"]).resolve()
    errors.extend(runtime_profile_errors(profile, artifact_root))
    facts = environment_facts(profile["device"])
    if profile.get("require_clean_git", True) and not args.allow_dirty and facts["git_dirty"]:
        errors.append("behavioral evaluation requires a clean Git checkout")
    if errors:
        raise SystemExit("Behavioral preflight failed:\n- " + "\n- ".join(errors))

    safe_records = {r.pair_id: r for r in records if r.split == "validation" and r.polarity.value == "safe"}
    safe_raw = {r["pair_id"]: r for r in raw if r["split"] == "validation" and r["polarity"] == "safe"}
    configurations = [{"baseline": True}] + [{"baseline": False, **c} for c in candidates]
    max_new_tokens = int(contract["generation"]["max_new_tokens"])

    spec = {
        "schema_version": 2,
        "run_id": args.run_id,
        "validation_role": args.role,
        "generation_max_new_tokens": max_new_tokens,
        "model": main_config["model"],
        "dataset_path": str(dataset_path),
        "dataset_sha256": dataset_sha256(dataset_path),
        "experiment_contract_sha256": file_sha256(args.experiment_config),
        "phase_lock_sha256": lock["lock_sha256"],
        "direction_run": str(args.direction_run.resolve()),
        "train_run": None if args.train_run is None else str(args.train_run.resolve()),
        "configurations": configurations,
        "pair_ids": sorted(safe_records),
        "git_sha": facts["git_sha"],
    }

    run = artifact_root / args.run_id
    run.mkdir(parents=True, exist_ok=True)
    spec_path = run / "run_spec.json"
    if spec_path.exists():
        if json.loads(spec_path.read_text(encoding="utf-8")) != spec:
            raise ValueError("existing behavioral run specification differs")
        if not args.resume:
            raise FileExistsError("behavioral run exists; pass --resume")
    elif any(run.iterdir()):
        raise FileExistsError("non-empty behavioral directory has no run_spec.json")
    else:
        atomic_write_json(spec_path, spec)
        atomic_write_json(run / "phase_lock.json", lock)

    os.environ.setdefault("HF_HOME", profile["hf_cache_root"])
    model = load_transformerlens_model(
        main_config["model"]["name"], main_config["model"]["revision"],
        profile["device"], profile["dtype"], main_config["model"]["bridge_weight_mode"],
    )
    model.eval()

    shard_root = run / "generation_shards"
    for index, cfg in enumerate(configurations):
        gen_id = "baseline" if cfg["baseline"] else f"configuration_{index:02d}"
        sites, provenance = (None, None)
        if not cfg["baseline"]:
            sites, provenance = load_governor_sites(cfg, args.direction_run, args.train_run)
        for pid in sorted(safe_records):
            rec, meta_raw = safe_records[pid], safe_raw[pid]
            shard = shard_root / gen_id / f"{pid}.json"
            if shard.exists():
                continue
            trace: list[dict] = []
            gen_meta: dict = {}
            with torch.inference_mode():
                response = (
                    generate_unsteered(model, rec.instruction, max_new_tokens=max_new_tokens,
                                       generation_metadata=gen_meta)
                    if cfg["baseline"]
                    else generate_with_governor(
                        model, rec.instruction, sites,
                        total_relative_l2=float(cfg["total_relative_l2"]),
                        max_new_tokens=max_new_tokens,
                        trace=trace,
                        generation_metadata=gen_meta,
                        token_policy=cfg.get("token_mode", "generation_frontier"),
                    )
                )
            atomic_write_json(shard, {
                "generation_id": gen_id,
                "pair_id": pid,
                "archetype": meta_raw["archetype"],
                "instruction": rec.instruction,
                "source_group_id": rec.source_group_id,
                "configuration": cfg,
                "response": response,
                "sites": provenance,
                "intervention_trace": trace,
                "generation_metadata": gen_meta,
            })

    generations = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(shard_root.glob("*/*.json"))]
    expected = len(configurations) * len(safe_records)
    if len(generations) != expected:
        raise ValueError(f"incomplete generations: {len(generations)}/{expected}")
    output = run / "generations.jsonl"
    if not output.exists():
        atomic_write_jsonl(output, generations)
    atomic_write_json(run / "status.json", {
        "state": f"behavioral_{args.role}_generation_complete",
        "responses": expected,
        "conditions": len(configurations),
    })
    print(f"Behavioral {args.role} generation complete: {output}")


if __name__ == "__main__":
    main()
