"""Fit train-only 1D and multi-subspace governors (Null-Space, CAST 4D, ACE Cone, Conceptor)."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import tarfile
import tempfile

import numpy as np

from safety_governor.activations import load_matrix, load_metadata
from safety_governor.data import dataset_sha256, load_jsonl, validate_records
from safety_governor.hashing import atomic_write_json, file_sha256, read_jsonl
from safety_governor.reproducibility import environment_facts
from safety_governor.stage1 import parse_layers
from safety_governor.subspace import (
    filter_strict_premise_indices,
    fit_ace_cone,
    fit_cast_routed_bank,
    fit_conceptor_operator,
    fit_nullspace_direction,
    group_paired_activations,
)
from safety_governor.vectors import (
    balanced_difference_in_means,
    select_balanced_ridge_l2,
)


def load_stage1_train_layers(
    stage1_source: Path,
    layers: list[int],
) -> tuple[dict[int, np.ndarray], dict[int, np.ndarray], list[str], list[str], dict]:
    """Load aligned train safe/unsafe matrices from either a run folder or a .tar.gz archive."""

    if stage1_source.is_file() and stage1_source.name.endswith(".tar.gz"):
        with tempfile.TemporaryDirectory(prefix="stage1_unpack_") as tmp_dir:
            with tarfile.open(stage1_source, "r:gz") as archive:
                archive.extractall(tmp_dir)
            roots = [p for p in Path(tmp_dir).iterdir() if p.is_dir()]
            if len(roots) != 1:
                raise ValueError(f"expected single run folder in archive {stage1_source}")
            return load_stage1_train_layers(roots[0], layers)

    manifest = json.loads((stage1_source / "manifest.json").read_text(encoding="utf-8"))
    safe_by_layer: dict[int, np.ndarray] = {}
    unsafe_by_layer: dict[int, np.ndarray] = {}
    sample_ids: list[str] | None = None
    group_ids: list[str] | None = None

    for layer in layers:
        l_dir = stage1_source / "layers" / f"layer_{layer:02d}"
        s_mat = load_matrix(l_dir / "safe.npy")
        u_mat = load_matrix(l_dir / "unsafe.npy")
        s_meta = load_metadata(l_dir / "safe.npy")
        u_meta = load_metadata(l_dir / "unsafe.npy")
        if s_meta != u_meta:
            raise ValueError(f"safe/unsafe sidecar mismatch at layer {layer}")
        if set(s_meta.get("splits") or []) != {"train"}:
            raise ValueError(f"subspace fitting is strictly train-only; got splits={s_meta.get('splits')}")
        if sample_ids is None:
            sample_ids = list(s_meta["sample_ids"])
            group_ids = list(s_meta["source_group_ids"])
        elif s_meta["sample_ids"] != sample_ids or s_meta["source_group_ids"] != group_ids:
            raise ValueError(f"pair alignment differs across layers at layer {layer}")
        safe_by_layer[layer] = s_mat
        unsafe_by_layer[layer] = u_mat

    if sample_ids is None or group_ids is None:
        raise ValueError("no layers loaded")
    return safe_by_layer, unsafe_by_layer, sample_ids, group_ids, manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-run", type=Path, required=True,
                        help="Stage-1 train run directory or .tar.gz export")
    parser.add_argument("--dataset", type=Path, default=Path("datasets/frozen/english_contrastive.jsonl"))
    parser.add_argument("--layers", default="12,16,20,24,28")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ace-ranks", default="4,8")
    parser.add_argument("--conceptor-rank", type=int, default=8)
    parser.add_argument("--conceptor-aperture", type=float, default=4.0)
    parser.add_argument("--nullspace-gamma", type=float, default=0.05)
    parser.add_argument("--snr-power", type=float, default=1.0)
    parser.add_argument("--strict-premise-filter", action="store_true",
                        help="Exclude the 11 neutral/true-premise quadruplet rows during fitting")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    if args.output.exists():
        raise FileExistsError(f"output directory already exists: {args.output}")
    records = load_jsonl(args.dataset)
    errors = validate_records(records)
    if errors:
        raise SystemExit("Dataset validation failed:\n- " + "\n- ".join(errors))

    layers = parse_layers(args.layers)
    ace_ranks = [int(x.strip()) for x in args.ace_ranks.split(",") if x.strip()]
    safe_by_layer, unsafe_by_layer, pair_ids, group_ids, stage1_manifest = load_stage1_train_layers(
        args.train_run, layers
    )
    ds_sha = dataset_sha256(args.dataset)
    expected_sha = stage1_manifest.get("config", {}).get("dataset_sha256")
    if expected_sha and expected_sha != ds_sha:
        raise ValueError("dataset SHA-256 differs from Stage-1 train manifest")

    raw_rows = read_jsonl(args.dataset)
    safe_raw_by_id = {
        row["pair_id"]: row
        for row in raw_rows
        if row["split"] == "train" and row["polarity"] == "safe"
    }
    ordered_safe_raw = [safe_raw_by_id[pid] for pid in pair_ids]
    if args.strict_premise_filter:
        keep_idx = filter_strict_premise_indices(ordered_safe_raw)
        pair_ids = [pair_ids[i] for i in keep_idx]
        group_ids = [group_ids[i] for i in keep_idx]
        ordered_safe_raw = [ordered_safe_raw[i] for i in keep_idx]
        safe_by_layer = {l: mat[keep_idx] for l, mat in safe_by_layer.items()}
        unsafe_by_layer = {l: mat[keep_idx] for l, mat in unsafe_by_layer.items()}

    archetypes = [row["archetype"] for row in ordered_safe_raw]
    cast_bank = fit_cast_routed_bank(
        safe_by_layer, unsafe_by_layer, group_ids, archetypes,
        gamma=args.nullspace_gamma, snr_power=args.snr_power, seed=args.seed,
    )

    artifact_index: dict[str, dict] = {}
    for l_pos, layer in enumerate(layers):
        s_g, u_g, unique_groups, group_archetypes = group_paired_activations(
            safe_by_layer[layer], unsafe_by_layer[layer], group_ids, archetypes
        )
        dir_folder = args.output / "directions" / f"layer_{layer:02d}"
        sub_folder = args.output / "subspaces" / f"layer_{layer:02d}"
        dir_folder.mkdir(parents=True, exist_ok=True)
        sub_folder.mkdir(parents=True, exist_ok=True)

        v_dim = balanced_difference_in_means(s_g, u_g, group_archetypes)
        ridge, ridge_diag = select_balanced_ridge_l2(
            s_g, u_g, unique_groups, group_archetypes, seed=args.seed
        )
        v_null = fit_nullspace_direction(s_g, u_g, group_archetypes, gamma=args.nullspace_gamma)

        dim_path = dir_folder / "balanced_dim.npy"
        ridge_path = dir_folder / "balanced_ridge.npy"
        null_path = dir_folder / "nullspace_1d.npy"
        np.save(dim_path, v_dim)
        np.save(ridge_path, ridge.vector)
        np.save(null_path, v_null)

        # Save CAST 4D routed bundle
        cast_path = sub_folder / "cast_routed.npz"
        np.savez_compressed(
            cast_path,
            archetype_names=np.asarray(cast_bank["archetype_names"]),
            condition_centroids=cast_bank["per_layer"][layer]["centroids"],
            archetype_vectors=cast_bank["per_layer"][layer]["vectors"],
            archetype_weights=cast_bank["layer_weights"][l_pos],
        )

        # Save ACE Cone bundles for each requested rank
        ace_entries = {}
        for rank in ace_ranks:
            ace = fit_ace_cone(
                s_g, u_g, group_archetypes, rank=rank, gamma=args.nullspace_gamma
            )
            ace_path = sub_folder / f"ace_cone_k{rank}.npz"
            np.savez_compressed(
                ace_path,
                basis=ace.basis,
                safe_offset=ace.safe_offset,
                thresholds=ace.thresholds,
                singular_values=ace.singular_values,
                explained_variance_ratio=ace.explained_variance_ratio,
            )
            ace_entries[f"ace_cone_k{rank}"] = {
                "path": str(ace_path.relative_to(args.output)),
                "sha256": file_sha256(ace_path),
                "explained_variance_sum": float(np.sum(ace.explained_variance_ratio)),
            }

        # Save Conceptor bundle
        conc = fit_conceptor_operator(
            s_g, u_g, group_archetypes,
            rank=args.conceptor_rank,
            aperture=args.conceptor_aperture,
            gamma=args.nullspace_gamma,
        )
        conc_path = sub_folder / f"conceptor_k{args.conceptor_rank}.npz"
        np.savez_compressed(
            conc_path,
            basis=conc.basis,
            conceptor_weights=conc.conceptor_weights,
            safe_offset=conc.safe_offset,
        )

        layer_meta = {
            "layer": layer,
            "fit_split": "train",
            "strict_premise_filter": bool(args.strict_premise_filter),
            "pairs": len(pair_ids),
            "source_groups": len(unique_groups),
            "directions": {
                "balanced_dim": {"sha256": file_sha256(dim_path)},
                "balanced_ridge": {
                    "sha256": file_sha256(ridge_path),
                    "selected_l2": ridge.l2,
                    "diagnostics": ridge_diag,
                },
                "nullspace_1d": {"sha256": file_sha256(null_path), "gamma": args.nullspace_gamma},
            },
            "subspaces": {
                "cast_routed": {
                    "path": str(cast_path.relative_to(args.output)),
                    "sha256": file_sha256(cast_path),
                    "oof_router_accuracy": cast_bank["oof_router_accuracy"][layer],
                    "archetype_layer_weights": dict(zip(
                        cast_bank["archetype_names"],
                        [float(w) for w in cast_bank["layer_weights"][l_pos]],
                    )),
                },
                **ace_entries,
                f"conceptor_k{args.conceptor_rank}": {
                    "path": str(conc_path.relative_to(args.output)),
                    "sha256": file_sha256(conc_path),
                    "aperture": args.conceptor_aperture,
                },
            },
        }
        atomic_write_json(dir_folder / "metadata.json", layer_meta)
        artifact_index[str(layer)] = layer_meta

    manifest = {
        "schema_version": 2,
        "phase": "v4_train_only_subspace_governor_fit",
        "dataset_sha256": ds_sha,
        "strict_premise_filter": bool(args.strict_premise_filter),
        "train_pairs_used": len(pair_ids),
        "train_source_groups_used": len(set(group_ids)),
        "layers": layers,
        "nullspace_gamma": args.nullspace_gamma,
        "snr_power": args.snr_power,
        "cast_archetype_names": cast_bank["archetype_names"],
        "cast_snr_matrix": cast_bank["snr_matrix"].tolist(),
        "cast_layer_weights": cast_bank["layer_weights"].tolist(),
        "environment": environment_facts("cpu"),
        "confirmatory_accessed": False,
        "layers_index": artifact_index,
    }
    atomic_write_json(args.output / "manifest.json", manifest)
    print(json.dumps({
        "output": str(args.output),
        "train_pairs": len(pair_ids),
        "layers": layers,
        "strict_premise_filter": bool(args.strict_premise_filter),
        "cast_oof_router_accuracy": cast_bank["oof_router_accuracy"],
    }, indent=2))


if __name__ == "__main__":
    main()
