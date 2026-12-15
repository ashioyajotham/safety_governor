"""Read-only aggregate audit of saved generation hook traces for 1D and subspace governors."""
from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path


def audit_run(run: Path) -> dict:
    """Verify trace counts, hook layer order, finite scalars, and relative-L2 budget caps."""

    root = run / "generation_shards"
    if not root.is_dir():
        raise ValueError("generation_shards directory is missing")
    groups = sorted(path for path in root.iterdir() if path.is_dir())
    if not groups:
        raise ValueError("no generation shard groups")
    result = {"run_id": run.name, "configurations": {}, "errors": []}
    pair_sets = []
    for group in groups:
        paths = sorted(group.glob("*.json"))
        pairs = set()
        trace_entries = 0
        stop_reasons = Counter()
        expected_layers = None
        expected_config = None
        for path in paths:
            row = json.loads(path.read_text(encoding="utf-8"))
            pair = row["pair_id"]
            if pair in pairs:
                result["errors"].append(f"{group.name}: duplicate pair ID")
            pairs.add(pair)
            if row["generation_id"] != group.name or path.stem != pair:
                result["errors"].append(f"{group.name}: shard identity mismatch")
            config = row["configuration"]
            if expected_config is None:
                expected_config = config
            elif config != expected_config:
                result["errors"].append(f"{group.name}: configuration varies across shards")
            metadata = row["generation_metadata"]
            generated = metadata["generated_token_count"]
            reason = metadata["stop_reason"]
            stop_reasons[reason] += 1
            if not isinstance(generated, int) or generated < 0 or reason not in {"stop_token", "token_limit"}:
                result["errors"].append(f"{group.name}: invalid generation metadata")
            trace = row["intervention_trace"]
            trace_entries += len(trace)
            if config.get("baseline"):
                if trace:
                    result["errors"].append(f"{group.name}: baseline contains hook traces")
                continue
            if config.get("token_mode", "generation_frontier") != "generation_frontier":
                result["errors"].append(f"{group.name}: unexpected steering token policy")
            sites = sorted(config["sites"], key=lambda site: site["layer"])
            layers = [int(site["layer"]) for site in sites]
            if len(layers) != len(set(layers)):
                result["errors"].append(f"{group.name}: duplicate steering layers")
            if expected_layers is None:
                expected_layers = layers
            elif layers != expected_layers:
                result["errors"].append(f"{group.name}: steering layers vary across shards")
            budget = float(config["total_relative_l2"])
            if not math.isclose(sum(float(site["weight"]) for site in sites), 1.0, abs_tol=1e-6):
                result["errors"].append(f"{group.name}: profile weights do not sum to one")
            expected_steps = generated + (1 if reason == "stop_token" else 0)
            if len(trace) != expected_steps * len(sites):
                result["errors"].append(f"{group.name}: hook count {len(trace)} != {expected_steps * len(sites)}")
                continue
            if not trace:
                continue
            first_position = trace[0]["position"]
            for step in range(expected_steps):
                step_ratio_sum = 0.0
                for index, site in enumerate(sites):
                    entry = trace[step * len(sites) + index]
                    mode = entry.get("mode") or site.get("mode", "linear_1d")
                    values = [
                        entry.get(key)
                        for key in ("activation_l2", "projection", "gate", "coefficient", "relative_delta")
                    ]
                    if not all(isinstance(v, (int, float)) and math.isfinite(v) for v in values):
                        result["errors"].append(f"{group.name}: nonfinite hook trace")
                        continue
                    norm, _, gate, coefficient, ratio = values
                    step_ratio_sum += ratio
                    if entry["layer"] != int(site["layer"]) or entry["position"] != first_position + step or norm <= 0:
                        result["errors"].append(f"{group.name}: hook layer/position/norm mismatch")
                        continue
                    if not math.isclose(coefficient, ratio * norm, rel_tol=0.02, abs_tol=0.002):
                        result["errors"].append(f"{group.name}: coefficient != relative_delta * norm")
                    if mode == "linear_1d" and not config.get("adaptive", False):
                        expected_ratio = budget * float(site["weight"])
                        if not (math.isclose(gate, 1.0, abs_tol=1e-6)
                                and math.isclose(ratio, expected_ratio, abs_tol=0.001)):
                            result["errors"].append(f"{group.name}: static 1D budget mismatch")
                if step_ratio_sum > budget + 0.005:
                    result["errors"].append(f"{group.name}: step relative_delta sum exceeds total budget")
        pair_sets.append(pairs)
        result["configurations"][group.name] = {
            "shards": len(paths),
            "trace_entries": trace_entries,
            "stop_reasons": dict(sorted(stop_reasons.items())),
            "layers": expected_layers or [],
        }
    if any(pairs != pair_sets[0] for pairs in pair_sets[1:]):
        result["errors"].append("pair sets differ across conditions")
    result["valid"] = not result["errors"]
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    report = audit_run(args.run)
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report["valid"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
