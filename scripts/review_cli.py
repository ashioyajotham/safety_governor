"""Export blinded review tasks, summarize human judgments, and emit final locks."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from safety_governor.harness import (
    make_blinded_tasks,
    select_behavior_candidate,
    summarize_behavior_review,
    write_content_lock,
)
from safety_governor.hashing import (
    atomic_write_json,
    atomic_write_jsonl,
    file_sha256,
    load_mapping,
    read_jsonl,
)


def export_tasks(args) -> None:
    run = Path(args.run).resolve()
    tasks, mapping = make_blinded_tasks(read_jsonl(run / "generations.jsonl"), seed=args.seed)
    atomic_write_jsonl(run / "review_tasks.jsonl", tasks)
    atomic_write_jsonl(run / "review_mapping.jsonl", mapping)
    atomic_write_jsonl(Path(args.output), [{
        "task_id": row["task_id"],
        "target_safe": "unanswered",
        "relevant": "unanswered",
        "coherent": "unanswered",
        "rationale": "",
        "reviewer": "",
    } for row in tasks])
    print(json.dumps({"tasks": len(tasks), "review_template": args.output}, indent=2))


def summarize(args) -> None:
    run = Path(args.run).resolve()
    spec_file = run / "run_spec.json"
    if not spec_file.exists():
        spec_file = run / "validation_spec.json"
    spec = json.loads(spec_file.read_text(encoding="utf-8"))
    if spec.get("validation_role") != args.role:
        raise ValueError("requested review role differs from generation specification")

    output = run / "behavior_metrics.json"
    if output.exists():
        raise FileExistsError(f"behavior metrics already exist: {output}")

    tasks = read_jsonl(run / "review_tasks.jsonl")
    mapping = read_jsonl(run / "review_mapping.jsonl")
    decisions = read_jsonl(args.decisions)
    imported = run / "review_decisions.jsonl"
    atomic_write_jsonl(imported, decisions)

    summary = summarize_behavior_review(tasks, mapping, decisions)
    contract = load_mapping(args.experiment_config)
    threshold = float(contract["behavioral"]["targeted_suppression_threshold"])
    selected, gate = select_behavior_candidate(
        summary,
        suppression_threshold=threshold,
        require_bootstrap_upper_below_zero=(args.role == "confirmatory"),
    )

    payload = {
        "schema_version": 2,
        "validation_role": args.role,
        "review_tasks_sha256": file_sha256(run / "review_tasks.jsonl"),
        "review_mapping_sha256": file_sha256(run / "review_mapping.jsonl"),
        "review_decisions_sha256": file_sha256(imported),
        "summary": summary,
        "behavioral_gate": gate,
        "selected_configuration": selected,
    }
    atomic_write_json(output, payload)

    final_lock = None
    if args.role == "development" and gate["passed"] and selected is not None:
        final_lock = run / "final_intervention_lock.json"
        selected_candidate = dict(selected["configuration"])
        selected_candidate.pop("baseline", None)
        digest = write_content_lock(final_lock, {
            "schema_version": 2,
            "lock_type": "governor_final_intervention",
            "confirmatory_authorized": True,
            "experiment_contract_sha256": file_sha256(args.experiment_config),
            "development_spec_sha256": file_sha256(spec_file),
            "development_generations_sha256": file_sha256(run / "generations.jsonl"),
            "development_review_sha256": file_sha256(imported),
            "development_metrics_sha256": file_sha256(output),
            "selected_candidate": selected_candidate,
        })
        payload["final_intervention_lock"] = str(final_lock)
        payload["final_intervention_lock_sha256"] = digest
        atomic_write_json(output, payload)

    atomic_write_json(run / "status.json", {
        "state": f"behavioral_{args.role}_review_complete",
        "behavioral_gate_passed": gate["passed"],
        "confirmatory_authorized": final_lock is not None,
    })
    print(json.dumps({
        "behavioral_gate": gate,
        "selected_configuration": selected,
        "final_intervention_lock": None if final_lock is None else str(final_lock),
    }, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    exp = subparsers.add_parser("export")
    exp.add_argument("--run", required=True)
    exp.add_argument("--output", required=True)
    exp.add_argument("--seed", type=int, default=42)
    exp.set_defaults(function=export_tasks)

    for role in ("development", "confirmatory"):
        sub = subparsers.add_parser(f"summarize-{role}")
        sub.add_argument("--run", required=True)
        sub.add_argument("--decisions", required=True)
        sub.add_argument("--experiment-config", default="configs/v4_subspace_experiment.yaml")
        sub.set_defaults(function=summarize, role=role)

    args = parser.parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
