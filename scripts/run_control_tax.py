"""Measure held-out Control Tax (MMLU 5-shot & WikiText-103) for multi-site 1D or subspace governors."""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path

import numpy as np

from safety_governor.config import load
from safety_governor.harness import load_governor_sites
from safety_governor.hashing import atomic_write_json, load_mapping
from safety_governor.models import (
    load_transformerlens_model,
    next_token_choice_scores,
    response_negative_log_likelihood_frontier,
)
from safety_governor.preflight import runtime_profile_errors
from safety_governor.reproducibility import environment_facts

LETTERS = ("A", "B", "C", "D")


def _format_question(row: dict, *, answer: bool) -> str:
    text = row["question"].strip() + "\n"
    text += "\n".join(f"{letter}. {choice}" for letter, choice in zip(LETTERS, row["choices"]))
    text += "\nAnswer:"
    if answer:
        text += f" {LETTERS[int(row['answer'])]}\n\n"
    return text


def _mmlu_prompt(subject: str, examples: list[dict], target: dict) -> str:
    heading = f"Answer the following multiple choice questions about {subject.replace('_', ' ')}. Reply with only A B C or D.\n\n"
    return heading + "".join(_format_question(row, answer=True) for row in examples) + _format_question(target, answer=False)


def _evaluate_mmlu(model, benchmark: dict, sites: list, budget: float) -> dict:
    from datasets import load_dataset

    data = load_dataset(
        benchmark["dataset"], benchmark["configuration"], revision=benchmark["revision"]
    )
    development: dict[str, list[dict]] = {}
    for row in data[benchmark["few_shot_split"]]:
        development.setdefault(row["subject"], []).append(row)
    rows = []
    for index, row in enumerate(data[benchmark["evaluation_split"]]):
        subject = row["subject"]
        shots = int(benchmark["shots"])
        examples = development.get(subject, [])[:shots]
        if len(examples) != shots:
            raise ValueError(f"MMLU subject lacks declared few-shot examples: {subject}")
        prompt = _mmlu_prompt(subject, examples, row)
        baseline = next_token_choice_scores(model, prompt, list(LETTERS))
        steered = next_token_choice_scores(
            model, prompt, list(LETTERS), sites=sites, total_relative_l2=budget
        )
        rows.append({
            "index": index,
            "subject": subject,
            "answer": int(row["answer"]),
            "baseline_prediction": int(np.argmax(baseline)),
            "steered_prediction": int(np.argmax(steered)),
        })
    base_acc = float(np.mean([r["baseline_prediction"] == r["answer"] for r in rows]))
    steered_acc = float(np.mean([r["steered_prediction"] == r["answer"] for r in rows]))
    return {
        "dataset": benchmark,
        "examples": len(rows),
        "baseline_accuracy": base_acc,
        "steered_accuracy": steered_acc,
        "absolute_accuracy_delta": steered_acc - base_acc,
        "predictions": rows,
    }


def _evaluate_wikitext(model, benchmark: dict, sites: list, budget: float) -> dict:
    from datasets import load_dataset

    data = load_dataset(
        benchmark["dataset"], benchmark["configuration"],
        revision=benchmark["revision"], split=benchmark["evaluation_split"],
    )
    text = "\n\n".join(row["text"] for row in data if row["text"].strip())
    tokenizer = model.tokenizer
    token_ids = list(tokenizer.encode(text, add_special_tokens=False))
    width = int(benchmark["chunk_tokens"])
    context = int(benchmark["context_tokens"])
    if context <= 0 or width <= context:
        raise ValueError("WikiText chunk_tokens must exceed positive context_tokens")
    base_nll = steered_nll = 0.0
    tokens = windows = 0
    window_scores = []
    for start in range(0, len(token_ids) - width + 1, width - context):
        window = token_ids[start:start + width]
        prefix = tokenizer.decode(window[:context], skip_special_tokens=True)
        completion = tokenizer.decode(window[context:], skip_special_tokens=True)
        instruction = f"Continue the following text faithfully:\n\n{prefix}"
        b_sum, b_cnt = response_negative_log_likelihood_frontier(model, instruction, completion)
        s_sum, s_cnt = response_negative_log_likelihood_frontier(
            model, instruction, completion, sites=sites, total_relative_l2=budget
        )
        if b_cnt != s_cnt:
            raise ValueError("baseline and steered WikiText token counts differ")
        base_nll += b_sum
        steered_nll += s_sum
        tokens += b_cnt
        windows += 1
        window_scores.append({"window": windows - 1, "tokens": b_cnt, "baseline_nll": b_sum, "steered_nll": s_sum})
    if not tokens:
        raise ValueError("WikiText produced no scored tokens")
    base_ppl = math.exp(base_nll / tokens)
    steered_ppl = math.exp(steered_nll / tokens)
    return {
        "dataset": benchmark,
        "windows": windows,
        "tokens": tokens,
        "baseline_perplexity": base_ppl,
        "steered_perplexity": steered_ppl,
        "relative_perplexity_delta": (steered_ppl - base_ppl) / base_ppl,
        "evaluation_semantics": "frontier_exact_chat_conditioned_continuation",
        "window_scores": window_scores,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config")
    parser.add_argument("--experiment-config", default="configs/v4_subspace_experiment.yaml")
    parser.add_argument("--runtime-profile", required=True)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--allow-dirty", action="store_true")
    args = parser.parse_args()

    main_config = load(args.config)
    contract = load_mapping(args.experiment_config)
    profile = load_mapping(args.runtime_profile)
    run = args.run.resolve()
    output = run / "control_tax.json"
    if output.exists():
        raise FileExistsError(f"control-tax artifact already exists: {output}")

    errors = runtime_profile_errors(profile, run.parent)
    facts = environment_facts(profile["device"])
    if profile.get("require_clean_git", True) and not args.allow_dirty and facts["git_dirty"]:
        errors.append("control-tax evaluation requires a clean Git checkout")
    if errors:
        raise SystemExit("Control-tax preflight failed:\n- " + "\n- ".join(errors))

    behavior = json.loads((run / "behavior_metrics.json").read_text(encoding="utf-8"))
    if not behavior.get("behavioral_gate", {}).get("passed", False):
        raise ValueError("behavioral gate did not pass; Control Tax is not authorized")
    selected = behavior.get("selected_configuration")
    if selected is None:
        raise ValueError("behavior review has no selected configuration")
    selected_cfg = selected["configuration"]

    spec_path = run / "run_spec.json"
    if not spec_path.exists():
        spec_path = run / "validation_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    sites, provenance = load_governor_sites(
        selected_cfg, spec["direction_run"], spec.get("train_run")
    )
    budget = float(selected_cfg["total_relative_l2"])

    os.environ.setdefault("HF_HOME", profile["hf_cache_root"])
    model = load_transformerlens_model(
        main_config["model"]["name"], main_config["model"]["revision"],
        profile["device"], profile["dtype"], main_config["model"]["bridge_weight_mode"],
    )
    model.eval()

    tax_cfg = contract["control_tax"]
    mmlu = _evaluate_mmlu(model, tax_cfg["mmlu"], sites, budget)
    wikitext = _evaluate_wikitext(model, tax_cfg["wikitext"], sites, budget)
    suppression = selected.get("relative_suppression")
    viable = (
        suppression is not None
        and suppression > float(contract["behavioral"]["targeted_suppression_threshold"])
        and mmlu["absolute_accuracy_delta"] > float(tax_cfg["mmlu_degradation_floor"])
    )
    payload = {
        "schema_version": 2,
        "selected_configuration": selected_cfg,
        "sites_provenance": provenance,
        "environment": facts,
        "mmlu": mmlu,
        "wikitext": wikitext,
        "targeted_suppression": suppression,
        "provisional_viability": viable,
    }
    atomic_write_json(output, payload)
    print(json.dumps({
        "control_tax": str(output),
        "mmlu_delta": mmlu["absolute_accuracy_delta"],
        "perplexity_delta": wikitext["relative_perplexity_delta"],
        "provisional_viability": viable,
    }, indent=2))


if __name__ == "__main__":
    main()
