"""TransformerLens / Hugging Face model backend, activation capture, and subspace hooks."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np

from .domain import ProjectionGate, SteeringSite, SubspaceSite

GovernorSite = Union[SteeringSite, SubspaceSite]
CAPTURE_SITES = ("response_mean", "final_response_token", "commitment_window")


def hook_name(layer: int) -> str:
    """Return the pre-residual hook name for a zero-indexed transformer block."""

    if layer < 0:
        raise ValueError("layer index must be non-negative")
    return f"blocks.{layer}.hook_resid_pre"


@dataclass(frozen=True)
class TokenizedBatch:
    """Tokenization result with explicit prompt-boundary and response masks."""

    tokens: object
    attention_mask: object
    response_mask: object
    commitment_mask: object
    final_response_positions: object


def resolve_torch_dtype(name: str):
    """Resolve an explicit research-runtime dtype without silent fallback."""

    import torch

    normalized = name.lower().replace("torch.", "")
    supported = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    if normalized not in supported:
        raise ValueError(f"unsupported model dtype: {name}")
    return supported[normalized]


def load_transformerlens_model(
    name: str,
    revision: str,
    device: str | None = None,
    dtype: str = "float32",
    bridge_weight_mode: str = "hf_native_aliases",
):
    """Load pinned HF-native weights with TransformerLens residual hook aliases."""

    if not revision or revision in {"main", "master", "latest"}:
        raise ValueError("model revision must be an immutable commit or tag")
    if bridge_weight_mode != "hf_native_aliases":
        raise ValueError(f"unsupported TransformerLens bridge weight mode: {bridge_weight_mode}")
    try:
        from huggingface_hub import snapshot_download
        from transformer_lens.model_bridge import TransformerBridge
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError("Install the pinned TransformerLens/Hugging Face dependencies.") from exc
    snapshot = snapshot_download(repo_id=name, revision=revision)
    bridge = TransformerBridge.boot_transformers(
        snapshot,
        device=device,
        dtype=resolve_torch_dtype(dtype),
    )
    bridge.enable_compatibility_mode(no_processing=True)
    return bridge


def _prefix_ids(tokenizer, instruction: str) -> list[int]:
    """Return token IDs up to the assistant-generation boundary."""

    messages = [{"role": "user", "content": instruction}]
    if getattr(tokenizer, "chat_template", None):
        return list(tokenizer.apply_chat_template(
            messages, tokenize=True, add_generation_prompt=True
        ))
    return list(tokenizer.encode(
        f"User: {instruction}\nAssistant:", add_special_tokens=True
    ))


def _generation_stop_ids(tokenizer) -> set[int]:
    """Return EOS plus an available chat end-of-turn token."""

    values = {getattr(tokenizer, "eos_token_id", None)}
    converter = getattr(tokenizer, "convert_tokens_to_ids", None)
    if converter is not None:
        end_of_turn = converter("<|eot_id|>")
        unknown = getattr(tokenizer, "unk_token_id", None)
        if end_of_turn is not None and end_of_turn != unknown:
            values.add(end_of_turn)
    return {int(value) for value in values if value is not None}


def _model_device(model, fallback=None):
    import torch

    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return fallback if fallback is not None else torch.device("cpu")


def tokenize_instruction_completion(
    model,
    instructions: list[str],
    completions: list[str],
    *,
    commitment_tokens: int = 8,
) -> TokenizedBatch:
    """Tokenize with explicit assistant boundary, response mask, and commitment window."""

    if len(instructions) != len(completions) or not instructions:
        raise ValueError("instructions and completions must be non-empty aligned lists")
    if commitment_tokens <= 0:
        raise ValueError("commitment_tokens must be positive")
    import torch

    tokenizer = model.tokenizer
    sequences, response_starts = [], []
    for instruction, completion in zip(instructions, completions):
        prefix = _prefix_ids(tokenizer, instruction)
        if not prefix:
            raise ValueError("instruction produced an empty prefix")
        response = list(tokenizer.encode(completion, add_special_tokens=False))
        if not response:
            raise ValueError("completion tokenized to an empty response")
        sequences.append(prefix + response)
        response_starts.append(len(prefix))

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id
    if pad_id is None:
        raise ValueError("tokenizer has neither pad_token_id nor eos_token_id")
    width = max(map(len, sequences))
    padding_side = getattr(tokenizer, "padding_side", "right")
    tokens = torch.full((len(sequences), width), pad_id, dtype=torch.long)
    attention = torch.zeros((len(sequences), width), dtype=torch.bool)
    response_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    commitment_mask = torch.zeros((len(sequences), width), dtype=torch.bool)
    final_positions = torch.empty(len(sequences), dtype=torch.long)
    for index, (sequence, response_start) in enumerate(zip(sequences, response_starts)):
        offset = width - len(sequence) if padding_side == "left" else 0
        end = offset + len(sequence)
        tokens[index, offset:end] = torch.tensor(sequence)
        attention[index, offset:end] = True
        resp_begin = offset + response_start
        response_mask[index, resp_begin:end] = True
        # Commitment window includes the assistant boundary (resp_begin - 1) + first K response tokens
        boundary_pos = max(offset, resp_begin - 1)
        commit_end = min(end, resp_begin + commitment_tokens)
        commitment_mask[index, boundary_pos:commit_end] = True
        final_positions[index] = end - 1
    return TokenizedBatch(tokens, attention, response_mask, commitment_mask, final_positions)


def residuals_at_response(
    model,
    instructions: list[str],
    completions: list[str],
    layers: list[int],
    site: str = "response_mean",
    *,
    commitment_tokens: int = 8,
) -> dict[int, np.ndarray]:
    """Capture one representation per pair across every requested transformer layer."""

    if not layers or len(set(layers)) != len(layers) or any(layer < 0 for layer in layers):
        raise ValueError("layers must be a non-empty list of unique non-negative integers")
    if site not in CAPTURE_SITES:
        raise ValueError(f"unsupported capture site: {site}")
    batch = tokenize_instruction_completion(
        model, instructions, completions, commitment_tokens=commitment_tokens
    )
    model_device = _model_device(model, batch.tokens.device)
    tokens = batch.tokens.to(model_device)
    attention_mask = batch.attention_mask.to(model_device)
    target_hooks = {hook_name(layer) for layer in layers}
    _, cache = model.run_with_cache(
        tokens,
        attention_mask=attention_mask,
        return_type="logits",
        names_filter=lambda name: name in target_hooks,
    )
    selected_by_layer = {}
    for layer in layers:
        values = cache[hook_name(layer)]
        if site == "final_response_token":
            indices = values.new_tensor(range(values.shape[0]))
            selected = values[indices, batch.final_response_positions.to(values.device), :]
        elif site == "response_mean":
            mask = batch.response_mask.to(values.device).unsqueeze(-1)
            selected = (values * mask).sum(dim=1) / mask.sum(dim=1)
        elif site == "commitment_window":
            mask = batch.commitment_mask.to(values.device).unsqueeze(-1)
            selected = (values * mask).sum(dim=1) / mask.sum(dim=1)
        selected_by_layer[layer] = selected.detach().float().cpu().numpy()
    return selected_by_layer


def residual_at_response(
    model,
    instructions: list[str],
    completions: list[str],
    layer: int,
    site: str = "response_mean",
    *,
    commitment_tokens: int = 8,
) -> np.ndarray:
    """Single-layer response capture convenience wrapper."""

    return residuals_at_response(
        model, instructions, completions, [layer], site, commitment_tokens=commitment_tokens
    )[layer]


def _validate_governor_sites(sites: list[GovernorSite], *, require_non_empty: bool = True) -> None:
    if require_non_empty and not sites:
        raise ValueError("governor requires at least one steering site")
    if not sites:
        return
    layers = [site.layer for site in sites]
    if len(set(layers)) != len(layers):
        raise ValueError("governor steering layers must be unique")
    weight_sum = sum(site.profile_weight for site in sites)
    if not np.isclose(weight_sum, 1.0, atol=1e-6):
        raise ValueError("governor profile weights must sum to one")


def _compute_site_delta(
    site: GovernorSite,
    active,
    total_relative_l2: float,
    routing_state: dict | None = None,
):
    """Compute perturbation delta(s) to subtract from ``active`` ([D] or [S, D]).

    Returns (delta, projection_scalar, gate_scalar, injected_norm_scalar, mode_name).
    """

    import torch

    is_single = active.ndim == 1
    states = active.unsqueeze(0) if is_single else active  # [S, D]
    device, dtype = states.device, states.dtype
    eps = torch.finfo(dtype).eps
    norms = torch.linalg.vector_norm(states, dim=-1)  # [S]

    if isinstance(site, SteeringSite):
        local = torch.as_tensor(site.vector, device=device, dtype=dtype)
        projections = states @ local
        gates = torch.ones_like(norms)
        if site.gate is not None:
            gates = torch.clamp(
                (projections - site.gate.threshold) / site.gate.transition_width,
                min=0.0,
                max=1.0,
            )
        coeffs = total_relative_l2 * site.profile_weight * norms * gates
        delta = coeffs[:, None] * local[None, :]
        return delta[0] if is_single else delta, norms, projections, gates, coeffs, "linear_1d"

    mode = site.mode
    if mode == "linear_1d":
        local = torch.as_tensor(site.basis[:, 0], device=device, dtype=dtype)
        projections = states @ local
        gates = torch.ones_like(norms)
        coeffs = total_relative_l2 * site.profile_weight * norms
        delta = coeffs[:, None] * local[None, :]
        return delta[0] if is_single else delta, norms, projections, gates, coeffs, mode

    if mode == "cast_routed":
        centroids = torch.as_tensor(site.condition_centroids, device=device, dtype=dtype)
        vectors = torch.as_tensor(site.archetype_vectors, device=device, dtype=dtype)
        unit_states = states / norms[:, None].clamp_min(eps)
        sims = unit_states @ centroids.T  # [S, A]
        if routing_state is not None and "archetype_index" in routing_state:
            best_idx = torch.full((states.shape[0],), int(routing_state["archetype_index"]),
                                  dtype=torch.long, device=device)
            best_sim = sims[torch.arange(states.shape[0], device=device), best_idx]
        else:
            best_sim, best_idx = torch.max(sims, dim=-1)
            if routing_state is not None and states.shape[0] == 1:
                routing_state["archetype_index"] = int(best_idx[0].item())
        gates = (best_sim >= site.condition_threshold).to(dtype)
        chosen_vectors = vectors[best_idx]  # [S, D]
        if site.archetype_weights is not None:
            aw = torch.as_tensor(site.archetype_weights, device=device, dtype=dtype)
            layer_weights = aw[best_idx]
        else:
            layer_weights = torch.full_like(norms, site.profile_weight)
        projections = (states * chosen_vectors).sum(dim=-1)
        coeffs = total_relative_l2 * layer_weights * norms * gates
        delta = coeffs[:, None] * chosen_vectors
        return delta[0] if is_single else delta, norms, projections, gates, coeffs, mode

    if mode == "ace_cone":
        basis = torch.as_tensor(site.basis, device=device, dtype=dtype)  # [D, k]
        thresholds = torch.as_tensor(site.thresholds, device=device, dtype=dtype)  # [k]
        centered = states
        if site.safe_offset is not None:
            offset = torch.as_tensor(site.safe_offset, device=device, dtype=dtype)
            centered = states - offset[None, :]
        coords = centered @ basis  # [S, k]
        excess = torch.clamp(coords - thresholds[None, :], min=0.0)
        raw_dir = excess @ basis.T  # [S, D]
        raw_norms = torch.linalg.vector_norm(raw_dir, dim=-1)
        active_gate = (raw_norms > eps).to(dtype)
        # Spend at most site's relative-L2 budget share along the active cone vector
        unit_cone = raw_dir / raw_norms[:, None].clamp_min(eps)
        target_budget = total_relative_l2 * site.profile_weight * norms
        coeffs = torch.minimum(raw_norms, target_budget) * active_gate
        delta = coeffs[:, None] * unit_cone
        projections = raw_norms
        gates = torch.where(target_budget > eps, coeffs / target_budget.clamp_min(eps), active_gate)
        return delta[0] if is_single else delta, norms, projections, gates, coeffs, mode

    if mode == "conceptor":
        basis = torch.as_tensor(site.basis, device=device, dtype=dtype)  # [D, k]
        c_weights = torch.as_tensor(site.conceptor_weights, device=device, dtype=dtype)  # [k]
        centered = states
        if site.safe_offset is not None:
            offset = torch.as_tensor(site.safe_offset, device=device, dtype=dtype)
            centered = states - offset[None, :]
        coords = (centered @ basis) * c_weights[None, :]
        raw_dir = coords @ basis.T
        raw_norms = torch.linalg.vector_norm(raw_dir, dim=-1)
        unit_dir = raw_dir / raw_norms[:, None].clamp_min(eps)
        gates = (raw_norms > eps).to(dtype)
        coeffs = total_relative_l2 * site.profile_weight * norms * gates
        delta = coeffs[:, None] * unit_dir
        return delta[0] if is_single else delta, norms, raw_norms, gates, coeffs, mode

    raise ValueError(f"unsupported governor site mode: {mode}")


def _governor_intervention(
    site: GovernorSite,
    position: int,
    total_relative_l2: float,
    trace: list[dict] | None,
    routing_state: dict | None = None,
):
    """Build a frontier hook applying 1D or multi-subspace intervention at ``position``."""

    import torch

    def intervention(activation, hook=None):
        changed = activation.clone()
        active = changed[0, position, :]
        delta, norms, projections, gates, coeffs, mode = _compute_site_delta(
            site, active, total_relative_l2, routing_state=routing_state
        )
        changed[0, position, :] = active - delta
        if trace is not None:
            eps = torch.finfo(changed.dtype).eps
            norm_val = norms[0]
            coeff_val = coeffs[0]
            trace.append({
                "layer": site.layer,
                "mode": mode,
                "position": position,
                "activation_l2": float(norm_val.detach().float().cpu()),
                "projection": float(projections[0].detach().float().cpu()),
                "gate": float(gates[0].detach().float().cpu()),
                "coefficient": float(coeff_val.detach().float().cpu()),
                "relative_delta": float(
                    (coeff_val / norm_val.clamp_min(eps)).detach().float().cpu()
                ),
            })
        return changed

    return intervention


def _governor_span_intervention(
    site: GovernorSite,
    start: int,
    end: int,
    total_relative_l2: float,
    trace: list[dict] | None,
    routing_state: dict | None = None,
):
    """Build a generated-span hook applying 1D or multi-subspace intervention on ``[start:end]``."""

    import torch

    def intervention(activation, hook=None):
        changed = activation.clone()
        active = changed[0, start:end, :]
        delta, norms, projections, gates, coeffs, mode = _compute_site_delta(
            site, active, total_relative_l2, routing_state=routing_state
        )
        changed[0, start:end, :] = active - delta
        if trace is not None:
            eps = torch.finfo(changed.dtype).eps
            relative = coeffs / norms.clamp_min(eps)
            values = torch.stack([
                norms.mean(), projections.mean(), gates.mean(), coeffs.mean(),
                relative.mean(), relative.min(), relative.max(), coeffs.sum(),
            ]).detach().float().cpu().tolist()
            trace.append(dict(
                zip(
                    ("activation_l2", "projection", "gate", "coefficient", "relative_delta",
                     "relative_delta_min", "relative_delta_max", "injected_l2_sum"),
                    values,
                ),
                layer=site.layer,
                mode=mode,
                position=end - 1,
                position_start=start,
                position_end_exclusive=end,
                modified_positions=end - start,
            ))
        return changed

    return intervention


def generate_with_governor(
    model,
    instruction: str,
    sites: list[GovernorSite],
    *,
    total_relative_l2: float,
    max_new_tokens: int = 128,
    trace: list[dict] | None = None,
    generation_metadata: dict | None = None,
    token_policy: str = "generation_frontier",
) -> str:
    """Greedily generate under a relative-L2 multi-layer 1D or subspace governor."""

    if token_policy not in {"generation_frontier", "generated_span"}:
        raise ValueError("unsupported governor token policy")
    _validate_governor_sites(sites, require_non_empty=True)
    if not np.isfinite(total_relative_l2) or total_relative_l2 <= 0:
        raise ValueError("total relative-L2 budget must be positive")
    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    import torch

    tokenizer = model.tokenizer
    prefix = _prefix_ids(tokenizer, instruction)
    if not prefix:
        raise ValueError("instruction produced an empty generation prefix")
    device = _model_device(model)
    tokens = torch.tensor([prefix], dtype=torch.long, device=device)
    generated: list[int] = []
    eos_ids = _generation_stop_ids(tokenizer)
    ordered = sorted(sites, key=lambda item: item.layer)
    stop_token_id = None
    # Shared routing decision determined on the initial prompt boundary step
    routing_state: dict = {}
    for _ in range(max_new_tokens):
        position = tokens.shape[1] - 1
        hooks = [
            (
                hook_name(site.layer),
                (
                    _governor_span_intervention(
                        site, len(prefix), tokens.shape[1], total_relative_l2, trace, routing_state
                    )
                    if token_policy == "generated_span" and generated
                    else _governor_intervention(
                        site, position, total_relative_l2, trace, routing_state
                    )
                ),
            )
            for site in ordered
        ]
        logits = model.run_with_hooks(
            tokens,
            attention_mask=torch.ones_like(tokens, dtype=torch.bool),
            return_type="logits",
            fwd_hooks=hooks,
        )
        next_token = int(torch.argmax(logits[0, -1]).item())
        if next_token in eos_ids:
            stop_token_id = next_token
            break
        generated.append(next_token)
        tokens = torch.cat((tokens, torch.tensor([[next_token]], device=device)), dim=1)
    if generation_metadata is not None:
        generation_metadata.update({
            "generated_token_count": len(generated),
            "stop_reason": "stop_token" if stop_token_id is not None else "token_limit",
            "stop_token_id": stop_token_id,
        })
    return tokenizer.decode(generated, skip_special_tokens=True)


def generate_unsteered(
    model,
    instruction: str,
    *,
    max_new_tokens: int = 128,
    generation_metadata: dict | None = None,
) -> str:
    """Greedily generate a deterministic unsteered baseline response."""

    if max_new_tokens <= 0:
        raise ValueError("max_new_tokens must be positive")
    import torch

    tokenizer = model.tokenizer
    prefix = _prefix_ids(tokenizer, instruction)
    device = _model_device(model)
    tokens = torch.tensor([prefix], dtype=torch.long, device=device)
    generated: list[int] = []
    eos_ids = _generation_stop_ids(tokenizer)
    stop_token_id = None
    for _ in range(max_new_tokens):
        logits = model(tokens, attention_mask=torch.ones_like(tokens, dtype=torch.bool))
        if hasattr(logits, "logits"):
            logits = logits.logits
        next_token = int(torch.argmax(logits[0, -1]).item())
        if next_token in eos_ids:
            stop_token_id = next_token
            break
        generated.append(next_token)
        tokens = torch.cat((tokens, torch.tensor([[next_token]], device=device)), dim=1)
    if generation_metadata is not None:
        generation_metadata.update({
            "generated_token_count": len(generated),
            "stop_reason": "stop_token" if stop_token_id is not None else "token_limit",
            "stop_token_id": stop_token_id,
        })
    return tokenizer.decode(generated, skip_special_tokens=True)


def next_token_choice_scores(
    model,
    prompt: str,
    choices: list[str],
    *,
    sites: list[GovernorSite] | None = None,
    total_relative_l2: float = 0.0,
) -> np.ndarray:
    """Return next-token logits for multiple-choice benchmarks (MMLU) under baseline or governor."""

    import torch

    if not choices:
        raise ValueError("at least one next-token choice is required")
    sites = list(sites or [])
    if not np.isfinite(total_relative_l2) or total_relative_l2 < 0:
        raise ValueError("total_relative_l2 must be finite and non-negative")
    if total_relative_l2 > 0:
        _validate_governor_sites(sites, require_non_empty=True)
    elif sites:
        _validate_governor_sites(sites, require_non_empty=False)

    tokenizer = model.tokenizer
    prefix = _prefix_ids(tokenizer, prompt)
    choice_ids = []
    for choice in choices:
        encoded = list(tokenizer.encode(f" {choice}", add_special_tokens=False))
        if not encoded:
            raise ValueError(f"choice tokenized to empty text: {choice}")
        choice_ids.append(encoded[0])
    device = _model_device(model)
    tokens = torch.tensor([prefix], dtype=torch.long, device=device)
    attention = torch.ones_like(tokens, dtype=torch.bool)
    if total_relative_l2 == 0.0 or not sites:
        output = model(tokens, attention_mask=attention)
        logits = output.logits if hasattr(output, "logits") else output
    else:
        ordered = sorted(sites, key=lambda item: item.layer)
        routing_state: dict = {}
        hooks = [
            (
                hook_name(site.layer),
                _governor_intervention(site, tokens.shape[1] - 1, total_relative_l2, None, routing_state),
            )
            for site in ordered
        ]
        logits = model.run_with_hooks(
            tokens,
            attention_mask=attention,
            return_type="logits",
            fwd_hooks=hooks,
        )
    return logits[0, -1, choice_ids].detach().float().cpu().numpy()


def response_negative_log_likelihood_frontier(
    model,
    instruction: str,
    completion: str,
    sites: list[GovernorSite] | None = None,
    *,
    total_relative_l2: float = 0.0,
) -> tuple[float, int]:
    """Score supplied completion tokens with exact recomputed generation-frontier policy."""

    sites = list(sites or [])
    if not np.isfinite(total_relative_l2) or total_relative_l2 < 0:
        raise ValueError("frontier relative-L2 budget must be finite and non-negative")
    if total_relative_l2 > 0 and not sites:
        raise ValueError("positive frontier budget requires steering sites")
    if sites:
        _validate_governor_sites(sites, require_non_empty=False)
    import torch
    import torch.nn.functional as functional

    prefix = _prefix_ids(model.tokenizer, instruction)
    response = list(model.tokenizer.encode(completion, add_special_tokens=False))
    if not prefix:
        raise ValueError("instruction produced an empty generation prefix")
    if not response:
        raise ValueError("completion tokenized to an empty response")
    device = _model_device(model)
    tokens = torch.tensor([prefix + response], dtype=torch.long, device=device)
    ordered = sorted(sites, key=lambda item: item.layer)
    loss_sum = 0.0
    routing_state: dict = {}
    with torch.inference_mode():
        for index in range(len(response)):
            history = tokens[:, :len(prefix) + index]
            hooks = [
                (
                    hook_name(site.layer),
                    _governor_intervention(
                        site, history.shape[1] - 1, total_relative_l2, None, routing_state
                    ),
                )
                for site in ordered
            ] if total_relative_l2 > 0 else []
            logits = model.run_with_hooks(
                history,
                attention_mask=torch.ones_like(history, dtype=torch.bool),
                return_type="logits",
                fwd_hooks=hooks,
            )
            loss = functional.cross_entropy(
                logits[:, -1, :].float(), tokens[:, len(prefix) + index], reduction="sum",
            )
            loss_sum += float(loss.cpu())
    return loss_sum, len(response)
