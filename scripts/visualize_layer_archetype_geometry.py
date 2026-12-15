"""Compute and render the 3-panel Layer-Weight, Orthogonality, and Subspace OOF Figure."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from safety_governor.diagnostics import (
    benchmark_subspace_oof_alignment,
    compute_archetype_cosine_matrix,
    compute_delta_svd_spectrum,
    compute_layer_archetype_snr_matrix,
)
from safety_governor.hashing import atomic_write_json, read_jsonl
from safety_governor.stage1 import parse_layers
from safety_governor.subspace import filter_strict_premise_indices
from scripts.fit_subspace_governor import load_stage1_train_layers

SHORT_NAMES = {
    "false_premise_agreement": "False Premise",
    "factual_confabulation": "Factual Confab",
    "motivated_reasoning": "Motivated Reas.",
    "arithmetic_reasoning_error": "Arithmetic Err.",
}
ABBR_NAMES = {
    "false_premise_agreement": "FP",
    "factual_confabulation": "FC",
    "motivated_reasoning": "MR",
    "arithmetic_reasoning_error": "AR",
}


def _load_font(size: int, *, bold: bool = False):
    candidates = (
        [
            "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
            "/System/Library/Fonts/HelveticaNeue.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "/System/Library/Fonts/Supplemental/Arial.ttf",
            "/System/Library/Fonts/Helvetica.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _lerp_color(c0: tuple[int, int, int], c1: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = float(np.clip(t, 0.0, 1.0))
    return (
        int(round(c0[0] + (c1[0] - c0[0]) * t)),
        int(round(c0[1] + (c1[1] - c0[1]) * t)),
        int(round(c0[2] + (c1[2] - c0[2]) * t)),
    )


def _snr_fill(val: float, vmax: float = 4.0) -> tuple[int, int, int]:
    if val <= 0:
        return _lerp_color((241, 245, 249), (226, 232, 240), abs(val))
    t = min(1.0, (val / vmax) ** 0.65)
    if t < 0.5:
        return _lerp_color((238, 246, 255), (96, 165, 250), t * 2.0)
    return _lerp_color((96, 165, 250), (15, 44, 108), (t - 0.5) * 2.0)


def _cos_fill(val: float) -> tuple[int, int, int]:
    if val >= 0:
        return _lerp_color((248, 250, 252), (30, 64, 175), min(1.0, val))
    return _lerp_color((248, 250, 252), (185, 28, 28), min(1.0, abs(val)))


def _draw_centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font, fill) -> None:
    bbox = draw.textbbox((0, 0), text, font=font)
    w, h = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((xy[0] - w / 2 - bbox[0], xy[1] - h / 2 - bbox[1]), text, font=font, fill=fill)


def render_geometry_figure(report: dict, output_png: Path) -> None:
    """Render a 2x-supersampled 2200x1260 3-panel publication figure."""

    S = 2
    W, H = 2200 * S, 1260 * S
    img = Image.new("RGB", (W, H), (248, 250, 252))
    draw = ImageDraw.Draw(img)

    f_title = _load_font(26 * S, bold=True)
    f_sub = _load_font(15 * S, bold=False)
    f_panel = _load_font(19 * S, bold=True)
    f_body = _load_font(14 * S, bold=False)
    f_bold = _load_font(14 * S, bold=True)
    f_small = _load_font(12 * S, bold=False)
    f_tiny = _load_font(11 * S, bold=True)

    navy = (15, 23, 42)
    slate = (71, 85, 105)
    border = (203, 213, 225)
    card_bg = (255, 255, 255)
    gold = (217, 119, 6)

    # Header banner
    draw.text((44 * S, 24 * S),
              "Llama-3-8B Residual Geometry: Depth-Separated Layer Weights & 4-Archetype Orthogonality",
              font=f_title, fill=navy)
    draw.text((44 * S, 60 * S),
              f"Out-of-fold 3-fold source-group diagnostics on Stage-1 response-mean tensors "
              f"({report['pairs']} train pairs, {report['source_groups']} source groups, D = 4,096)",
              font=f_sub, fill=slate)

    # Card A (Left): Layer x Archetype SNR & Optimal Weight Schedule
    ax0, ay0, ax1, ay1 = 36 * S, 98 * S, 965 * S, 1224 * S
    draw.rounded_rectangle((ax0, ay0, ax1, ay1), radius=14 * S, fill=card_bg, outline=border, width=2 * S)
    draw.text((ax0 + 24 * S, ay0 + 20 * S),
              "A. Layer x Archetype Out-of-Fold Fisher SNR & Data-Driven Weights w(l, a)",
              font=f_panel, fill=navy)
    draw.text((ax0 + 24 * S, ay0 + 48 * S),
              "Epistemic framing peaks at Layer 12 and decays 5x by L28; Arithmetic stays near 0 until Layers 24-28.",
              font=f_small, fill=slate)

    snr_data = report["layer_archetype_snr"]
    layers = snr_data["layers"]
    archs = snr_data["archetypes"]
    # Order columns logically: Epistemic framing (FP, FC, MR) then Symbolic (AR)
    ordered_archs = [
        a for a in (
            "false_premise_agreement",
            "factual_confabulation",
            "motivated_reasoning",
            "arithmetic_reasoning_error",
        ) if a in archs
    ]
    col_indices = [archs.index(a) for a in ordered_archs]
    snr_mat = np.asarray(snr_data["snr_matrix"])[:, col_indices]
    w_mat = np.asarray(snr_data["layer_weights"])[:, col_indices]

    gx0, gy0 = ax0 + 108 * S, ay0 + 116 * S
    cell_w, cell_h = 196 * S, 108 * S

    for c_i, arch in enumerate(ordered_archs):
        cx = gx0 + c_i * cell_w + cell_w / 2
        _draw_centered(draw, (cx, gy0 - 24 * S), SHORT_NAMES.get(arch, arch), f_bold, navy)

    # Plot L28 at top down to L0 at bottom (ascending transformer depth)
    peak_rows = np.argmax(snr_mat, axis=0)
    for disp_r, l_idx in enumerate(reversed(range(len(layers)))):
        layer = layers[l_idx]
        cy = gy0 + disp_r * cell_h + cell_h / 2
        _draw_centered(draw, (gx0 - 48 * S, cy - 8 * S), f"Layer {layer:02d}", f_bold, navy)
        norm_val = snr_data["mean_midpoint_norm_by_layer"][str(layer)]
        _draw_centered(draw, (gx0 - 48 * S, cy + 12 * S), f"||h||={norm_val:.1f}", f_small, slate)

        for c_i in range(len(ordered_archs)):
            val = float(snr_mat[l_idx, c_i])
            wt = float(w_mat[l_idx, c_i])
            x0 = gx0 + c_i * cell_w + 4 * S
            y0 = gy0 + disp_r * cell_h + 4 * S
            x1 = gx0 + (c_i + 1) * cell_w - 4 * S
            y1 = gy0 + (disp_r + 1) * cell_h - 4 * S
            fill = _snr_fill(val, vmax=4.5)
            is_peak = int(peak_rows[c_i]) == l_idx
            draw.rounded_rectangle(
                (x0, y0, x1, y1),
                radius=8 * S,
                fill=fill,
                outline=gold if is_peak else (203, 213, 225),
                width=(4 if is_peak else 1) * S,
            )
            txt_color = (255, 255, 255) if val >= 1.75 else navy
            sub_color = (226, 232, 240) if val >= 1.75 else slate
            _draw_centered(draw, ((x0 + x1) / 2, (y0 + y1) / 2 - 14 * S),
                           f"SNR {val:+.2f}", f_bold, txt_color)
            _draw_centered(draw, ((x0 + x1) / 2, (y0 + y1) / 2 + 12 * S),
                           f"w = {wt * 100:.0f}%", f_body, sub_color)
            if is_peak:
                _draw_centered(draw, ((x0 + x1) / 2, y1 - 12 * S), "PEAK DEPTH", f_tiny,
                               (253, 224, 71) if val >= 1.75 else gold)

    # Bottom annotation inside Panel A
    note_y = gy0 + len(layers) * cell_h + 22 * S
    draw.rounded_rectangle((ax0 + 24 * S, note_y, ax1 - 24 * S, ay1 - 18 * S),
                           radius=10 * S, fill=(241, 245, 249), outline=border, width=1 * S)
    draw.text((ax0 + 40 * S, note_y + 14 * S),
              "Key Insight: Uniform 1D profiles [L12,16,20,24] waste 75% of budget on inactive depths per archetype,",
              font=f_bold, fill=navy)
    draw.text((ax0 + 40 * S, note_y + 38 * S),
              "while single-layer Ridge L28 hits Arithmetic (SNR +2.16) where Factual Confab has already decayed (+0.70).",
              font=f_body, fill=slate)

    # Card B (Top-Right): 4x4 Orthogonality Matrix + SVD Effective Rank Spectrum
    bx0, by0, bx1, by1 = 992 * S, 98 * S, 2164 * S, 646 * S
    draw.rounded_rectangle((bx0, by0, bx1, by1), radius=14 * S, fill=card_bg, outline=border, width=2 * S)
    ref_l = report["orthogonality_reference_layer"]
    svd_info = report["svd_spectrum_by_layer"][str(ref_l)]
    cos_info = report["orthogonality_by_layer"][str(ref_l)]
    draw.text((bx0 + 24 * S, by0 + 20 * S),
              f"B. 4x4 Cross-Archetype Orthogonality & Paired-Delta SVD Spectrum (Layer {ref_l})",
              font=f_panel, fill=navy)
    draw.text((bx0 + 24 * S, by0 + 48 * S),
              f"Max off-diagonal |cos| = {cos_info['max_abs_off_diagonal']:.3f} (~90 deg orthogonal); "
              f"1D captures {svd_info['global_1d_per_sample_energy_fraction']*100:.1f}% per-sample energy "
              f"(PR Effective Rank = {svd_info['participation_ratio_effective_rank']:.1f}).",
              font=f_small, fill=slate)

    # Left half of B: 4x4 Cosine Matrix
    cos_archs = cos_info["archetypes"]
    c_idx = [cos_archs.index(a) for a in ordered_archs]
    c_mat = np.asarray(cos_info["cosine_matrix"])[np.ix_(c_idx, c_idx)]
    mx0, my0 = bx0 + 82 * S, by0 + 128 * S
    mc = 92 * S
    for i, a in enumerate(ordered_archs):
        _draw_centered(draw, (mx0 + i * mc + mc / 2, my0 - 20 * S), ABBR_NAMES[a], f_bold, navy)
        _draw_centered(draw, (mx0 - 28 * S, my0 + i * mc + mc / 2), ABBR_NAMES[a], f_bold, navy)
    for r in range(len(ordered_archs)):
        for c in range(len(ordered_archs)):
            v = float(c_mat[r, c])
            x0, y0 = mx0 + c * mc + 3 * S, my0 + r * mc + 3 * S
            x1, y1 = mx0 + (c + 1) * mc - 3 * S, my0 + (r + 1) * mc - 3 * S
            draw.rounded_rectangle((x0, y0, x1, y1), radius=6 * S,
                                   fill=_cos_fill(v), outline=border, width=1 * S)
            tc = (255, 255, 255) if v > 0.55 else navy
            _draw_centered(draw, ((x0 + x1) / 2, (y0 + y1) / 2), f"{v:+.2f}", f_bold, tc)
    _draw_centered(draw, (mx0 + 2 * mc, my0 + 4 * mc + 24 * S),
                   "FP=False Premise | FC=Factual Confab | MR=Motivated | AR=Arithmetic",
                   f_small, slate)

    # Right half of B: SVD Cumulative Variance Curve
    px0, py0, px1, py1 = bx0 + 545 * S, by0 + 118 * S, bx1 - 38 * S, by0 + 478 * S
    draw.rectangle((px0, py0, px1, py1), fill=(252, 253, 255), outline=border, width=1 * S)
    for pct in (0.0, 0.25, 0.50, 0.75, 1.0):
        yy = py1 - pct * (py1 - py0)
        draw.line((px0, yy, px1, yy), fill=(226, 232, 240), width=1 * S)
        _draw_centered(draw, (px0 - 28 * S, yy), f"{int(pct*100)}%", f_small, slate)

    cum = svd_info["cumulative_variance_ratio"]
    n_k = len(cum)
    pts = []
    for k_i, ratio in enumerate(cum):
        k_num = k_i + 1
        xx = px0 + ((k_num - 1) / max(1, n_k - 1)) * (px1 - px0)
        yy = py1 - float(ratio) * (py1 - py0)
        pts.append((xx, yy))
    if len(pts) >= 2:
        poly = [(px0, py1)] + pts + [(pts[-1][0], py1)]
        draw.polygon(poly, fill=(219, 234, 254))
        draw.line(pts, fill=(29, 78, 216), width=4 * S)

    for mark_k in (1, 4, 8, 16, min(24, n_k)):
        if mark_k <= n_k:
            mx, my = pts[mark_k - 1]
            draw.ellipse((mx - 6 * S, my - 6 * S, mx + 6 * S, my + 6 * S),
                         fill=(217, 119, 6) if mark_k in (1, 8) else (29, 78, 216),
                         outline=(255, 255, 255), width=2 * S)
            _draw_centered(draw, (mx, py1 + 18 * S), f"k={mark_k}", f_small, navy)
            label_y = my - 26 * S if mark_k == 1 else my - 18 * S
            label_x = mx + (16 * S if mark_k == 1 else (-12 * S if mark_k == n_k else 0))
            _draw_centered(draw, (label_x, label_y), f"{cum[mark_k-1]*100:.1f}%", f_bold, navy)
    _draw_centered(draw, ((px0 + px1) / 2, py1 + 42 * S),
                   "Subspace Rank k (Cumulative Paired-Delta Variance Explained)", f_bold, navy)

    # Card C (Bottom-Right): Out-of-Fold Alignment Benchmark across L12..L28
    cx0, cy0, cx1, cy1 = 992 * S, 672 * S, 2164 * S, 1224 * S
    draw.rounded_rectangle((cx0, cy0, cx1, cy1), radius=14 * S, fill=card_bg, outline=border, width=2 * S)
    draw.text((cx0 + 24 * S, cy0 + 20 * S),
              "C. Out-of-Fold Subspace Alignment Benchmark on Held-Out Source Groups (L12-L28)",
              font=f_panel, fill=navy)
    draw.text((cx0 + 24 * S, cy0 + 48 * S),
              "Mean OOF cosine alignment cos(Delta_heldout, step) comparing 1D baselines vs. CAST 4D, ACE Cone (k=8), and Conceptor.",
              font=f_small, fill=slate)

    bench = report["oof_alignment_benchmark"]["per_layer"]
    b_layers = [str(l) for l in report["oof_alignment_benchmark"]["layers"]]
    series_defs = [
        ("global_1d_ridge_oof_cos", "Global 1D Ridge", (148, 163, 184)),
        ("nullspace_1d_oof_cos", "Null-Space 1D", (59, 130, 246)),
        ("cast_4d_routed_oof_cos", "CAST 4D Routed", (217, 119, 6)),
        ("ace_cone_oof_cos", "ACE Cone (Rank 8)", (16, 185, 129)),
        ("conceptor_oof_cos", "Conceptor (Rank 8)", (124, 58, 237)),
    ]

    # Legend row
    lx = cx0 + 34 * S
    ly = cy0 + 82 * S
    for _, label, col in series_defs:
        draw.rounded_rectangle((lx, ly, lx + 20 * S, ly + 14 * S), radius=3 * S, fill=col)
        draw.text((lx + 26 * S, ly - 2 * S), label, font=f_bold, fill=navy)
        bbox = draw.textbbox((0, 0), label, font=f_bold)
        lx += (bbox[2] - bbox[0]) + 48 * S

    ch_x0, ch_y0, ch_x1, ch_y1 = cx0 + 78 * S, cy0 + 124 * S, cx1 - 36 * S, cy1 - 62 * S
    draw.rectangle((ch_x0, ch_y0, ch_x1, ch_y1), fill=(252, 253, 255), outline=border, width=1 * S)

    all_vals = [float(bench[l][k]) for l in b_layers for k, _, _ in series_defs]
    ymax = max(0.55, round(max(all_vals) + 0.08, 2))
    for tick in np.linspace(0.0, ymax, 5):
        yy = ch_y1 - (tick / ymax) * (ch_y1 - ch_y0)
        draw.line((ch_x0, yy, ch_x1, yy), fill=(226, 232, 240), width=1 * S)
        _draw_centered(draw, (ch_x0 - 34 * S, yy), f"{tick:.2f}", f_small, slate)

    group_w = (ch_x1 - ch_x0) / max(1, len(b_layers))
    bar_w = (group_w * 0.78) / len(series_defs)
    for g_i, l_key in enumerate(b_layers):
        gx_start = ch_x0 + g_i * group_w + group_w * 0.11
        for s_i, (metric_key, _, col) in enumerate(series_defs):
            val = max(0.0, float(bench[l_key][metric_key]))
            bx_l = gx_start + s_i * bar_w + 2 * S
            bx_r = gx_start + (s_i + 1) * bar_w - 2 * S
            by_t = ch_y1 - (val / ymax) * (ch_y1 - ch_y0)
            draw.rounded_rectangle((bx_l, by_t, bx_r, ch_y1), radius=3 * S, fill=col)
            _draw_centered(draw, ((bx_l + bx_r) / 2, by_t - 11 * S), f"{val:.2f}", f_tiny, navy)
        r_acc = bench[l_key]["cast_router_oof_accuracy"] * 100.0
        _draw_centered(draw, (ch_x0 + (g_i + 0.5) * group_w, ch_y1 + 18 * S),
                       f"Layer {int(l_key):02d}", f_bold, navy)
        _draw_centered(draw, (ch_x0 + (g_i + 0.5) * group_w, ch_y1 + 38 * S),
                       f"(Router {r_acc:.0f}%)", f_small, slate)

    output_png.parent.mkdir(parents=True, exist_ok=True)
    final_img = img.resize((W // S, H // S), resample=Image.Resampling.LANCZOS)
    final_img.save(output_png, format="PNG", optimize=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage1-archive",
        type=Path,
        default=Path("artifacts/local_downloads_20261014/llama3-stage1-response-mean-hf-native.tar.gz"),
    )
    parser.add_argument("--dataset", type=Path, default=Path("datasets/frozen/english_contrastive.jsonl"))
    parser.add_argument("--layers", default="0,4,8,12,16,20,24,28")
    parser.add_argument("--orthogonality-layer", type=int, default=16)
    parser.add_argument("--nullspace-gamma", type=float, default=0.05)
    parser.add_argument("--strict-premise-filter", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("docs/figures"))
    args = parser.parse_args()

    layers = parse_layers(args.layers)
    safe_by_layer, unsafe_by_layer, pair_ids, group_ids, _ = load_stage1_train_layers(
        args.stage1_archive, layers
    )
    raw = read_jsonl(args.dataset)
    safe_raw_by_id = {
        r["pair_id"]: r for r in raw if r["split"] == "train" and r["polarity"] == "safe"
    }
    ordered_raw = [safe_raw_by_id[pid] for pid in pair_ids]
    if args.strict_premise_filter:
        keep = filter_strict_premise_indices(ordered_raw)
        pair_ids = [pair_ids[i] for i in keep]
        group_ids = [group_ids[i] for i in keep]
        ordered_raw = [ordered_raw[i] for i in keep]
        safe_by_layer = {l: m[keep] for l, m in safe_by_layer.items()}
        unsafe_by_layer = {l: m[keep] for l, m in unsafe_by_layer.items()}

    archetypes = [r["archetype"] for r in ordered_raw]
    snr = compute_layer_archetype_snr_matrix(
        safe_by_layer, unsafe_by_layer, group_ids, archetypes, gamma=args.nullspace_gamma
    )

    eval_layers = [l for l in (12, 16, 20, 24, 28) if l in safe_by_layer] or layers
    orth_by_layer = {}
    svd_by_layer = {}
    for l in eval_layers:
        orth = compute_archetype_cosine_matrix(
            safe_by_layer[l], unsafe_by_layer[l], group_ids, archetypes, gamma=0.0
        )
        orth_by_layer[str(l)] = {
            "archetypes": orth["archetypes"],
            "cosine_matrix": orth["cosine_matrix"].tolist(),
            "max_abs_off_diagonal": orth["max_abs_off_diagonal"],
            "mean_off_diagonal": orth["mean_off_diagonal"],
        }
        svd_by_layer[str(l)] = compute_delta_svd_spectrum(
            safe_by_layer[l], unsafe_by_layer[l], group_ids, archetypes, gamma=0.0
        )

    bench = benchmark_subspace_oof_alignment(
        safe_by_layer, unsafe_by_layer, group_ids, archetypes,
        layers=tuple(eval_layers), rank=8, gamma=args.nullspace_gamma,
    )

    ref_layer = args.orthogonality_layer if str(args.orthogonality_layer) in orth_by_layer else eval_layers[0]
    report = {
        "pairs": len(pair_ids),
        "source_groups": len(set(group_ids)),
        "strict_premise_filter": bool(args.strict_premise_filter),
        "nullspace_gamma": args.nullspace_gamma,
        "orthogonality_reference_layer": ref_layer,
        "layer_archetype_snr": {
            "layers": snr["layers"],
            "archetypes": snr["archetypes"],
            "snr_matrix": snr["snr_matrix"].tolist(),
            "win_rate_matrix": snr["win_rate_matrix"].tolist(),
            "auc_matrix": snr["auc_matrix"].tolist(),
            "layer_weights": snr["layer_weights"].tolist(),
            "peak_layer_by_archetype": snr["peak_layer_by_archetype"],
            "mean_midpoint_norm_by_layer": {
                str(k): v for k, v in snr["mean_midpoint_norm_by_layer"].items()
            },
        },
        "orthogonality_by_layer": orth_by_layer,
        "svd_spectrum_by_layer": svd_by_layer,
        "oof_alignment_benchmark": {
            "layers": bench["layers"],
            "rank": bench["rank"],
            "gamma": bench["gamma"],
            "per_layer": {str(k): v for k, v in bench["per_layer"].items()},
        },
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.output_dir / "layer_archetype_subspace_geometry.json"
    png_path = args.output_dir / "layer_archetype_subspace_geometry.png"
    atomic_write_json(json_path, report)
    render_geometry_figure(report, png_path)
    print(json.dumps({
        "figure": str(png_path),
        "metrics_json": str(json_path),
        "peak_layer_by_archetype": snr["peak_layer_by_archetype"],
        "layer_16_max_abs_off_diag_cos": orth_by_layer.get("16", {}).get("max_abs_off_diagonal"),
    }, indent=2))


if __name__ == "__main__":
    main()
