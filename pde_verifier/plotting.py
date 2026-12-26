"""Publication-grade 2-panel convergence and conservation diagnostics plotter.

Uses Matplotlib when available, and falls back to a crisp 2x-supersampled
Pillow rasterizer so plotting works out-of-the-box in minimal CI, Kaggle, and
PhysicsNeMo environments with zero extra dependencies.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

# Colorblind-safe Okabe-Ito inspired palette
_COLORS = {
    "heat": "#0072B2",
    "burgers": "#D55E00",
    "poisson": "#009E73",
    "ref": "#475569",
    "mass_heat": "#0072B2",
    "mass_burgers": "#CC79A7",
    "res_heat": "#009E73",
    "res_burgers": "#D55E00",
}


def _has_matplotlib() -> bool:
    try:
        import matplotlib  # noqa: F401
        return True
    except Exception:
        return False


def _load_font(size: int, bold: bool = False):
    from PIL import ImageFont

    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        ]
    )
    for path in candidates:
        if Path(path).exists():
            return ImageFont.truetype(path, size=size)
    return ImageFont.load_default()


def _format_sci(val: float) -> str:
    if val <= 0.0:
        return "0"
    exp = int(math.floor(math.log10(val)))
    mant = val / (10 ** exp)
    if abs(mant - 1.0) < 1e-2:
        return f"1e{exp}"
    return f"{mant:.0f}e{exp}"


def _draw_rotated_text(base_img, text: str, center_xy: Tuple[int, int], font, fill: str) -> None:
    from PIL import Image, ImageDraw

    tmp = Image.new("RGBA", (1200, 120), (0, 0, 0, 0))
    d = ImageDraw.Draw(tmp)
    bbox = d.textbbox((0, 0), text, font=font)
    tw = bbox[2] - bbox[0]
    th = bbox[3] - bbox[1]
    d.text((20, 20), text, font=font, fill=fill)
    crop = tmp.crop((20 + bbox[0] - 4, 20 + bbox[1] - 4, 20 + bbox[2] + 4, 20 + bbox[3] + 4))
    rot = crop.rotate(90, expand=True)
    px = int(center_xy[0] - rot.width // 2)
    py = int(center_xy[1] - rot.height // 2)
    base_img.paste(rot, (px, py), rot)


def _draw_dashed_line(draw, pts: Sequence[Tuple[float, float]], fill: str, width: int, dash: int = 18, gap: int = 12) -> None:
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        dx = x1 - x0
        dy = y1 - y0
        dist = math.hypot(dx, dy)
        if dist < 1e-6:
            continue
        ux, uy = dx / dist, dy / dist
        pos = 0.0
        while pos < dist:
            seg_end = min(pos + dash, dist)
            draw.line(
                [(x0 + ux * pos, y0 + uy * pos), (x0 + ux * seg_end, y0 + uy * seg_end)],
                fill=fill,
                width=width,
            )
            pos += dash + gap


def _draw_marker(draw, cx: float, cy: float, r: int, shape: str, fill: str, outline: str = "#FFFFFF", width: int = 2) -> None:
    if shape == "circle":
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=width)
    elif shape == "square":
        draw.rectangle([cx - r, cy - r, cx + r, cy + r], fill=fill, outline=outline, width=width)
    elif shape == "diamond":
        draw.polygon([(cx, cy - r - 2), (cx + r + 2, cy), (cx, cy + r + 2), (cx - r - 2, cy)], fill=fill, outline=outline)
    elif shape == "triangle":
        draw.polygon([(cx, cy - r - 2), (cx + r + 2, cy + r), (cx - r - 2, cy + r)], fill=fill, outline=outline)


def _render_with_pillow(summary: Dict[str, Any], output_path: Path) -> Path:
    from PIL import Image, ImageDraw

    # 2x supersampled canvas for anti-aliased lines and crisp typography
    S = 2
    W, H = 1800 * S, 820 * S
    img = Image.new("RGB", (W, H), "#FFFFFF")
    draw = ImageDraw.Draw(img)

    f_title = _load_font(28 * S, bold=True)
    f_sub = _load_font(15 * S, bold=False)
    f_panel = _load_font(19 * S, bold=True)
    f_axis = _load_font(15 * S, bold=True)
    f_tick = _load_font(13 * S, bold=False)
    f_legend = _load_font(12 * S, bold=False)
    f_foot = _load_font(12 * S, bold=False)

    # Subtle header band
    draw.rectangle([0, 0, W, 94 * S], fill="#F8FAFC")
    draw.line([(0, 94 * S), (W, 94 * S)], fill="#E2E8F0", width=2 * S)
    draw.text(
        (56 * S, 20 * S),
        "PDE Reference Solver Verification: Grid Convergence & Conservation Residuals",
        font=f_title,
        fill="#0F172A",
    )
    surr = summary.get("surrogate_benchmark", {})
    sub_text = (
        f"Exact MMS / Cole-Hopf verification  |  1D Heat Crank-Nicolson  |  "
        f"1D Viscous Burgers RK4  |  2D Poisson Red-Black SOR  |  "
        f"Fallback/Active backend: {surr.get('backend', 'numpy_spectral')}"
    )
    draw.text((56 * S, 60 * S), sub_text, font=f_sub, fill="#475569")

    # ------------------------------------------------------------------
    # Panel A (Left): Log-log Grid Convergence
    # ------------------------------------------------------------------
    pa_x0, pa_y0, pa_x1, pa_y1 = 135 * S, 160 * S, 855 * S, 685 * S
    draw.rectangle([pa_x0, pa_y0, pa_x1, pa_y1], fill="#FCFDFF", outline="#94A3B8", width=2 * S)
    draw.text((pa_x0, pa_y0 - 38 * S), "(a) Spatial Grid Convergence (log-log)", font=f_panel, fill="#0F172A")

    conv = summary["convergence"]
    series_a = [
        (
            "heat_1d_cn",
            f"1D Heat CN (order p = {conv['heat_1d_cn']['order']:.2f})",
            _COLORS["heat"],
            "circle",
        ),
        (
            "burgers_1d_rk4",
            f"1D Burgers RK4 vs Cole-Hopf (p = {conv['burgers_1d_rk4']['order']:.2f})",
            _COLORS["burgers"],
            "square",
        ),
        (
            "poisson_2d_sor",
            f"2D Poisson Red-Black SOR (p = {conv['poisson_2d_sor']['order']:.2f})",
            _COLORS["poisson"],
            "triangle",
        ),
    ]

    all_dx = [v for key, _, _, _ in series_a for v in conv[key]["dx"]]
    all_err = [v for key, _, _, _ in series_a for v in conv[key]["rel_l2"]]
    lx_min = math.log10(min(all_dx)) - 0.14
    lx_max = math.log10(max(all_dx)) + 0.14
    ly_min = math.floor(math.log10(min(all_err))) - 0.35
    ly_max = math.ceil(math.log10(max(all_err))) + 0.85  # headroom for clean legend

    def map_a(dx_val: float, err_val: float) -> Tuple[float, float]:
        tx = (math.log10(dx_val) - lx_min) / (lx_max - lx_min)
        ty = (math.log10(err_val) - ly_min) / (ly_max - ly_min)
        return pa_x0 + tx * (pa_x1 - pa_x0), pa_y1 - ty * (pa_y1 - pa_y0)

    # Horizontal gridlines (decades)
    for exp in range(int(math.floor(ly_min)), int(math.ceil(ly_max)) + 1):
        val = 10.0 ** exp
        _, py = map_a(all_dx[0], val)
        if pa_y0 <= py <= pa_y1:
            draw.line([(pa_x0, py), (pa_x1, py)], fill="#E2E8F0", width=S)
            lbl = f"10^{exp}"
            bb = draw.textbbox((0, 0), lbl, font=f_tick)
            draw.text((pa_x0 - (bb[2] - bb[0]) - 12 * S, py - (bb[3] - bb[1]) // 2), lbl, font=f_tick, fill="#334155")

    # Vertical gridlines & tick labels
    xtick_vals = sorted(set(round(v, 5) for v in all_dx))
    # Choose nicely spaced subset so tick labels never crowd
    selected_xticks: List[float] = []
    last_px = -1e9
    for xv in xtick_vals:
        px, _ = map_a(xv, 10.0 ** ly_min)
        if px - last_px >= 78 * S:
            selected_xticks.append(xv)
            last_px = px
    for xv in selected_xticks:
        px, _ = map_a(xv, 10.0 ** ly_min)
        draw.line([(px, pa_y0), (px, pa_y1)], fill="#E2E8F0", width=S)
        draw.line([(px, pa_y1), (px, pa_y1 + 6 * S)], fill="#475569", width=2 * S)
        lbl = f"{xv:.3f}".rstrip("0").rstrip(".")
        bb = draw.textbbox((0, 0), lbl, font=f_tick)
        draw.text((px - (bb[2] - bb[0]) // 2, pa_y1 + 10 * S), lbl, font=f_tick, fill="#334155")

    # Reference O(dx^2) slope line anchored to middle of Heat curve
    h_dx = conv["heat_1d_cn"]["dx"]
    h_err = conv["heat_1d_cn"]["rel_l2"]
    mid_idx = len(h_dx) // 2
    anchor_c = h_err[mid_idx] * 0.42 / (h_dx[mid_idx] ** 2)
    ref_x0, ref_x1 = min(all_dx) * 0.92, max(all_dx) * 1.05
    ref_pts = [map_a(ref_x0, anchor_c * ref_x0 * ref_x0), map_a(ref_x1, anchor_c * ref_x1 * ref_x1)]
    _draw_dashed_line(draw, ref_pts, fill=_COLORS["ref"], width=3 * S, dash=18 * S, gap=12 * S)

    # Plot curves + markers
    for key, _label, color, shape in series_a:
        xs = conv[key]["dx"]
        ys = conv[key]["rel_l2"]
        pts = [map_a(xv, yv) for xv, yv in zip(xs, ys)]
        draw.line(pts, fill=color, width=3 * S)
        for px, py in pts:
            _draw_marker(draw, px, py, r=7 * S, shape=shape, fill=color, outline="#FFFFFF", width=2 * S)

    # Panel A Legend box (inside top-left padded headroom)
    lg_x0, lg_y0 = pa_x0 + 18 * S, pa_y0 + 16 * S
    lg_w, lg_h = 418 * S, 118 * S
    draw.rectangle([lg_x0, lg_y0, lg_x0 + lg_w, lg_y0 + lg_h], fill="#FFFFFF", outline="#CBD5E1", width=2 * S)
    row_y = lg_y0 + 14 * S
    for _key, label, color, shape in series_a:
        draw.line([(lg_x0 + 14 * S, row_y + 8 * S), (lg_x0 + 46 * S, row_y + 8 * S)], fill=color, width=3 * S)
        _draw_marker(draw, lg_x0 + 30 * S, row_y + 8 * S, r=6 * S, shape=shape, fill=color, outline="#FFFFFF", width=S)
        draw.text((lg_x0 + 58 * S, row_y - 1 * S), label, font=f_legend, fill="#0F172A")
        row_y += 26 * S
    _draw_dashed_line(draw, [(lg_x0 + 14 * S, row_y + 8 * S), (lg_x0 + 46 * S, row_y + 8 * S)], fill=_COLORS["ref"], width=3 * S, dash=9 * S, gap=6 * S)
    draw.text((lg_x0 + 58 * S, row_y - 1 * S), "Reference slope O(dx^2)", font=f_legend, fill="#334155")

    # Axis titles for Panel A
    lbl_xa = "Grid Spacing dx (log10 scale)"
    bb_xa = draw.textbbox((0, 0), lbl_xa, font=f_axis)
    draw.text(((pa_x0 + pa_x1 - (bb_xa[2] - bb_xa[0])) // 2, pa_y1 + 42 * S), lbl_xa, font=f_axis, fill="#0F172A")
    _draw_rotated_text(img, "Relative L2 Error (log10 scale)", (46 * S, (pa_y0 + pa_y1) // 2), f_axis, "#0F172A")

    # ------------------------------------------------------------------
    # Panel B (Right): PDE Operator Residual & Mass Conservation Drift
    # ------------------------------------------------------------------
    pb_x0, pb_y0, pb_x1, pb_y1 = 1010 * S, 160 * S, 1730 * S, 685 * S
    draw.rectangle([pb_x0, pb_y0, pb_x1, pb_y1], fill="#FCFDFF", outline="#94A3B8", width=2 * S)
    draw.text((pb_x0, pb_y0 - 38 * S), "(b) Discrete PDE Residual & Mass Drift vs. Time", font=f_panel, fill="#0F172A")

    traj = summary["trajectories"]
    t_heat = traj["heat_neumann"]["t"]
    t_burg = traj["burgers_periodic"]["t"]
    res_heat = [max(v, 1e-16) for v in traj["heat_neumann"]["residual_l2"]]
    res_burg = [max(v, 1e-16) for v in traj["burgers_periodic"]["residual_l2"]]
    mass_heat = [max(v, 1e-16) for v in traj["heat_neumann"]["mass_rel_drift"]]
    mass_burg = [max(v, 1e-16) for v in traj["burgers_periodic"]["mass_rel_drift"]]

    t_max = max(max(t_heat), max(t_burg))
    by_min, by_max = -16.5, -1.0  # room above curves for legend + clear decade ticks

    def map_b(tv: float, yv: float) -> Tuple[float, float]:
        tx = tv / max(t_max, 1e-12)
        ty = (math.log10(max(yv, 1e-16)) - by_min) / (by_max - by_min)
        return pb_x0 + tx * (pb_x1 - pb_x0), pb_y1 - ty * (pb_y1 - pb_y0)

    # Horizontal gridlines for Panel B (every 2 decades)
    for exp in range(-16, 0, 2):
        _, py = map_b(0.0, 10.0 ** exp)
        if pb_y0 <= py <= pb_y1:
            draw.line([(pb_x0, py), (pb_x1, py)], fill="#E2E8F0", width=S)
            lbl = f"10^{exp}"
            bb = draw.textbbox((0, 0), lbl, font=f_tick)
            draw.text((pb_x0 - (bb[2] - bb[0]) - 12 * S, py - (bb[3] - bb[1]) // 2), lbl, font=f_tick, fill="#334155")

    # Vertical gridlines
    for frac in (0.0, 0.25, 0.5, 0.75, 1.0):
        tv = frac * t_max
        px, _ = map_b(tv, 1e-16)
        draw.line([(px, pb_y0), (px, pb_y1)], fill="#E2E8F0", width=S)
        draw.line([(px, pb_y1), (px, pb_y1 + 6 * S)], fill="#475569", width=2 * S)
        lbl = f"{tv:.2f}"
        bb = draw.textbbox((0, 0), lbl, font=f_tick)
        draw.text((px - (bb[2] - bb[0]) // 2, pb_y1 + 10 * S), lbl, font=f_tick, fill="#334155")

    # Conservation tolerance guide line (1e-12)
    tol_y = map_b(0.0, 1e-12)[1]
    _draw_dashed_line(draw, [(pb_x0, tol_y), (pb_x1, tol_y)], fill="#64748B", width=2 * S, dash=14 * S, gap=10 * S)
    draw.text((pb_x1 - 210 * S, tol_y - 21 * S), "1e-12 conservation floor", font=f_legend, fill="#475569")

    # Draw trajectories
    curves_b = [
        (t_burg, res_burg, _COLORS["res_burgers"], "1D Burgers RK4 residual (midpoint L2)"),
        (t_heat, res_heat, _COLORS["res_heat"], "1D Heat CN residual (discrete operator L2)"),
        (t_burg, mass_burg, _COLORS["mass_burgers"], "1D Burgers mass drift |dM|/M0 (conservative)"),
        (t_heat, mass_heat, _COLORS["mass_heat"], "1D Heat mass drift |dM|/M0 (Neumann)"),
    ]
    for ts, ys, color, _label in curves_b:
        pts = [map_b(tv, yv) for tv, yv in zip(ts, ys)]
        draw.line(pts, fill=color, width=3 * S)
        step = max(1, len(pts) // 8)
        for i in range(0, len(pts), step):
            _draw_marker(draw, pts[i][0], pts[i][1], r=4 * S, shape="circle", fill=color, outline="#FFFFFF", width=S)

    # Panel B Legend (top-right inside padded headroom above max curve)
    lb_x0, lb_y0 = pb_x0 + 18 * S, pb_y0 + 16 * S
    lb_w, lb_h = 468 * S, 118 * S
    draw.rectangle([lb_x0, lb_y0, lb_x0 + lb_w, lb_y0 + lb_h], fill="#FFFFFF", outline="#CBD5E1", width=2 * S)
    row_y = lb_y0 + 14 * S
    for _ts, _ys, color, label in curves_b:
        draw.line([(lb_x0 + 14 * S, row_y + 8 * S), (lb_x0 + 46 * S, row_y + 8 * S)], fill=color, width=3 * S)
        draw.text((lb_x0 + 58 * S, row_y - 1 * S), label, font=f_legend, fill="#0F172A")
        row_y += 26 * S

    lbl_xb = "Simulation Time t"
    bb_xb = draw.textbbox((0, 0), lbl_xb, font=f_axis)
    draw.text(((pb_x0 + pb_x1 - (bb_xb[2] - bb_xb[0])) // 2, pb_y1 + 42 * S), lbl_xb, font=f_axis, fill="#0F172A")
    _draw_rotated_text(img, "Residual / Relative Drift (log10)", (922 * S, (pb_y0 + pb_y1) // 2), f_axis, "#0F172A")

    # Footer strip with exact measured summary
    draw.line([(0, 766 * S), (W, 766 * S)], fill="#E2E8F0", width=2 * S)
    dim_ok = sum(1 for v in summary["dimensional_checks"].values() if v["consistent"])
    dim_tot = len(summary["dimensional_checks"])
    foot = (
        f"physicsnemo-pde-verifier v1.0.0  |  SI Dimensional Audits: {dim_ok}/{dim_tot} PASS  |  "
        f"Surrogate ({surr.get('backend', 'n/a')}): val_loss {surr.get('val_loss_initial', 0):.4g} -> "
        f"{surr.get('val_loss_final', 0):.4g} (-{surr.get('val_loss_reduction_pct', 0):.1f}%)  |  "
        f"Seeded deterministic benchmark"
    )
    draw.text((56 * S, 780 * S), foot, font=f_foot, fill="#475569")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    final = img.resize((1800, 820), resample=Image.Resampling.LANCZOS)
    final.save(output_path, format="PNG", optimize=True)
    return output_path


def _render_with_matplotlib(summary: Dict[str, Any], output_path: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    conv = summary["convergence"]
    traj = summary["trajectories"]
    surr = summary.get("surrogate_benchmark", {})

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Panel (a)
    for key, label, color, marker in [
        ("heat_1d_cn", f"1D Heat CN (p={conv['heat_1d_cn']['order']:.2f})", _COLORS["heat"], "o"),
        ("burgers_1d_rk4", f"1D Burgers RK4 (p={conv['burgers_1d_rk4']['order']:.2f})", _COLORS["burgers"], "s"),
        ("poisson_2d_sor", f"2D Poisson SOR (p={conv['poisson_2d_sor']['order']:.2f})", _COLORS["poisson"], "^"),
    ]:
        ax1.loglog(conv[key]["dx"], conv[key]["rel_l2"], color=color, marker=marker, lw=2.0, ms=6, label=label)

    h_dx = np.asarray(conv["heat_1d_cn"]["dx"])
    h_err = np.asarray(conv["heat_1d_cn"]["rel_l2"])
    mid = len(h_dx) // 2
    ref_y = h_err[mid] * 0.42 * (h_dx / h_dx[mid]) ** 2
    ax1.loglog(h_dx, ref_y, "--", color=_COLORS["ref"], lw=1.6, label=r"Reference $O(\Delta x^2)$")
    ax1.set_title("(a) Spatial Grid Convergence (log-log)", fontweight="bold")
    ax1.set_xlabel(r"Grid Spacing $\Delta x$")
    ax1.set_ylabel(r"Relative $L^2$ Error")
    ax1.grid(True, which="both", alpha=0.25)
    ax1.legend(loc="upper left", fontsize=8.5, frameon=True)

    # Panel (b)
    ax2.semilogy(traj["burgers_periodic"]["t"], np.maximum(traj["burgers_periodic"]["residual_l2"], 1e-16), color=_COLORS["res_burgers"], lw=2.0, label="1D Burgers RK4 residual")
    ax2.semilogy(traj["heat_neumann"]["t"], np.maximum(traj["heat_neumann"]["residual_l2"], 1e-16), color=_COLORS["res_heat"], lw=2.0, label="1D Heat CN residual")
    ax2.semilogy(traj["burgers_periodic"]["t"], np.maximum(traj["burgers_periodic"]["mass_rel_drift"], 1e-16), color=_COLORS["mass_burgers"], lw=2.0, label="1D Burgers mass drift")
    ax2.semilogy(traj["heat_neumann"]["t"], np.maximum(traj["heat_neumann"]["mass_rel_drift"], 1e-16), color=_COLORS["mass_heat"], lw=2.0, label="1D Heat Neumann mass drift")
    ax2.axhline(1e-12, ls="--", color="#64748B", lw=1.2, label="1e-12 floor")
    ax2.set_ylim(1e-16, 1e-1)
    ax2.set_title("(b) Discrete PDE Residual & Mass Drift vs. Time", fontweight="bold")
    ax2.set_xlabel("Simulation Time t")
    ax2.set_ylabel("Residual / Relative Drift")
    ax2.grid(True, which="both", alpha=0.25)
    ax2.legend(loc="upper left", fontsize=8.5, frameon=True)

    fig.suptitle(
        f"physicsnemo-pde-verifier v1.0.0  |  Surrogate ({surr.get('backend', 'n/a')}): "
        f"val_loss -{surr.get('val_loss_reduction_pct', 0):.1f}%",
        fontsize=12,
        fontweight="bold",
        y=0.98,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path


def render_convergence_conservation_plot(
    summary: Dict[str, Any],
    output_path: str | Path,
    prefer_matplotlib: bool = True,
) -> Path:
    """Save the 2-panel verification PNG using Matplotlib or Pillow fallback."""
    out = Path(output_path)
    if prefer_matplotlib and _has_matplotlib():
        return _render_with_matplotlib(summary, out)
    return _render_with_pillow(summary, out)
