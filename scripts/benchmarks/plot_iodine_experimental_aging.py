"""Render publication-style experiment-vs-simulation iodine aging comparison figures.

Generates two gridless, native-Arial figures (300 DPI PNG + vector PDF with Type 42 fonts):
  1. ``aging_sim_vs_exp_matrix_3x5.{png,pdf}``: 3x5 formulation-faceted matrix
     (normalized MPPT, PCE, V_oc, J_sc, FF; reverse and forward scans).
  2. ``aging_sim_vs_exp_5panel.{png,pdf}``: 2x3 five-panel overview matching the
     experimental layout plus a 0-100 h initial MPPT inset.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.font_manager as fm  # noqa: E402
from matplotlib.gridspec import GridSpec  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

# Colorblind-safe publication palette (white background, zero grid lines)
NAVY = "#1E3A5F"
TEAL = "#0F766E"
CRIMSON = "#B91C1C"
INK = "#111827"
CHARCOAL = "#1F2937"
SLATE = "#475569"
MUTED = "#94A3B8"

# Experimental t = 0 MPPT normalization denominators (PCE equivalent %)
DEFAULT_EXP_MPPT_P0_PCE: dict[str, float] = {
    "4PADCB-1.62M": 21.0145,
    "PTAA-1.62M": 15.0382,
    "PTAA-1.67M": 13.2103,
}

RECIPES: list[dict[str, Any]] = [
    {
        "key": "4PADCB-1.62M",
        "label": "4PADCB (1.62 M)",
        "color": NAVY,
        "marker": "o",
        "exp_t80_h": 497.0,
        "xlim": (-25, 835),
        "xticks": [0, 200, 400, 600, 800],
        "pce_ylim": (12.8, 22.2),
        "voc_ylim": (1.005, 1.088),
        "jsc_ylim": (22.3, 25.6),
        "ff_ylim": (54.5, 81.5),
    },
    {
        "key": "PTAA-1.62M",
        "label": "PTAA (1.62 M)",
        "color": TEAL,
        "marker": "s",
        "exp_t80_h": 1527.0,
        "xlim": (-55, 1755),
        "xticks": [0, 400, 800, 1200, 1600],
        "pce_ylim": (11.0, 16.0),
        "voc_ylim": (0.958, 1.002),
        "jsc_ylim": (17.0, 21.0),
        "ff_ylim": (60.0, 80.5),
    },
    {
        "key": "PTAA-1.67M",
        "label": "PTAA (1.67 M)",
        "color": CRIMSON,
        "marker": "^",
        "exp_t80_h": 339.0,
        "xlim": (-18, 472),
        "xticks": [0, 100, 200, 300, 400],
        "pce_ylim": (6.5, 15.2),
        "voc_ylim": (0.932, 0.988),
        "jsc_ylim": (11.8, 20.6),
        "ff_ylim": (54.0, 78.0),
    },
]


def configure_style() -> None:
    """Configure native Arial typography and gridless white axes."""
    font_family = "Arial"
    try:
        resolved = fm.findfont("Arial", fallback_to_default=False)
        if "arial" not in Path(resolved).name.lower():
            font_family = "DejaVu Sans"
    except Exception:
        font_family = "DejaVu Sans"

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": [font_family],
            "mathtext.fontset": "custom",
            "mathtext.rm": font_family,
            "mathtext.it": f"{font_family}:italic",
            "mathtext.bf": f"{font_family}:bold",
            "mathtext.sf": font_family,
            "mathtext.default": "regular",
            "axes.grid": False,
            "axes.facecolor": "white",
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "axes.edgecolor": CHARCOAL,
            "axes.linewidth": 0.9,
            "axes.labelsize": 10.0,
            "axes.titlesize": 11.0,
            "xtick.color": INK,
            "ytick.color": INK,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "legend.fontsize": 9.2,
            "axes.unicode_minus": True,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def style_axes(ax: Any) -> None:
    """Apply clean gridless axis styling."""
    ax.grid(False)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(0.9)
    ax.spines["bottom"].set_linewidth(0.9)
    ax.tick_params(direction="out", length=3.8, width=0.85, colors=INK)


def _exp_p0(er: dict[str, Any], key: str) -> float:
    if "mppt_p0_pce_pct" in er and er["mppt_p0_pce_pct"] is not None:
        return float(er["mppt_p0_pce_pct"])
    return DEFAULT_EXP_MPPT_P0_PCE[key]


def render_clean_matrix_3x5(
    exp_recipes: dict[str, Any],
    sims_geff: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Render the 3x5 formulation-faceted matrix (PNG + vector PDF)."""
    configure_style()
    fig = plt.figure(figsize=(14.0, 11.4))
    gs = GridSpec(
        5,
        3,
        figure=fig,
        height_ratios=[1.14, 1.0, 1.0, 1.0, 1.0],
        left=0.072,
        right=0.982,
        top=0.908,
        bottom=0.055,
        wspace=0.23,
        hspace=0.29,
    )

    row_specs: list[tuple[str, str, str | None, str | None, float | None]] = [
        ("mppt", r"Normalized $P_{\max}(t)/P_{\max}(0)$", None, None, None),
        ("pce", "PCE (%)", "pce_pct", "pce_pct", 1.0),
        ("voc", r"$V_{\mathrm{oc}}$ (V)", "voc_V", "voc_V", 1.0),
        ("jsc", r"$J_{\mathrm{sc}}$ (mA cm$^{-2}$)", "jsc_mA_cm2", "jsc_mA_cm2", 1.0),
        ("ff", "FF (%)", "ff", "ff_pct", 100.0),
    ]

    for col_idx, rec in enumerate(RECIPES):
        key = rec["key"]
        col = rec["color"]
        mk = rec["marker"]
        er = exp_recipes[key]
        s1 = sims_geff[key]
        st1 = np.array([float(c["t_h"]) for c in s1["checkpoints"]], dtype=float)

        for row_idx, (rkind, ylabel, exp_f, sim_f, escale) in enumerate(row_specs):
            ax = fig.add_subplot(gs[row_idx, col_idx])
            style_axes(ax)
            ax.set_xlim(*rec["xlim"])
            ax.set_xticks(rec["xticks"])
            if col_idx == 0:
                ax.set_ylabel(ylabel, labelpad=6)
            if row_idx == 4:
                ax.set_xlabel(r"Aging time $t$ (h)", labelpad=5)

            if rkind == "mppt":
                ax.set_title(rec["label"], fontweight="bold", fontsize=11.6, color=col, pad=10)
                ax.axhline(1.00, color=MUTED, linestyle=":", linewidth=0.85, zorder=1)
                ax.axhline(0.80, color=SLATE, linestyle=":", linewidth=1.05, zorder=1)

                p0_exp = _exp_p0(er, key)
                mh = [x for x in er["mppt_hourly"] if x["pce_eq_pct"] is not None]
                mt_e = np.array([float(x["t_h"]) for x in mh], dtype=float)
                mn_e = np.array([float(x["pce_eq_pct"]) / p0_exp for x in mh], dtype=float)
                gaps = np.where(np.diff(mt_e) > 2.5)[0]
                mt_e_plot = np.insert(mt_e, gaps + 1, np.nan) if len(gaps) else mt_e
                mn_e_plot = np.insert(mn_e, gaps + 1, np.nan) if len(gaps) else mn_e

                mt_s1 = np.array([float(x["t_h"]) for x in s1["mppt_merged"]], dtype=float)
                mn_s1 = np.array([float(x["norm_pmax"]) for x in s1["mppt_merged"]], dtype=float)

                valid_m = mt_e <= mt_s1[-1]
                ax.fill_between(
                    mt_e[valid_m],
                    mn_e[valid_m],
                    np.interp(mt_e[valid_m], mt_s1, mn_s1),
                    color=col,
                    alpha=0.11,
                    linewidth=0.0,
                    zorder=2,
                )

                ax.plot(mt_e_plot, mn_e_plot, color=CHARCOAL, lw=1.1, alpha=0.50, zorder=3)
                stride = max(1, len(mt_e) // 18)
                ax.scatter(
                    mt_e[::stride],
                    mn_e[::stride],
                    s=16,
                    facecolor="white",
                    edgecolor=CHARCOAL,
                    linewidth=0.9,
                    zorder=4,
                )
                ax.plot(mt_s1, mn_s1, color=col, lw=2.35, zorder=5)

                ax.plot(
                    rec["exp_t80_h"],
                    0.80,
                    marker="o",
                    markersize=6.4,
                    markerfacecolor="white",
                    markeredgecolor=CHARCOAL,
                    markeredgewidth=1.6,
                    zorder=6,
                )
                if s1["t80_mppt_hours"] is not None:
                    ax.plot(
                        float(s1["t80_mppt_hours"]),
                        0.80,
                        marker="D",
                        markersize=5.6,
                        markerfacecolor=col,
                        markeredgecolor="white",
                        markeredgewidth=0.9,
                        zorder=7,
                    )

                st80_str = (
                    f"{s1['t80_mppt_hours']:.0f} h"
                    if s1["t80_mppt_hours"] is not None
                    else ">1700 h"
                )
                ax.text(
                    0.04,
                    0.08,
                    f"Exp. $T_{{80}}$ = {rec['exp_t80_h']:.0f} h  |  Sim. $T_{{80}}$ = {st80_str}",
                    transform=ax.transAxes,
                    fontsize=8.5,
                    color=INK,
                    va="bottom",
                    ha="left",
                )
                ax.set_ylim(0.42, 1.09)
                ax.set_yticks([0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
                continue

            assert exp_f is not None and sim_f is not None and escale is not None
            rev_pts = [x for x in er["jv_rev"] if x.get("valid", True) and x[exp_f] is not None]
            masked_fwd = set(er.get("anomalies", {}).get("masked_fwd_cycles", []))
            fwd_pts = [
                x
                for x in er["jv_fwd"]
                if x.get("valid", True)
                and x["cycle"] not in masked_fwd
                and x[exp_f] is not None
                and float(x["pce_pct"] or 0.0) > 1.0
            ]
            et_r = np.array([float(x["t_h"]) for x in rev_pts], dtype=float)
            ey_r = np.array([float(x[exp_f]) * escale for x in rev_pts], dtype=float)
            et_f = np.array([float(x["t_h"]) for x in fwd_pts], dtype=float)
            ey_f = np.array([float(x[exp_f]) * escale for x in fwd_pts], dtype=float)

            sy1_r = np.array([float(c["rev"][sim_f]) for c in s1["checkpoints"]], dtype=float)
            sy1_f = np.array([float(c["fwd"][sim_f]) for c in s1["checkpoints"]], dtype=float)

            in_win = et_r <= st1[-1] + 5.0
            ax.fill_between(
                et_r[in_win],
                ey_r[in_win],
                np.interp(et_r[in_win], st1, sy1_r),
                color=col,
                alpha=0.12,
                linewidth=0.0,
                zorder=1,
            )

            ax.scatter(
                et_f,
                ey_f,
                s=19,
                facecolor="white",
                edgecolor=SLATE,
                linewidth=0.85,
                marker=mk,
                alpha=0.72,
                zorder=2,
            )
            ax.scatter(
                et_r,
                ey_r,
                s=26,
                facecolor=CHARCOAL,
                edgecolor="white",
                linewidth=0.5,
                marker=mk,
                alpha=0.92,
                zorder=3,
            )

            ax.plot(st1, sy1_f, color=col, linestyle="--", linewidth=1.45, alpha=0.85, zorder=4)
            ax.plot(st1, sy1_r, color=col, linestyle="-", linewidth=2.3, alpha=0.98, zorder=5)

            if rkind == "pce":
                ax.set_ylim(*rec["pce_ylim"])
            elif rkind == "voc":
                ax.set_ylim(*rec["voc_ylim"])
            elif rkind == "jsc":
                ax.set_ylim(*rec["jsc_ylim"])
            else:
                ax.set_ylim(*rec["ff_ylim"])

    legend_handles = [
        Line2D(
            [0],
            [0],
            linestyle="None",
            marker="o",
            markersize=5.8,
            markerfacecolor=CHARCOAL,
            markeredgecolor="white",
            label="Experiment (reverse scan)",
        ),
        Line2D(
            [0],
            [0],
            linestyle="None",
            marker="o",
            markersize=5.4,
            markerfacecolor="white",
            markeredgecolor=SLATE,
            markeredgewidth=1.0,
            label="Experiment (forward scan)",
        ),
        Line2D(
            [0],
            [0],
            color=NAVY,
            lw=2.3,
            linestyle="-",
            label="Simulation (reverse scan / MPPT)",
        ),
        Line2D(
            [0],
            [0],
            color=NAVY,
            lw=1.45,
            linestyle="--",
            label="Simulation (forward scan)",
        ),
        Patch(facecolor=NAVY, alpha=0.16, edgecolor="none", label="Experiment–simulation gap"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.968),
        ncol=5,
        frameon=False,
        columnspacing=1.35,
        handlelength=2.0,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_png = output_dir / "aging_sim_vs_exp_matrix_3x5.png"
    out_pdf = output_dir / "aging_sim_vs_exp_matrix_3x5.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png, out_pdf


def render_clean_5panel(
    exp_recipes: dict[str, Any],
    sims_geff: dict[str, Any],
    output_dir: Path,
) -> tuple[Path, Path]:
    """Render the 2x3 five-panel overview with 0-100 h MPPT inset (PNG + vector PDF)."""
    configure_style()
    fig = plt.figure(figsize=(14.0, 7.2))
    gs = GridSpec(
        2,
        3,
        figure=fig,
        height_ratios=[1.0, 1.06],
        width_ratios=[1.0, 1.0, 1.0],
        left=0.058,
        right=0.984,
        top=0.868,
        bottom=0.092,
        wspace=0.24,
        hspace=0.39,
    )

    ax_pce = fig.add_subplot(gs[0, 0])
    ax_voc = fig.add_subplot(gs[0, 1])
    ax_jsc = fig.add_subplot(gs[0, 2])
    ax_ff = fig.add_subplot(gs[1, 0])
    ax_mppt = fig.add_subplot(gs[1, 1:3])

    jv_panels = [
        (
            ax_pce,
            "pce_pct",
            "pce_pct",
            1.0,
            "(a) Power conversion efficiency",
            "PCE (%)",
            (5.5, 22.8),
            [6, 10, 14, 18, 22],
        ),
        (
            ax_voc,
            "voc_V",
            "voc_V",
            1.0,
            "(b) Open-circuit voltage",
            r"$V_{\mathrm{oc}}$ (V)",
            (0.930, 1.105),
            [0.95, 1.00, 1.05, 1.10],
        ),
        (
            ax_jsc,
            "jsc_mA_cm2",
            "jsc_mA_cm2",
            1.0,
            "(c) Short-circuit current density",
            r"$J_{\mathrm{sc}}$ (mA cm$^{-2}$)",
            (11.5, 26.5),
            [12, 16, 20, 24],
        ),
        (
            ax_ff,
            "ff",
            "ff_pct",
            100.0,
            "(d) Fill factor",
            "FF (%)",
            (53.0, 82.0),
            [55, 60, 65, 70, 75, 80],
        ),
    ]

    for ax, exp_f, sim_f, escale, title, ylabel, ylim, yticks in jv_panels:
        style_axes(ax)
        for rec in RECIPES:
            key = rec["key"]
            col = rec["color"]
            mk = rec["marker"]
            er = exp_recipes[key]
            sm = sims_geff[key]
            cks = sm["checkpoints"]

            rev_pts = [x for x in er["jv_rev"] if x.get("valid", True) and x[exp_f] is not None]
            et_r = np.array([float(x["t_h"]) for x in rev_pts], dtype=float)
            ey_r = np.array([float(x[exp_f]) * escale for x in rev_pts], dtype=float)
            st = np.array([float(c["t_h"]) for c in cks], dtype=float)
            sy_r = np.array([float(c["rev"][sim_f]) for c in cks], dtype=float)

            in_win = et_r <= st[-1] + 5.0
            ax.fill_between(
                et_r[in_win],
                ey_r[in_win],
                np.interp(et_r[in_win], st, sy_r),
                color=col,
                alpha=0.11,
                linewidth=0.0,
                zorder=1,
            )
            ax.scatter(
                et_r,
                ey_r,
                s=27,
                facecolor="white",
                edgecolor=col,
                linewidth=1.35,
                marker=mk,
                alpha=0.92,
                zorder=3,
            )
            ax.plot(st, sy_r, color=col, linestyle="-", linewidth=2.25, alpha=0.98, zorder=4)

        ax.set_title(title, fontweight="bold", pad=8)
        ax.set_xlabel(r"Aging time $t$ (h)", labelpad=5)
        ax.set_ylabel(ylabel, labelpad=5)
        ax.set_xlim(-55, 1780)
        ax.set_xticks([0, 400, 800, 1200, 1600])
        ax.set_ylim(*ylim)
        ax.set_yticks(yticks)

    style_axes(ax_mppt)
    ax_mppt.axhline(1.00, color=MUTED, linestyle=":", linewidth=0.9, zorder=1)
    ax_mppt.axhline(0.80, color=SLATE, linestyle=":", linewidth=1.1, zorder=1)
    ax_mppt.text(18, 0.814, r"$T_{80}$", color=SLATE, fontsize=9.2, ha="left", va="bottom")

    for rec in RECIPES:
        key = rec["key"]
        col = rec["color"]
        mk = rec["marker"]
        er = exp_recipes[key]
        sm = sims_geff[key]
        p0_exp = _exp_p0(er, key)

        mh = [x for x in er["mppt_hourly"] if x["pce_eq_pct"] is not None]
        mt_e = np.array([float(x["t_h"]) for x in mh], dtype=float)
        mn_e = np.array([float(x["pce_eq_pct"]) / p0_exp for x in mh], dtype=float)
        mt_s = np.array([float(x["t_h"]) for x in sm["mppt_merged"]], dtype=float)
        mn_s = np.array([float(x["norm_pmax"]) for x in sm["mppt_merged"]], dtype=float)

        valid_m = mt_e <= mt_s[-1]
        ax_mppt.fill_between(
            mt_e[valid_m],
            mn_e[valid_m],
            np.interp(mt_e[valid_m], mt_s, mn_s),
            color=col,
            alpha=0.09,
            linewidth=0.0,
            zorder=1,
        )
        gaps = np.where(np.diff(mt_e) > 2.5)[0]
        ax_mppt.plot(
            np.insert(mt_e, gaps + 1, np.nan) if len(gaps) else mt_e,
            np.insert(mn_e, gaps + 1, np.nan) if len(gaps) else mn_e,
            color=col,
            lw=1.0,
            linestyle=":",
            alpha=0.45,
            zorder=2,
        )
        stride = 45
        ax_mppt.scatter(
            mt_e[::stride],
            mn_e[::stride],
            s=22,
            facecolor="white",
            edgecolor=col,
            linewidth=1.2,
            marker=mk,
            alpha=0.88,
            zorder=3,
        )
        ax_mppt.plot(mt_s, mn_s, color=col, lw=2.3, zorder=4)

        ax_mppt.plot(
            rec["exp_t80_h"],
            0.80,
            marker="o",
            markersize=6.6,
            markerfacecolor="white",
            markeredgecolor=col,
            markeredgewidth=1.9,
            zorder=6,
        )
        if sm["t80_mppt_hours"] is not None:
            ax_mppt.plot(
                float(sm["t80_mppt_hours"]),
                0.80,
                marker="D",
                markersize=5.6,
                markerfacecolor=col,
                markeredgecolor="white",
                markeredgewidth=0.9,
                zorder=7,
            )

    for rec, (pos_x, pos_y, ha, va) in zip(
        RECIPES,
        [
            (535.0, 0.812, "left", "bottom"),
            (1485.0, 0.760, "right", "top"),
            (282.0, 0.755, "right", "top"),
        ],
        strict=True,
    ):
        st80 = sims_geff[rec["key"]]["t80_mppt_hours"]
        st_txt = f"{st80:.0f} h" if st80 is not None else ">1700 h"
        ax_mppt.text(
            pos_x,
            pos_y,
            f"Exp. {rec['exp_t80_h']:.0f} h | Sim. {st_txt}",
            color=rec["color"],
            fontsize=8.4,
            ha=ha,
            va=va,
        )

    ax_mppt.set_title("(e) Normalized MPPT stability", fontweight="bold", pad=8)
    ax_mppt.set_xlabel(r"Aging time $t$ (h)", labelpad=5)
    ax_mppt.set_ylabel(r"Normalized $P_{\max}(t)\,/\,P_{\max}(0)$", labelpad=5)
    ax_mppt.set_xlim(-35, 1780)
    ax_mppt.set_xticks([0, 200, 400, 600, 800, 1000, 1200, 1400, 1600])
    ax_mppt.set_ylim(0.38, 1.08)
    ax_mppt.set_yticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])

    ax_in = ax_mppt.inset_axes((0.555, 0.168, 0.415, 0.332))
    style_axes(ax_in)
    ax_in.axhline(1.00, color=MUTED, linestyle=":", linewidth=0.8, zorder=1)
    for rec in RECIPES:
        key = rec["key"]
        col = rec["color"]
        er = exp_recipes[key]
        sm = sims_geff[key]
        p0_exp = _exp_p0(er, key)
        mh_in = [
            x
            for x in er["mppt_hourly"]
            if x["pce_eq_pct"] is not None and float(x["t_h"]) <= 100.0
        ]
        et_in = [0.08] + [float(x["t_h"]) for x in mh_in]
        ey_in = [1.00] + [float(x["pce_eq_pct"]) / p0_exp for x in mh_in]
        ax_in.plot(et_in, ey_in, color=col, lw=1.1, linestyle=":", alpha=0.65, zorder=2)
        ax_in.scatter(
            et_in[::10],
            ey_in[::10],
            s=12,
            facecolor="white",
            edgecolor=col,
            linewidth=0.9,
            zorder=3,
        )

        st_in = [float(x["t_h"]) for x in sm["mppt_inset"]]
        sy_in = [float(x["norm_pmax"]) for x in sm["mppt_inset"]]
        ax_in.plot(st_in, sy_in, color=col, lw=2.0, zorder=4)

    ax_in.set_xlim(0, 100)
    ax_in.set_ylim(0.84, 1.04)
    ax_in.set_xticks([0, 25, 50, 75, 100])
    ax_in.set_yticks([0.85, 0.90, 0.95, 1.00])
    ax_in.tick_params(labelsize=8.0, length=3.0)
    ax_in.set_xlabel("Initial aging time (h)", fontsize=8.3, labelpad=2)

    legend_handles = [
        Line2D(
            [0],
            [0],
            color=NAVY,
            lw=2.2,
            marker="o",
            markersize=5.5,
            markerfacecolor="white",
            markeredgewidth=1.4,
            label="4PADCB (1.62 M)",
        ),
        Line2D(
            [0],
            [0],
            color=TEAL,
            lw=2.2,
            marker="s",
            markersize=5.5,
            markerfacecolor="white",
            markeredgewidth=1.4,
            label="PTAA (1.62 M)",
        ),
        Line2D(
            [0],
            [0],
            color=CRIMSON,
            lw=2.2,
            marker="^",
            markersize=5.8,
            markerfacecolor="white",
            markeredgewidth=1.4,
            label="PTAA (1.67 M)",
        ),
        Line2D(
            [0],
            [0],
            linestyle="None",
            marker="o",
            markersize=5.8,
            markerfacecolor="white",
            markeredgecolor=INK,
            markeredgewidth=1.4,
            label="Experiment (open symbols)",
        ),
        Line2D(
            [0],
            [0],
            color=INK,
            lw=2.2,
            linestyle="-",
            label="Simulation (solid lines)",
        ),
        Patch(facecolor=SLATE, alpha=0.15, edgecolor="none", label="Experiment–simulation gap"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.968),
        ncol=6,
        frameon=False,
        columnspacing=1.15,
        handlelength=1.9,
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    out_png = output_dir / "aging_sim_vs_exp_5panel.png"
    out_pdf = output_dir / "aging_sim_vs_exp_5panel.pdf"
    fig.savefig(out_png, dpi=300)
    fig.savefig(out_pdf)
    plt.close(fig)
    return out_png, out_pdf


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Render gridless Arial experiment-vs-simulation iodine aging figures."
    )
    parser.add_argument(
        "--exp-json",
        type=Path,
        required=True,
        help="Path to cleaned experimental JSON (e.g. CleanedAgingExperimentV1.json).",
    )
    parser.add_argument(
        "--sim-dir",
        type=Path,
        required=True,
        help="Directory containing sim_geff_<recipe>.json payloads.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        required=True,
        help="Output directory for PNG and PDF figures.",
    )
    parser.add_argument(
        "--prefix",
        default="sim_geff",
        help="Simulation JSON filename prefix (default: sim_geff).",
    )
    args = parser.parse_args(argv)

    exp_recipes = json.loads(args.exp_json.read_text(encoding="utf-8"))["recipes"]
    sims_geff = {
        rec["key"]: json.loads(
            (args.sim_dir / f"{args.prefix}_{rec['key'].replace('.', 'p')}.json").read_text(
                encoding="utf-8"
            )
        )
        for rec in RECIPES
    }
    p1_png, p1_pdf = render_clean_matrix_3x5(exp_recipes, sims_geff, args.output_dir)
    p2_png, p2_pdf = render_clean_5panel(exp_recipes, sims_geff, args.output_dir)
    print("Rendered figures:", p1_png, p1_pdf, p2_png, p2_pdf)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
