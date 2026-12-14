#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Reproducible Generation of Figure 2 (3-Panel Window-Level Methodological Audit)
-------------------------------------------------------------------------------
Reads raw dual-node cervical IMU telemetry from an external Excel workbook
(Experiments.xlsx) and computes all metrics from scratch:
  - Panel (a): Window-level inter-axial Shannon entropy difference (ΔH) across
               Fixed T0-edges, Window min-max, and Pooled union edges (30-s windows).
  - Panel (b): Observed coronal entropy shift (H_Roll - H_Roll,0) vs. linear
               amplitude-scale prediction log2(SD_Roll / SD_Roll,0).
  - Panel (c): Raw coronal Sample Entropy (SampEn_Roll) vs. OLS pitch-residualized
               coronal Sample Entropy (SampEn_res).

Dependencies: numpy, pandas, scipy, matplotlib, openpyxl
Usage:
    python generate_figure2.py --input Experiments.xlsx --output Figure2_revised_300dpi.png
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.spatial import cKDTree
import matplotlib.pyplot as plt


# =============================================================================
# 1. DATA LOADING & CANONICAL SIGNAL PREPROCESSING
# =============================================================================

def find_column(df: pd.DataFrame, keyword: str) -> str:
    """Case-insensitive column lookup matching exact name first, then substring."""
    for col in df.columns:
        if col.strip().lower() == keyword.lower():
            return col
    for col in df.columns:
        if keyword.lower() in col.lower():
            return col
    raise KeyError(f"Column matching '{keyword}' not found in worksheet.")


def load_and_preprocess_phases(
    xlsx_path: Path,
    fs: float = 22.4,
    fc: float = 2.5,
    filter_order: int = 3,
    edge_trim_s: float = 1.0,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """
    Loads T0, T2, and T3 sheets from Experiments.xlsx, unwraps angles (deg),
    applies a zero-phase 3rd-order Butterworth low-pass filter (fc = 2.5 Hz),
    and trims edge transients (1.0 s = 22 samples per boundary).
    """
    sheet_map = {
        "T0": "test1_with_labels",
        "T2": "test2_with_labels",
        "T3": "test3_with_labels",
    }
    sos = signal.butter(filter_order, fc, btype="low", fs=fs, output="sos")
    trim_samples = int(round(edge_trim_s * fs))

    processed = {}
    for phase, sheet_name in sheet_map.items():
        df = pd.read_excel(xlsx_path, sheet_name=sheet_name)
        pitch_raw = pd.to_numeric(df[find_column(df, "Pitch")], errors="coerce").to_numpy(float)
        roll_raw = pd.to_numeric(df[find_column(df, "Roll")], errors="coerce").to_numpy(float)

        valid = np.isfinite(pitch_raw) & np.isfinite(roll_raw)
        pitch = np.rad2deg(np.unwrap(np.deg2rad(pitch_raw[valid])))
        roll = np.rad2deg(np.unwrap(np.deg2rad(roll_raw[valid])))

        pitch_filt = signal.sosfiltfilt(sos, pitch)
        roll_filt = signal.sosfiltfilt(sos, roll)

        if trim_samples > 0:
            pitch_filt = pitch_filt[trim_samples:-trim_samples]
            roll_filt = roll_filt[trim_samples:-trim_samples]

        processed[phase] = (pitch_filt, roll_filt)

    return processed


# =============================================================================
# 2. WINDOWING & INFORMATION-THEORETIC ESTIMATORS
# =============================================================================

def sliding_windows(n_samples: int, fs: float = 22.4, win_s: float = 30.0, overlap: float = 0.5) -> list[tuple[int, int]]:
    """Generates (start, end) index tuples for overlapping sliding windows."""
    w = int(round(win_s * fs))
    step = max(1, int(round(w * (1.0 - overlap))))
    return [(s, s + w) for s in range(0, n_samples - w + 1, step)]


def make_anchored_edges(x: np.ndarray, k_bins: int = 35, pct: tuple[float, float] = (0.5, 99.5), pad_frac: float = 0.05) -> np.ndarray:
    """Constructs k_bins uniform bin edges anchored to [0.5, 99.5] percentiles with 5% symmetric padding."""
    lo, hi = np.percentile(x, pct)
    pad = pad_frac * (hi - lo)
    return np.linspace(lo - pad, hi + pad, k_bins + 1)


def shannon_entropy_fixed(x: np.ndarray, edges: np.ndarray) -> float:
    """Discrete Shannon histogram entropy (bits) on fixed bin edges with boundary clipping."""
    counts, _ = np.histogram(np.clip(x, edges[0], edges[-1]), bins=edges)
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def shannon_entropy_minmax(x: np.ndarray, k_bins: int = 35) -> float:
    """Discrete Shannon histogram entropy (bits) using window-adaptive min-max bin edges."""
    counts, _ = np.histogram(x, bins=k_bins)
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def sample_entropy(x: np.ndarray, m: int = 2, r_factor: float = 0.2) -> float:
    """Sample Entropy (SampEn) using Chebyshev distance and equal (N - m) template counts."""
    x = np.asarray(x, dtype=float)
    n = len(x)
    r = r_factor * np.std(x, ddof=1)
    if r <= 0 or n < m + 2:
        return np.nan

    def _count_matches(dim: int) -> int:
        templates = np.lib.stride_tricks.sliding_window_view(x, dim)[: n - m]
        tree = cKDTree(templates)
        return int(tree.count_neighbors(tree, r, p=np.inf) - len(templates))

    b_matches = _count_matches(m)
    a_matches = _count_matches(m + 1)
    return float(-np.log(a_matches / b_matches)) if (a_matches > 0 and b_matches > 0) else np.nan


# =============================================================================
# 3. METRIC COMPUTATION ACROSS ALL WINDOWS & PHASES
# =============================================================================

def compute_audit_dataframe(
    signals: dict[str, tuple[np.ndarray, np.ndarray]],
    fs: float = 22.4,
    win_s: float = 30.0,
    overlap: float = 0.5,
    k_bins: int = 35,
) -> pd.DataFrame:
    """Computes window-level metrics for Panels (a), (b), and (c) directly from preprocessed signals."""
    phases = ("T0", "T2", "T3")

    # Fixed T0-anchored edges
    edges_t0_p = make_anchored_edges(signals["T0"][0], k_bins=k_bins)
    edges_t0_r = make_anchored_edges(signals["T0"][1], k_bins=k_bins)

    # Pooled all-phase union edges (T0 U T2 U T3)
    edges_union_p = make_anchored_edges(np.concatenate([signals[ph][0] for ph in phases]), k_bins=k_bins)
    edges_union_r = make_anchored_edges(np.concatenate([signals[ph][1] for ph in phases]), k_bins=k_bins)

    rows = []
    for ph in phases:
        pitch, roll = signals[ph]

        # Within-phase OLS linear residualization: Roll_res = Roll - (b0 + b1 * Pitch)
        slope, intercept, _, _, _ = stats.linregress(pitch, roll)
        roll_res = roll - (intercept + slope * pitch)

        wins = sliding_windows(len(pitch), fs=fs, win_s=win_s, overlap=overlap)
        for win_idx, (a, b) in enumerate(wins):
            pw = pitch[a:b]
            rw = roll[a:b]
            rrw = roll_res[a:b]

            hp_fix = shannon_entropy_fixed(pw, edges_t0_p)
            hr_fix = shannon_entropy_fixed(rw, edges_t0_r)

            hp_mm = shannon_entropy_minmax(pw, k_bins=k_bins)
            hr_mm = shannon_entropy_minmax(rw, k_bins=k_bins)

            hp_un = shannon_entropy_fixed(pw, edges_union_p)
            hr_un = shannon_entropy_fixed(rw, edges_union_r)

            rows.append({
                "Phase": ph,
                "Win": win_idx,
                "H_R": hr_fix,
                "dH_fixed": abs(hp_fix - hr_fix),
                "dH_minmax30s": abs(hp_mm - hr_mm),
                "dH_union": abs(hp_un - hr_un),
                "SD_R": float(np.std(rw, ddof=1)),
                "SampEn_R": sample_entropy(rw, m=2, r_factor=0.2),
                "SampEn_res": sample_entropy(rrw, m=2, r_factor=0.2),
            })

    return pd.DataFrame(rows)


# =============================================================================
# 4. PUBLICATION FIGURE GENERATION (300 DPI)
# =============================================================================

def plot_figure2(df: pd.DataFrame, output_path: Path, dpi: int = 300) -> None:
    """Generates the 3-panel publication figure from the computed window-level DataFrame."""
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.5,
    })

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 4.3), dpi=dpi)
    phases = ["T0", "T2", "T3"]
    x_pos = np.arange(len(phases))
    phase_labels = ["$T_0$\n(Baseline)", "$T_2$\n(Post-Hold)", "$T_3$\n(Recovery)"]

    # Deterministic horizontal offsets per window so overlapping points remain legible
    n_win = df[df["Phase"] == "T0"].shape[0]
    jitter = np.linspace(-0.025, 0.025, n_win)

    # -------------------------------------------------------------------------
    # Panel (a): Window-Level ΔH by Discretization
    # -------------------------------------------------------------------------
    ax = axes[0]
    for idx, ph in enumerate(phases):
        sub = df[df["Phase"] == ph]
        ax.scatter(idx - 0.16 + jitter, sub["dH_fixed"], color="#1f4e78", alpha=0.8, s=34, zorder=3,
                   label="Fixed $T_0$-edges (30 s)" if idx == 0 else "")
        ax.scatter(idx + 0.00 + jitter, sub["dH_minmax30s"], color="#d95f02", alpha=0.8, s=34, marker="s", zorder=3,
                   label="Window min–max (30 s)" if idx == 0 else "")
        ax.scatter(idx + 0.16 + jitter, sub["dH_union"], color="#1b9e77", alpha=0.8, s=36, marker="^", zorder=3,
                   label="Pooled union edges (30 s)" if idx == 0 else "")

    ax.plot(x_pos - 0.16, [df[df["Phase"] == ph]["dH_fixed"].median() for ph in phases],
            color="#1f4e78", lw=1.6, marker="_", markersize=11, zorder=4)
    ax.plot(x_pos + 0.00, [df[df["Phase"] == ph]["dH_minmax30s"].median() for ph in phases],
            color="#d95f02", lw=1.6, ls="--", marker="_", markersize=11, zorder=4)
    ax.plot(x_pos + 0.16, [df[df["Phase"] == ph]["dH_union"].median() for ph in phases],
            color="#1b9e77", lw=1.6, ls=":", marker="_", markersize=11, zorder=4)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(phase_labels)
    ax.set_ylabel(r"Inter-Axial $\Delta H$ (bits)")
    ax.set_title(r"(a) Window-Level $\Delta H$ by Discretization")
    ax.set_ylim(-0.05, 1.18)
    ax.legend(fontsize=7.8, frameon=False, loc="upper left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -------------------------------------------------------------------------
    # Panel (b): Coronal Entropy Shift vs. Linear Scale Prediction
    # -------------------------------------------------------------------------
    ax = axes[1]
    hr0_med = float(df[df["Phase"] == "T0"]["H_R"].median())
    sdr0_med = float(df[df["Phase"] == "T0"]["SD_R"].median())

    obs_meds, pred_meds = [], []
    for idx, ph in enumerate(phases):
        sub = df[df["Phase"] == ph]
        obs_shift = sub["H_R"] - hr0_med
        pred_shift = np.log2(sub["SD_R"] / sdr0_med)
        obs_meds.append(float(obs_shift.median()))
        pred_meds.append(float(pred_shift.median()))

        ax.scatter(idx - 0.10 + jitter, obs_shift, color="#2b5c8f", alpha=0.8, s=34, zorder=3,
                   label=r"Observed $H_{\mathrm{Roll}} - H_{\mathrm{Roll},0}$" if idx == 0 else "")
        ax.scatter(idx + 0.10 + jitter, pred_shift, color="#e6ab02", alpha=0.88, s=34, marker="D", zorder=3,
                   label=r"Scale $\log_2(\mathrm{SD}_{\mathrm{Roll}}/\mathrm{SD}_{\mathrm{Roll},0})$" if idx == 0 else "")

    ax.plot(x_pos - 0.10, obs_meds, color="#2b5c8f", lw=1.6, zorder=4)
    ax.plot(x_pos + 0.10, pred_meds, color="#e6ab02", lw=1.6, ls="--", zorder=4)

    t3_annot = f"T3 median:\n{obs_meds[2]:.3f} vs. {pred_meds[2]:.3f} bits".replace("-", "−")
    ax.annotate(
        t3_annot,
        xy=(2, 0.5 * (obs_meds[2] + pred_meds[2])),
        xytext=(0.95, -0.43),
        arrowprops=dict(arrowstyle="->", color="#333333", lw=0.9),
        fontsize=7.8,
        bbox=dict(boxstyle="round,pad=0.25", fc="#f8f9fa", ec="#cccccc", lw=0.7),
    )

    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xticks(x_pos)
    ax.set_xticklabels(phase_labels)
    ax.set_ylabel("Coronal Entropy Shift Relative to $T_0$ (bits)")
    ax.set_title("(b) Coronal Amplitude-Scale Equivalence")
    ax.set_ylim(-0.75, 0.35)
    ax.legend(fontsize=7.8, frameon=False, loc="lower left")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # -------------------------------------------------------------------------
    # Panel (c): Raw vs. Pitch-Residualized Coronal Sample Entropy
    # -------------------------------------------------------------------------
    ax = axes[2]
    for idx, ph in enumerate(phases):
        sub = df[df["Phase"] == ph]
        ax.scatter(idx - 0.08 + jitter, sub["SampEn_R"], color="#4d6a53", alpha=0.82, s=36, zorder=3,
                   label=r"Raw $\mathrm{SampEn}_{\mathrm{Roll}}$ (30-s windows)" if idx == 0 else "")

    raw_se_meds = [float(df[df["Phase"] == ph]["SampEn_R"].median()) for ph in phases]
    res_se_meds = [float(df[df["Phase"] == ph]["SampEn_res"].median()) for ph in phases]

    raw_delta_t3 = raw_se_meds[2] - raw_se_meds[0]
    res_delta_t3 = res_se_meds[2] - res_se_meds[0]

    ax.plot(x_pos - 0.08, raw_se_meds, color="#4d6a53", lw=1.7, marker="o", markersize=5.5, zorder=4,
            label=rf"Raw median ($+{raw_delta_t3:.3f}$ at $T_3$)")
    ax.plot(x_pos + 0.12, res_se_meds, color="#7570b3", lw=1.7, ls="--", marker="s", markersize=5.5, zorder=4,
            label=rf"Pitch-residualized median ($+{res_delta_t3:.3f}$ at $T_3$)")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(phase_labels)
    ax.set_ylabel("Coronal Sample Entropy (SampEn)")
    ax.set_title("(c) Raw vs. Pitch-Residualized SampEn")
    ax.set_ylim(0.38, 0.74)
    ax.legend(fontsize=7.6, frameon=False, loc="lower right")
    ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(output_path, dpi=dpi)
    plt.close(fig)


# =============================================================================
# 5. CLI ENTRY POINT
# =============================================================================

def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce Figure 2 from external IMU dataset.")
    parser.add_argument("--input", type=Path, default=Path("Experiments.xlsx"), help="Path to Experiments.xlsx")
    parser.add_argument("--output", type=Path, default=Path("Figure2_revised_300dpi.png"), help="Output figure path")
    parser.add_argument("--dpi", type=int, default=300, help="Output image resolution in DPI")
    
    # FIX: Use args=[] to safely bypass IPython's internal arguments inside Colab notebooks
    import sys
    is_ipython = 'ipykernel' in sys.modules
    args = parser.parse_args(args=[] if is_ipython else None)

    signals = load_and_preprocess_phases(args.input)
    df_windows = compute_audit_dataframe(signals)
    plot_figure2(df_windows, args.output, dpi=args.dpi)

    print(f"Successfully generated '{args.output}' ({args.dpi} DPI) from '{args.input}'.")
    print("\nWindow-level computed values:")
    print(df_windows.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
