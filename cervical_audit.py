import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal, stats
from scipy.spatial import cKDTree
from scipy.special import digamma
import matplotlib.pyplot as plt

FS = 22.4
FC = 2.5
WIN_SAMPLES = 672  # 30.0 s at 22.4 Hz
STEP_SAMPLES = 336  # 50% overlap (15.0 s)


def get_col(df: pd.DataFrame, name: str) -> str:
    for col in df.columns:
        if col.strip().lower() == name.lower():
            return col
    for col in df.columns:
        if name.lower() in col.lower():
            return col
    raise KeyError(f"Missing column: {name}")


def load_phase(xlsx_path: Path, sheet: str, filt: str = "sos", trim_s: float = 1.0):
    df = pd.read_excel(xlsx_path, sheet_name=sheet)
    p = pd.to_numeric(df[get_col(df, "Pitch")], errors="coerce").to_numpy(dtype=float)
    r = pd.to_numeric(df[get_col(df, "Roll")], errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(p) & np.isfinite(r)
    p = np.rad2deg(np.unwrap(np.deg2rad(p[mask])))
    r = np.rad2deg(np.unwrap(np.deg2rad(r[mask])))

    if filt == "butter_ba":
        b, a = signal.butter(3, FC / (0.5 * FS), btype="low")
        p = signal.filtfilt(b, a, p)
        r = signal.filtfilt(b, a, r)
    else:
        sos = signal.butter(3, FC, btype="low", fs=FS, output="sos")
        p = signal.sosfiltfilt(sos, p)
        r = signal.sosfiltfilt(sos, r)

    k_trim = int(round(trim_s * FS))
    if k_trim > 0:
        p = p[k_trim:-k_trim]
        r = r[k_trim:-k_trim]
    return p, r


def build_edges(x: np.ndarray, k_bins: int = 35) -> np.ndarray:
    lo, hi = np.percentile(x, (0.5, 99.5))
    pad = 0.05 * (hi - lo)
    return np.linspace(lo - pad, hi + pad, k_bins + 1)


def clip_fraction(x: np.ndarray, edges: np.ndarray) -> float:
    return float(100.0 * np.mean((x < edges[0]) | (x > edges[-1])))


def h_fixed(x: np.ndarray, edges: np.ndarray) -> float:
    counts, _ = np.histogram(np.clip(x, edges[0], edges[-1]), bins=edges)
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def h_minmax(x: np.ndarray, k_bins: int = 35) -> float:
    counts, _ = np.histogram(x, bins=k_bins)
    probs = counts[counts > 0] / counts.sum()
    return float(-np.sum(probs * np.log2(probs)))


def sampen(x: np.ndarray, m: int = 2, r_scale: float = 0.2) -> float:
    x = np.asarray(x, dtype=float)
    n = len(x)
    r = r_scale * np.std(x, ddof=1)
    if r <= 0 or n < m + 2:
        return np.nan

    def matches(dim: int) -> int:
        emb = np.lib.stride_tricks.sliding_window_view(x, dim)[: n - m]
        tree = cKDTree(emb)
        return int(tree.count_neighbors(tree, r, p=np.inf) - len(emb))

    b_cnt, a_cnt = matches(m), matches(m + 1)
    return float(-np.log(a_cnt / b_cnt)) if (a_cnt > 0 and b_cnt > 0) else np.nan


def kl_knn_shape(x: np.ndarray, k: int = 5, theiler: int = 20) -> float:
    x = np.asarray(x, dtype=float)
    z = (x - np.mean(x)) / np.std(x, ddof=1)
    n = len(z)
    idx = np.arange(n)
    dist = np.abs(z[:, None] - z[None, :])
    dist[np.abs(idx[:, None] - idx[None, :]) <= theiler] = np.inf
    knn_d = np.partition(dist, k - 1, axis=1)[:, k - 1]
    knn_d = knn_d[np.isfinite(knn_d) & (knn_d > 0)]
    n_eff = n - (2 * theiler + 1)
    h_nats = digamma(max(n_eff, k + 1)) - digamma(k) + np.mean(np.log(2.0 * knn_d))
    return float(h_nats / np.log(2.0))


def embed_series(x: np.ndarray, m: int, tau: int) -> np.ndarray:
    n = len(x) - (m - 1) * tau
    return x[np.arange(n)[:, None] + (np.arange(m) * tau)[None, :]]


def mean_period(x: np.ndarray) -> int:
    freqs, psd = signal.periodogram(signal.detrend(np.asarray(x, dtype=float)), fs=FS)
    freqs, psd = freqs[1:], psd[1:]
    if np.sum(psd) <= 0:
        return int(round(FS))
    return max(1, int(round(FS / (np.sum(freqs * psd) / np.sum(psd)))))


def divergence_slope(x: np.ndarray, m: int = 3, tau: int = 4, theiler: int = 82, fit_s=(0.05, 0.50)) -> float:
    X = embed_series(np.asarray(x, dtype=float), m, tau)
    n = len(X)
    theiler = int(min(theiler, max(1, n // 4)))
    dists, nn = cKDTree(X).query(X, k=min(n, 2 * theiler + 2))
    valid_mask = np.abs(nn - np.arange(n)[:, None]) > theiler
    first_idx = valid_mask.argmax(axis=1)
    j = nn[np.arange(n), first_idx]
    d0 = dists[np.arange(n), first_idx]
    keep = valid_mask.any(axis=1) & (d0 > 0)

    k_max = int(round(fit_s[1] * FS))
    curve = np.full(k_max + 1, np.nan)
    i = np.arange(n)
    for step in range(k_max + 1):
        m_step = keep & ((i + step) < n) & ((j + step) < n)
        if np.sum(m_step) >= 30:
            dk = np.linalg.norm(X[i[m_step] + step] - X[j[m_step] + step], axis=1)
            dk = dk[dk > 0]
            if len(dk) >= 30:
                curve[step] = np.mean(np.log(dk))

    lo_k, hi_k = int(round(fit_s[0] * FS)), int(round(fit_s[1] * FS))
    ks = np.arange(lo_k, hi_k + 1)
    ok = np.isfinite(curve[ks])
    slope, _ = np.polyfit(ks[ok] / FS, curve[ks][ok], 1)
    return float(slope)


def pps_surrogate(x: np.ndarray, rng: np.random.Generator, m: int = 3, tau: int = 4, rho: float = 0.25) -> np.ndarray:
    X = embed_series(x, m, tau)
    n_vec = len(X)
    tree = cKDTree(X)
    idx = int(rng.integers(0, n_vec - 1))
    out = np.empty(len(x), dtype=float)
    sigma = float(np.std(x, ddof=1))
    for t_i in range(len(x)):
        out[t_i] = x[idx]
        q = X[min(idx, n_vec - 1)] + rng.normal(0.0, rho * sigma, size=m)
        _, nbrs = tree.query(q, k=min(5, n_vec))
        nxt = nbrs[int(rng.integers(0, len(nbrs)))]
        idx = (int(nxt) + 1) % (len(x) - 1)
    return out


def bh_adjust(pvals) -> np.ndarray:
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = p[order] * m / np.arange(1, m + 1)
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    out = np.empty(m, dtype=float)
    out[order] = np.clip(adj, 0.0, 1.0)
    return out


def windows(n: int, win_len: int = WIN_SAMPLES, step: int = STEP_SAMPLES):
    return [(s, s + win_len) for s in range(0, n - win_len + 1, step)]


def segment_cycles(p: np.ndarray, r: np.ndarray):
    p_det = signal.detrend(p)
    crossings = np.where((p_det[:-1] < 0) & (p_det[1:] >= 0))[0]
    cycles = []
    for a, b in zip(crossings[:-1], crossings[1:]):
        if (b - a) > 30:
            cycles.append((p[a:b], r[a:b]))
    return cycles


def make_figure2(df_win: pd.DataFrame, out_png: Path):
    plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.titleweight": "bold"})
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 4.2), dpi=300)
    phases = ["T0", "T2", "T3"]
    x_idx = np.arange(3)
    offsets = np.linspace(-0.025, 0.025, 6)
    x_labels = ["$T_0$\n(Baseline)", "$T_2$\n(Post-Hold)", "$T_3$\n(Recovery)"]

    # Panel (a)
    ax = axes[0]
    for i, ph in enumerate(phases):
        sub = df_win[df_win["Phase"] == ph]
        ax.scatter(i - 0.16 + offsets, sub["dH_fixed"], color="#1f4e78", s=34, alpha=0.8,
                   label="Fixed $T_0$-edges (30 s)" if i == 0 else "")
        ax.scatter(i + offsets, sub["dH_minmax"], color="#d95f02", s=34, alpha=0.8, marker="s",
                   label="Window min–max (30 s)" if i == 0 else "")
        ax.scatter(i + 0.16 + offsets, sub["dH_union"], color="#1b9e77", s=36, alpha=0.8, marker="^",
                   label="Union edges (30 s)" if i == 0 else "")
    ax.plot(x_idx - 0.16, [df_win[df_win["Phase"] == ph]["dH_fixed"].median() for ph in phases], color="#1f4e78", lw=1.5)
    ax.plot(x_idx, [df_win[df_win["Phase"] == ph]["dH_minmax"].median() for ph in phases], color="#d95f02", lw=1.5, ls="--")
    ax.plot(x_idx + 0.16, [df_win[df_win["Phase"] == ph]["dH_union"].median() for ph in phases], color="#1b9e77", lw=1.5, ls=":")
    ax.set_xticks(x_idx); ax.set_xticklabels(x_labels)
    ax.set_ylabel(r"Inter-Axial $\Delta H$ (bits)"); ax.set_title(r"(a) Window-Level $\Delta H$ by Binning")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left"); ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel (b)
    ax = axes[1]
    hr0 = float(df_win[df_win["Phase"] == "T0"]["H_R"].median())
    sdr0 = float(df_win[df_win["Phase"] == "T0"]["SD_R"].median())
    obs_m, pred_m = [], []
    for i, ph in enumerate(phases):
        sub = df_win[df_win["Phase"] == ph]
        obs = sub["H_R"] - hr0
        pred = np.log2(sub["SD_R"] / sdr0)
        obs_m.append(float(obs.median())); pred_m.append(float(pred.median()))
        ax.scatter(i - 0.10 + offsets, obs, color="#2b5c8f", s=34, alpha=0.8,
                   label=r"Observed $H_{\mathrm{Roll}} - H_{\mathrm{Roll},0}$" if i == 0 else "")
        ax.scatter(i + 0.10 + offsets, pred, color="#e6ab02", s=34, alpha=0.88, marker="D",
                   label=r"Scale $\log_2(\mathrm{SD}_{\mathrm{Roll}}/\mathrm{SD}_{\mathrm{Roll},0})$" if i == 0 else "")
    ax.plot(x_idx - 0.10, obs_m, color="#2b5c8f", lw=1.5)
    ax.plot(x_idx + 0.10, pred_m, color="#e6ab02", lw=1.5, ls="--")
    ax.axhline(0, color="gray", lw=0.8, ls=":")
    ax.set_xticks(x_idx); ax.set_xticklabels(x_labels)
    ax.set_ylabel("Coronal Shift vs. $T_0$ (bits)"); ax.set_title("(b) Coronal Amplitude-Scale Equivalence")
    ax.legend(fontsize=7.5, frameon=False, loc="lower left"); ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    # Panel (c)
    ax = axes[2]
    for i, ph in enumerate(phases):
        sub = df_win[df_win["Phase"] == ph]
        ax.scatter(i - 0.10 + offsets, sub["SampEn_R"], color="#4d6a53", s=34, alpha=0.82,
                   label=r"Raw $\mathrm{SampEn}_{\mathrm{Roll}}$" if i == 0 else "")
        ax.scatter(i + 0.10 + offsets, sub["SampEn_res"], color="#7570b3", s=34, alpha=0.82, marker="s",
                   label=r"Pitch-residualized $\mathrm{SampEn}_{\mathrm{res}}$" if i == 0 else "")
    ax.plot(x_idx - 0.10, [df_win[df_win["Phase"] == ph]["SampEn_R"].median() for ph in phases], color="#4d6a53", lw=1.6, marker="o", markersize=5)
    ax.plot(x_idx + 0.10, [df_win[df_win["Phase"] == ph]["SampEn_res"].median() for ph in phases], color="#7570b3", lw=1.6, ls="--", marker="s", markersize=5)
    ax.set_xticks(x_idx); ax.set_xticklabels(x_labels)
    ax.set_ylabel("Sample Entropy (SampEn)"); ax.set_title("(c) Raw vs. Pitch-Residualized SampEn")
    ax.legend(fontsize=7.5, frameon=False, loc="upper left"); ax.grid(axis="y", alpha=0.25)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    plt.tight_layout()
    plt.savefig(out_png, dpi=300)
    plt.close(fig)


def run_all(xlsx_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    sheets = {"T0": "test1_with_labels", "T2": "test2_with_labels", "T3": "test3_with_labels"}
    canon = {ph: load_phase(xlsx_path, sh, filt="sos", trim_s=1.0) for ph, sh in sheets.items()}

    edges_t0 = {"pitch": build_edges(canon["T0"][0], 35), "roll": build_edges(canon["T0"][1], 35)}
    edges_union = {
        "pitch": build_edges(np.concatenate([canon[ph][0] for ph in ("T0", "T2", "T3")]), 35),
        "roll": build_edges(np.concatenate([canon[ph][1] for ph in ("T0", "T2", "T3")]), 35),
    }
    edges_dm = {
        "pitch": build_edges(canon["T0"][0] - np.mean(canon["T0"][0]), 35),
        "roll": build_edges(canon["T0"][1] - np.mean(canon["T0"][1]), 35),
    }

    # Clipping across grids
    print("--- CLIPPING (%) ---")
    for ph in ("T0", "T2", "T3"):
        p, r = canon[ph]
        print(f"{ph}: FixedT0 P={clip_fraction(p, edges_t0['pitch']):.2f}% R={clip_fraction(r, edges_t0['roll']):.2f}% | "
              f"DeMean P={clip_fraction(p - np.mean(p), edges_dm['pitch']):.2f}% R={clip_fraction(r - np.mean(r), edges_dm['roll']):.2f}% | "
              f"Union P={clip_fraction(p, edges_union['pitch']):.2f}% R={clip_fraction(r, edges_union['roll']):.2f}%")

    # Window table (Table S1) + PPS surrogates
    rng = np.random.default_rng(42)
    win_rows, pps_pvals, pps_meta = [], [], []
    for ph in ("T0", "T2", "T3"):
        p, r = canon[ph]
        b1, b0, _, _, _ = stats.linregress(p, r)
        r_res = r - (b0 + b1 * p)
        for wi, (a, b) in enumerate(windows(len(p))):
            pw, rw, rrw = p[a:b], r[a:b], r_res[a:b]
            th = mean_period(pw)
            lam4 = divergence_slope(pw, m=3, tau=4, theiler=th)
            obs_s = divergence_slope(pw, m=3, tau=4, theiler=th)
            surr_s = np.array([divergence_slope(pps_surrogate(pw, rng, m=3, tau=4), m=3, tau=4, theiler=th) for _ in range(999)])
            p2 = (1 + np.sum(np.abs(surr_s - np.mean(surr_s)) >= abs(obs_s - np.mean(surr_s)))) / 1000.0
            pps_pvals.append(p2)
            pps_meta.append((ph, wi))

            hp_f, hr_f = h_fixed(pw, edges_t0["pitch"]), h_fixed(rw, edges_t0["roll"])
            hp_u, hr_u = h_fixed(pw, edges_union["pitch"]), h_fixed(rw, edges_union["roll"])
            win_rows.append({
                "Phase": ph, "Win": wi, "Indep_Block": int(wi in (0, 2, 4)),
                "Theiler": th, "lam_tau4": round(lam4, 4), "pps_p2s": round(float(p2), 4),
                "H_P": round(hp_f, 4), "H_R": round(hr_f, 4),
                "dH_fixed": round(abs(hp_f - hr_f), 4),
                "dH_minmax": round(abs(h_minmax(pw, 35) - h_minmax(rw, 35)), 4),
                "dH_union": round(abs(hp_u - hr_u), 4),
                "SD_P": round(float(np.std(pw, ddof=1)), 4),
                "SD_R": round(float(np.std(rw, ddof=1)), 4),
                "SampEn_R": round(sampen(rw), 4),
                "SampEn_res": round(sampen(rrw), 4),
            })

    df_win = pd.DataFrame(win_rows)
    df_win["pps_q_FDR"] = np.round(bh_adjust(pps_pvals), 4)
    df_win.to_csv(out_dir / "TableS1_window_level.csv", index=False)

    print("\n--- PPS SURROGATES (q_FDR < 0.05) ---")
    for ph in ("T0", "T2", "T3"):
        qs = df_win[df_win["Phase"] == ph]["pps_q_FDR"]
        print(f"{ph}: {int((qs < 0.05).sum())}/6 (q in [{qs.min():.4f}, {qs.max():.4f}])")

    # Cycle-level block bootstrap (B=2000, seed=42, 10 cycles truncated to 672 samples)
    cycles = {ph: segment_cycles(*canon[ph]) for ph in ("T0", "T2", "T3")}
    boot_rng = np.random.default_rng(42)
    boot = {k: [] for k in ("T2_fix", "T2_mm", "T2_un", "T3_fix", "T3_mm", "T3_un", "Pair_MM_Fix_T2", "Pair_Un_Fix_T2")}
    for _ in range(2000):
        est = {}
        for ph in ("T0", "T2", "T3"):
            cyc = cycles[ph]
            idx = boot_rng.integers(0, len(cyc), size=10)
            pb = np.concatenate([cyc[i][0] for i in idx])[:WIN_SAMPLES]
            rb = np.concatenate([cyc[i][1] for i in idx])[:WIN_SAMPLES]
            est[ph] = (
                abs(h_fixed(pb, edges_t0["pitch"]) - h_fixed(rb, edges_t0["roll"])),
                abs(h_minmax(pb, 35) - h_minmax(rb, 35)),
                abs(h_fixed(pb, edges_union["pitch"]) - h_fixed(rb, edges_union["roll"])),
            )
        boot["T2_fix"].append(est["T2"][0] - est["T0"][0])
        boot["T2_mm"].append(est["T2"][1] - est["T0"][1])
        boot["T2_un"].append(est["T2"][2] - est["T0"][2])
        boot["T3_fix"].append(est["T3"][0] - est["T0"][0])
        boot["T3_mm"].append(est["T3"][1] - est["T0"][1])
        boot["T3_un"].append(est["T3"][2] - est["T0"][2])
        boot["Pair_MM_Fix_T2"].append((est["T2"][1] - est["T0"][1]) - (est["T2"][0] - est["T0"][0]))
        boot["Pair_Un_Fix_T2"].append((est["T2"][2] - est["T0"][2]) - (est["T2"][0] - est["T0"][0]))

    print("\n--- CYCLE BOOTSTRAP 95% INTERVALS ---")
    for name, arr in boot.items():
        a = np.asarray(arr, dtype=float)
        print(f"{name}: med={np.median(a):.4f}, 95%=[{np.percentile(a, 2.5):.4f}, {np.percentile(a, 97.5):.4f}]")

    # Filter x Trim isolation (Table S2)
    s2_rows = []
    for flt in ("butter_ba", "sos"):
        for tr_s in (0.0, 1.0):
            sigs = {ph: load_phase(xlsx_path, sh, filt=flt, trim_s=tr_s) for ph, sh in sheets.items()}
            aligned = {ph: (sigs[ph][0][22:-22], sigs[ph][1][22:-22]) if tr_s == 0.0 else sigs[ph] for ph in ("T0", "T2", "T3")}
            ed_a = {"pitch": build_edges(aligned["T0"][0], 35), "roll": build_edges(aligned["T0"][1], 35)}
            meds = {
                ph: round(float(np.median([abs(h_fixed(aligned[ph][0][a:b], ed_a["pitch"]) - h_fixed(aligned[ph][1][a:b], ed_a["roll"]))
                                         for a, b in windows(len(aligned[ph][0]))])), 4)
                for ph in ("T0", "T2", "T3")
            }
            s2_rows.append({"Filter": flt, "Trim_s": tr_s, **meds})
    pd.DataFrame(s2_rows).to_csv(out_dir / "TableS2_filter_trim_aligned.csv", index=False)

    make_figure2(df_win, out_dir / "Figure2_final_300dpi.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, default=Path("Experiments.xlsx"))
    parser.add_argument("--out", type=Path, default=Path("runs/final_submission"))
    args = parser.parse_args(args=[] if "ipykernel" in __import__("sys").modules else None)
    run_all(args.input, args.out)
