from pathlib import Path
import numpy as np
import pandas as pd
from scipy import signal
from scipy.spatial import cKDTree
from scipy.special import digamma

from cervical_audit import FS, WIN_SAMPLES, build_edges, clip_fraction, h_fixed, h_minmax, sampen, kl_knn_shape, divergence_slope


def run_simulations(out_dir: Path, n_trials: int = 1000, seed: int = 42):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    t = np.arange(WIN_SAMPLES) / FS

    ref = -19.0 + 27.0 * np.sin(2.0 * np.pi * 0.2625 * t) + rng.normal(0.0, 0.3, WIN_SAMPLES)
    ed_ref = build_edges(ref, 35)
    ed_dm = build_edges(ref - np.mean(ref), 35)

    h070_f, h070_m = [], []
    h115_f, h115_dm, clips_115 = [], [], []
    h_kurt_mm = []
    se_t0, se_012, se_015 = [], [], []
    knn_ar92, knn_ar90 = [], []

    for _ in range(n_trials):
        phi = rng.uniform(0.0, 2.0 * np.pi)
        x0 = -19.0 + 27.0 * np.sin(2.0 * np.pi * 0.2625 * t + phi) + rng.normal(0.0, 0.3, WIN_SAMPLES)
        mu0 = np.mean(x0)
        base_f = h_fixed(x0, ed_ref)
        base_m = h_minmax(x0, 35)

        x_c = mu0 + 0.70 * (x0 - mu0)
        h070_f.append(h_fixed(x_c, ed_ref) - base_f)
        h070_m.append(h_minmax(x_c, 35) - base_m)

        x_m = (mu0 + 4.02) + 1.08 * (x0 - mu0)
        h115_f.append(h_fixed(x_m, ed_ref) - base_f)
        h115_dm.append(h_fixed(x_m - np.mean(x_m), ed_dm) - base_f)
        clips_115.append(clip_fraction(x_m, ed_ref))

        g_base = rng.normal(0.0, 1.13, WIN_SAMPLES)
        g_base = g_base * (5.24 / (np.max(g_base) - np.min(g_base)))
        split = int(0.92 * WIN_SAMPLES)
        mix = np.concatenate([rng.normal(0.0, 0.92, split), rng.normal(0.0, 2.35, WIN_SAMPLES - split)])
        mix = mix * (1.14 / np.std(mix, ddof=1))
        h_kurt_mm.append(h_minmax(mix, 35) - h_minmax(g_base, 35))

        r_clean = 1.1309 * np.sqrt(2.0) * np.sin(2.0 * np.pi * 0.2625 * t + phi)
        se_t0.append(sampen(r_clean + rng.normal(0.0, 0.12, WIN_SAMPLES)))
        se_012.append(sampen(0.7021 * r_clean + rng.normal(0.0, 0.12, WIN_SAMPLES)))
        se_015.append(sampen(0.7021 * r_clean + rng.normal(0.0, 0.15, WIN_SAMPLES)))

        ar92 = signal.lfilter([1.0], [1.0, -0.92], rng.normal(0.0, 1.0, WIN_SAMPLES))
        ar90 = signal.lfilter([1.0], [1.0, -0.90], rng.normal(0.0, 1.0, WIN_SAMPLES))
        knn_ar92.append(kl_knn_shape(ar92, k=5, theiler=20))
        knn_ar90.append(kl_knn_shape(ar90, k=5, theiler=20))

    sin_noisy = 20.0 * np.sin(2.0 * np.pi * 0.2625 * t) + rng.normal(0.0, 0.3, WIN_SAMPLES)
    lam_sin = divergence_slope(sin_noisy, m=3, tau=4, theiler=85)

    dt = 0.005
    xyz = np.zeros((15000, 3), dtype=float)
    xyz[0] = [1.0, 1.0, 1.0]
    for i in range(14999):
        x, y, z = xyz[i]
        xyz[i + 1] = xyz[i] + dt * np.array([10.0 * (y - x), x * (28.0 - z) - y, x * y - (8.0 / 3.0) * z])
    lam_lor = divergence_slope(xyz[5000::9, 0][:WIN_SAMPLES], m=3, tau=4, theiler=30)

    table = pd.DataFrame([
        {"Regime": "Contraction 0.70x", "Value": f"{np.mean(h070_f):.3f} ± {np.std(h070_f):.3f} / {np.mean(h070_m):.3f} ± {np.std(h070_m):.3f}"},
        {"Regime": "Matched clipping (1.08x + 4.02 deg)", "Value": f"clip={np.mean(clips_115):.1f}%, H_fix={np.mean(h115_f):.3f} ± {np.std(h115_f):.3f}, H_dm={np.mean(h115_dm):.3f} ± {np.std(h115_dm):.3f}"},
        {"Regime": "Kurtosis/RoM +33% shape", "Value": f"H_minmax={np.mean(h_kurt_mm):.3f} ± {np.std(h_kurt_mm):.3f}"},
        {"Regime": "SNR contraction (0.7021x, 0.12/0.15 deg)", "Value": f"{np.mean(se_t0):.3f} -> {np.mean(se_012):.3f} -> {np.mean(se_015):.3f}"},
        {"Regime": "KL-kNN AR(1) rho=0.92 vs 0.90", "Value": f"{np.mean(knn_ar92):.3f} ± {np.std(knn_ar92):.3f} / {np.mean(knn_ar90):.3f} ± {np.std(knn_ar90):.3f}"},
        {"Regime": "Divergence sinusoid / Lorenz x(t)", "Value": f"{lam_sin:.4f} / {lam_lor:.4f} s^-1"},
    ])
    table.to_csv(out_dir / "Table6_monte_carlo.csv", index=False)
    print(table.to_string(index=False))


if __name__ == "__main__":
    run_simulations(Path("runs/final_submission"))
