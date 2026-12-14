from pathlib import Path
import numpy as np
import pandas as pd

from cervical_audit import (
    FS, WIN_SAMPLES, bh_adjust, build_edges, divergence_slope,
    h_fixed, load_phase, mean_period, sampen, windows
)


def iaaft_surr(x: np.ndarray, rng: np.random.Generator, max_iter: int = 100) -> np.ndarray:
    x_sorted = np.sort(x)
    amp = np.abs(np.fft.rfft(x))
    r = rng.permutation(x)
    for _ in range(max_iter):
        s = np.fft.irfft(amp * np.exp(1j * np.angle(np.fft.rfft(r))), len(x))
        r_new = np.empty_like(x)
        r_new[np.argsort(s)] = x_sorted
        if np.array_equal(r, r_new):
            break
        r = r_new
    return r


def end_matched_subseg(x: np.ndarray, target_len: int) -> np.ndarray:
    best_cost, best_s = np.inf, 0
    for s in range(0, len(x) - target_len + 1):
        seg = x[s : s + target_len]
        cost = abs(seg[-1] - seg[0]) + 5.0 * abs((seg[1] - seg[0]) - (seg[-1] - seg[-2]))
        if cost < best_cost:
            best_cost, best_s = cost, s
    return x[best_s : best_s + target_len]


def run_sensitivity(xlsx_path: Path, out_dir: Path):
    out_dir.mkdir(parents=True, exist_ok=True)
    sheets = {"T0": "test1_with_labels", "T2": "test2_with_labels", "T3": "test3_with_labels"}
    canon = {ph: load_phase(xlsx_path, sh, filt="sos", trim_s=1.0) for ph, sh in sheets.items()}

    # 24-configuration grid for Table 5
    grid_rows = []
    for fit_s in ((0.05, 0.35), (0.05, 0.50), (0.10, 0.75)):
        for m_val in (3, 4):
            for tau_val in (4, 12):
                for th_mode in ("adaptive", "fixed_90"):
                    meds = {}
                    for ph in ("T0", "T2", "T3"):
                        p, _ = canon[ph]
                        vals = []
                        for a, b in windows(len(p)):
                            pw = p[a:b]
                            th = mean_period(pw) if th_mode == "adaptive" else 90
                            vals.append(divergence_slope(pw, m=m_val, tau=tau_val, theiler=th, fit_s=fit_s))
                        meds[ph] = round(float(np.median(vals)), 4)
                    grid_rows.append({
                        "fit_s": str(fit_s), "m": m_val, "tau": tau_val, "theiler": th_mode,
                        "T0": meds["T0"], "T2": meds["T2"], "T3": meds["T3"],
                    })
    df_grid = pd.DataFrame(grid_rows)
    df_grid.to_csv(out_dir / "Table5_24_config_grid.csv", index=False)
    print(df_grid.to_string(index=False))

    # 999 end-matched 26-s IAAFT surrogates across all 18 windows + BH-FDR
    rng = np.random.default_rng(42)
    em_len = int(round(26.0 * FS))
    iaaft_rows, p_raw = [], []
    for ph in ("T0", "T2", "T3"):
        p, _ = canon[ph]
        for wi, (a, b) in enumerate(windows(len(p))):
            seg = end_matched_subseg(p[a:b], em_len)
            th = mean_period(seg)
            obs = divergence_slope(seg, m=3, tau=4, theiler=th, fit_s=(0.05, 0.50))
            surrs = np.array([divergence_slope(iaaft_surr(seg, rng), m=3, tau=4, theiler=th, fit_s=(0.05, 0.50)) for _ in range(999)])
            p2 = (1 + np.sum(np.abs(surrs - np.mean(surrs)) >= abs(obs - np.mean(surrs)))) / 1000.0
            p_raw.append(p2)
            iaaft_rows.append({"Phase": ph, "Win": wi, "obs_lam": round(obs, 4), "p_2s": round(float(p2), 4)})
    df_iaaft = pd.DataFrame(iaaft_rows)
    df_iaaft["q_FDR"] = np.round(bh_adjust(p_raw), 4)
    df_iaaft.to_csv(out_dir / "IAAFT_999_all18_windows.csv", index=False)


if __name__ == "__main__":
    run_sensitivity(Path("Experiments.xlsx"), Path("runs/final_submission"))
