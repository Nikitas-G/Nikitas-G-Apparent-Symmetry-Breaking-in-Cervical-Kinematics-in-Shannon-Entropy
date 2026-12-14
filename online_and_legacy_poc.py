from collections import deque
from pathlib import Path
import time
import numpy as np
import pandas as pd
from scipy import signal

from cervical_audit import FS, FC, WIN_SAMPLES, build_edges, divergence_slope, get_col, h_fixed, h_minmax, load_phase, mean_period, sampen, windows


class OnlineProcessor:
    def __init__(self, edges_p: np.ndarray, edges_r: np.ndarray, hop_s: float = 2.0):
        self.edges_p = edges_p
        self.edges_r = edges_r
        self.sos = signal.butter(3, FC, fs=FS, output="sos")
        self.zi = [None, None]
        self.buf_p = deque(maxlen=WIN_SAMPLES)
        self.buf_r = deque(maxlen=WIN_SAMPLES)
        self.hop = int(round(hop_s * FS))
        self.n_seen = 0

    def step(self, pitch_deg: float, roll_deg: float):
        for idx, (val, buf) in enumerate(((pitch_deg, self.buf_p), (roll_deg, self.buf_r))):
            if self.zi[idx] is None:
                self.zi[idx] = signal.sosfilt_zi(self.sos) * val
            y, self.zi[idx] = signal.sosfilt(self.sos, [val], zi=self.zi[idx])
            buf.append(float(y[0]))
        self.n_seen += 1
        if len(self.buf_p) == WIN_SAMPLES and (self.n_seen % self.hop == 0):
            t0 = time.perf_counter()
            pa = np.asarray(self.buf_p, dtype=float)
            ra = np.asarray(self.buf_r, dtype=float)
            _ = divergence_slope(pa, m=3, tau=4, theiler=mean_period(pa))
            _ = abs(h_fixed(pa, self.edges_p) - h_fixed(ra, self.edges_r))
            _ = sampen(ra)
            return 1000.0 * (time.perf_counter() - t0)
        return None


def main():
    xlsx_path = Path("Experiments.xlsx")
    sheets = {"T0": "test1_with_labels", "T2": "test2_with_labels", "T3": "test3_with_labels"}
    p0, r0 = load_phase(xlsx_path, sheets["T0"], filt="sos", trim_s=1.0)
    proc = OnlineProcessor(build_edges(p0, 35), build_edges(r0, 35), hop_s=2.0)

    latencies = []
    for sh in (sheets["T0"], sheets["T2"], sheets["T3"]):
        df = pd.read_excel(xlsx_path, sheet_name=sh)
        ps = pd.to_numeric(df[get_col(df, "Pitch")], errors="coerce").dropna().to_numpy(float)
        rs = pd.to_numeric(df[get_col(df, "Roll")], errors="coerce").dropna().to_numpy(float)
        for pv, rv in zip(ps, rs):
            ms = proc.step(float(pv), float(rv))
            if ms is not None:
                latencies.append(ms)

    lat = np.asarray(latencies, dtype=float)
    print(f"OnlineLET updates: {len(lat)} | median: {np.median(lat):.2f} ms | p95: {np.percentile(lat, 95):.2f} ms")

    # Legacy 120-s full-phase min-max reference values
    for ph, sh in sheets.items():
        pl, rl = load_phase(xlsx_path, sh, filt="butter_ba", trim_s=0.0)
        print(f"Legacy 120s min-max {ph}: dH = {abs(h_minmax(pl, 35) - h_minmax(rl, 35)):.4f} bits")


if __name__ == "__main__":
    main()
