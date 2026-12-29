"""Response spectra (median over all directions) of the motions of run.py against four NGA-West2 models.

Use: python compare.py <folder>. Needs the package pygmm.
"""

import sys
import warnings

import numpy as np
import pygmm

warnings.filterwarnings("ignore")
D = np.load(sys.argv[1] + "/runs.npz"); dt = float(D["dt"]); T = np.array([1., 1.5, 2., 3., 5.])
def rotd50(a):  # [2, nt] -> value per period
    nt = 2 * a.shape[-1]; f = np.fft.rfftfreq(nt, dt); A = np.fft.rfft(a, nt); w = 2 * np.pi * f; th = np.radians(np.arange(0, 180, 3)); out = []
    for t in T:
        w0 = 2 * np.pi / t; u = np.fft.irfft(-A / (w0**2 - w**2 + 2j * .05 * w0 * w), nt); r = np.abs(np.cos(th)[:, None] * u[0] + np.sin(th)[:, None] * u[1]).max(1); out.append(w0**2 * np.median(r) / 9.81)
    return out
M = dict(ASK14=pygmm.AbrahamsonSilvaKamai2014, BSSA14=pygmm.BooreStewartSeyhanAtkinson2014, CB14=pygmm.CampbellBozorgnia2014, CY14=pygmm.ChiouYoungs2014); cache = {}
def model(mag, x, width):
    k = (mag, x)
    if k not in cache:
        r = []
        for m in M.values():
            s = pygmm.Scenario(mag=mag, dist_jb=x, dist_rup=np.hypot(x, 3.), dist_x=x, dist_y0=0, dip=90, v_s30=500., mechanism="SS", depth_tor=3., depth_hyp=9., width=width, on_hanging_wall=False, region="california", site_cond="soil")
            g = m(s); r.append(np.r_[np.log(g.interp_spec_accels(T)), np.log(g.pgv if g.pgv is not None else np.nan)])
        cache[k] = np.nanmean(r, 0)
    return cache[k]
mags = sorted({k.split("_")[1] for k in D.files if k.startswith("a_")}); R = []
for mag in mags:
    for s in range(100):
        if f"a_{mag}_{s}" not in D.files: break
        a, v, x = (D[f"{q}_{mag}_{s}"] for q in "avx")
        for i in range(len(x)):
            th = np.radians(np.arange(0, 180, 3)); pgv = np.median(np.abs(np.cos(th)[:, None] * v[i, 0] + np.sin(th)[:, None] * v[i, 1]).max(1)) * 100
            R.append(np.r_[float(mag), s, x[i] / 1000, np.log(np.r_[rotd50(a[i]), pgv]) - model(float(mag), float(x[i] / 1000), float(D[f"width_{mag}"]) / 1000)])
R = np.array(R); print("simulated over model (median of the ratio) | periods", T, "PGV")
for m in mags:
    q = R[R[:, 0] == float(m)]; print("M", m, "all", np.exp(np.median(q[:, 3:], 0)).round(2), "scatter ln", q[:, 3:].std(0).round(2), "between events", np.array([q[q[:, 1] == s][:, 3:].mean(0) for s in np.unique(q[:, 1])]).std(0).round(2))
    for lo, hi in ((0, 3.5), (3.5, 12), (12, 25), (25, 45), (45, 70)): z = q[(q[:, 2] > lo) & (q[:, 2] <= hi)]; print("     %2.0f-%2.0f km" % (lo, hi), np.exp(np.median(z[:, 3:], 0)).round(2))
