"""Static matplotlib summary of the simulated NDF panel (reads data.json from ndf_pipeline.py)."""
import json, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "data.json"))
K, N, TR = d["meta"]["pairs"], d["meta"]["n"], d["meta"]["train"]
x = np.arange(N); dates = d["meta"]["dates"]
tick = np.arange(0, N, 130); lab = [dates[i][:7] for i in tick]
sel = "USDKRW"; s = d["pairs"][sel]["series"]
a = lambda v: np.array([np.nan if u is None else u for u in v], float)

fig, ax = plt.subplots(2, 3, figsize=(17, 9)); ax = ax.ravel()
ax[0].plot(x, a(s["basis"]), lw=.9, label="NDF basis"); ax[0].plot(x, a(s["fv"]), lw=1.4, label="Kalman fair value")
p = a(s["prob"]) > .5; ax[0].fill_between(x, *ax[0].get_ylim(), where=p, color="C3", alpha=.12, label="stress regime")
ax[0].axvline(TR, ls="--", c="k", lw=.8); ax[0].set(title=f"{sel} 1M NDF basis (SIMULATED)", ylabel="bp, annualised")
ax[1].plot(x, a(s["z"]), lw=.9); [ax[1].axhline(v, ls=":", c="k") for v in (-1.5, 1.5)]
ax[1].set(title="Kalman z-score", ylabel="z (std units)")
ax[2].plot(x, a(s["vol_g"]), label="GARCH(1,1)-t"); ax[2].plot(x, a(s["vol_e"]), label="EWMA 0.94", lw=.8)
ax[2].set(title="Spot volatility", ylabel="% annualised")
ev = d["common"]["pca"]["ev"]; L = np.array(d["common"]["pca"]["load"])
ax[3].bar(np.arange(6) - .27, L[0], .27, label="PC1"); ax[3].bar(np.arange(6), L[1], .27, label="PC2"); ax[3].bar(np.arange(6) + .27, L[2], .27, label="PC3")
ax[3].set_xticks(range(6)); ax[3].set_xticklabels([k[3:] for k in K]); ax[3].set(title=f"PCA loadings (PC1 = {ev[0]:.1f}% of variance)", ylabel="loading")
pt = d["common"]["portfolio"]; xo = np.arange(TR, N)
ax[4].plot(xo, pt["base"]["cum"], label="portfolio"); ax[4].plot(xo, pt["regime"]["cum"], label="regime-filtered")
ax[4].set(title="Out-of-sample cumulative net P&L", ylabel="USD thousands")
h = d["pairs"][sel]["hist"]; ax[5].bar(h["x"], h["y"], width=.24, alpha=.5, label="empirical")
ax[5].plot(h["x"], h["npdf"], "k--", label="normal"); ax[5].plot(h["x"], h["tpdf"], label=f"Student-t (nu={h['nu']:.1f})")
ax[5].set(title="GARCH standardised residuals", xlabel="standardised residual (std units)", ylabel="density")
for i in (0, 1, 2): ax[i].set_xticks(tick); ax[i].set_xticklabels(lab, rotation=0, fontsize=8); ax[i].set_xlabel("date")
ax[4].set_xticks(tick[tick >= TR]); ax[4].set_xticklabels([dates[i][:7] for i in tick[tick >= TR]], fontsize=8); ax[4].set_xlabel("date")
ax[3].set_xlabel("pair")
for q in ax: q.legend(fontsize=8); q.grid(alpha=.25)
fig.suptitle("Asia NDF 1M basis monitor, simulated data, as of 17 Dec 2026", y=.995)
fig.tight_layout(); fig.savefig("ndf_summary.png", dpi=130)
