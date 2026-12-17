"""Monte-Carlo comparison: Kalman filter vs rolling/EWMA/expanding estimators for AUDNZD. ALL DATA SIMULATED."""
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from numba import njit
from scipy.optimize import minimize

T, SPLIT, COST = 2520, 1260, 1.5e-4

# ---------------------------- simulators ----------------------------
def sim(rng, kappa=6.0, sig_stat=0.02, sig_m=0.0008, sig_meas=0.0005, df=None, jump=0.0, rw=False):
    phi = 1.0 if rw else np.exp(-kappa/252); sig_e = sig_stat*np.sqrt(1-np.exp(-2*kappa/252))
    draw = (lambda: rng.standard_t(df, T)/np.sqrt(df/(df-2))) if df else (lambda: rng.normal(size=T))
    m = np.cumsum(sig_m*draw())
    if jump: m[int(0.75*T):] += jump
    eta = sig_e*draw(); y = np.zeros(T)
    for t in range(1, T): y[t] = phi*y[t-1] + eta[t]
    return m + y + rng.normal(0, sig_meas, T), m, y

# ---------------------------- Kalman (numba, 2x2 hand-unrolled) ----------------------------
@njit(cache=True)
def kfA(x, sm2, sy2, r, ph):
    T = len(x); m = np.zeros(T); g = np.zeros(T); ll = 0.0
    mm, yy = x[0], 0.0; p00, p01, p11 = 1e-2, 0.0, sy2/(1-ph*ph+1e-12)
    for t in range(T):
        mp, yp = mm, ph*yy
        q00, q01, q11 = p00+sm2, ph*p01, ph*ph*p11+sy2
        S = q00+2*q01+q11+r; e = x[t]-mp-yp
        a, b = q00+q01, q01+q11; k0, k1 = a/S, b/S
        mm, yy = mp+k0*e, yp+k1*e
        p00, p01, p11 = q00-k0*a, q01-k0*b, q11-k1*b
        m[t], g[t] = mm, yy; ll += -0.5*(np.log(2*np.pi*S)+e*e/S)
    return m, g, ll

@njit(cache=True)
def kfB(a, n, qa2, qb2, r):
    T = len(a); th = np.zeros((T, 2)); al, be = 0.0, 1.0; p00, p01, p11 = 1.0, 0.0, 1.0; ll = 0.0
    for t in range(T):
        q00, q01, q11 = p00+qa2, p01, p11+qb2
        h0, h1 = q00+q01*n[t], q01+q11*n[t]; S = h0+h1*n[t]+r; e = a[t]-al-be*n[t]
        k0, k1 = h0/S, h1/S; al += k0*e; be += k1*e
        p00, p01, p11 = q00-k0*h0, q01-k0*h1, q11-k1*h1
        th[t, 0], th[t, 1] = al, be; ll += -0.5*(np.log(2*np.pi*S)+e*e/S)
    return th, ll

def fitA(x):
    f = lambda p: -kfA(x, np.exp(2*p[0]), np.exp(2*p[1]), np.exp(2*p[2]), 1/(1+np.exp(-p[3])))[2]
    best = min((minimize(f, p0, method="Nelder-Mead", options=dict(maxiter=3000, xatol=1e-4, fatol=1e-7))
                for p0 in ([-7,-5,-7,3.0], [-8,-4.5,-8,2.0], [-6,-6,-7,4.0])), key=lambda r: r.fun)
    return np.exp(best.x[:3]), 1/(1+np.exp(-best.x[3]))
def kalmanA(x):
    (sm, sy, se), ph = fitA(x[:SPLIT]); m, g, _ = kfA(x, sm**2, sy**2, se**2, ph); return m, g, ph

# ---------------------------- benchmark estimators of the mean ----------------------------
def roll_mean(x, w):
    c = np.cumsum(np.r_[0, x]); i = np.arange(1, len(x)+1); lo = np.maximum(i-w, 0); return (c[i]-c[lo])/(i-lo)
def ewma(x, hl): return pd.Series(x).ewm(halflife=hl, adjust=False).mean().values
def expanding(x): return np.cumsum(x)/np.arange(1, len(x)+1)

def roll_ols(a, n, w):
    c = lambda v: np.cumsum(np.r_[0, v]); i = np.arange(1, len(a)+1); lo = np.maximum(i-w, 0); N = (i-lo).astype(float)
    S = lambda v: c(v)[i]-c(v)[lo]
    sx, sy, sxx, sxy = S(n), S(a), S(n*n), S(n*a)
    den = sxx - sx*sx/N; be = np.where(den > 1e-12, (sxy - sx*sy/N)/np.where(den > 1e-12, den, 1), 1.0)
    return sy/N - be*sx/N, be

# ---------------------------- trading wrapper ----------------------------
def trade(gap, x):
    """position = -gap/(2 s), s = std of gap in training half (same normalisation for every method)."""
    s = gap[:SPLIT].std(); pos = -np.clip(gap/(2*s), -1, 1)
    ret = np.diff(x); pnl = pos[:-1]*ret - np.abs(np.diff(pos, prepend=0))[:-1]*COST
    p = pnl[SPLIT:]; turn = np.abs(np.diff(pos))[SPLIT:].sum()/ (len(p)/252)
    return p.mean()/p.std()*np.sqrt(252) if p.std() > 0 else 0.0, turn

METHODS = ["Expanding mean", "Rolling 20d", "Rolling 60d", "Rolling 120d", "EWMA (hl=30d)", "Kalman (MLE)"]
def run_methods(x, y_true):
    km, kg, ph = kalmanA(x)
    gaps = {"Expanding mean": x-expanding(x), "Rolling 20d": x-roll_mean(x, 20), "Rolling 60d": x-roll_mean(x, 60),
            "Rolling 120d": x-roll_mean(x, 120), "EWMA (hl=30d)": x-ewma(x, 30), "Kalman (MLE)": kg}
    out = {}
    for k, g in gaps.items():
        sh, tu = trade(g, x); out[k] = (sh, tu, np.sqrt(np.mean((g[SPLIT:]-y_true[SPLIT:])**2)))
    return out, km

SCEN = {"S1: well specified": dict(),
        "S2: fat tails (t3) + 4% level jump": dict(df=3, jump=0.04),
        "S3: no mean reversion (random walk)": dict(rw=True)}

if __name__ == "__main__":
    rng = np.random.default_rng(11); NMC = 150
    res = {s: {m: [] for m in METHODS} for s in SCEN}
    for s, kw in SCEN.items():
        for _ in range(NMC):
            x, m, y = sim(rng, **kw); o, _ = run_methods(x, y)
            for k in METHODS: res[s][k].append(o[k])
    rows = []
    for s in SCEN:
        for k in METHODS:
            v = np.array(res[s][k]); rows.append([s, k, v[:,0].mean(), np.median(v[:,0]), np.percentile(v[:,0], 5), (v[:,0] > 0).mean()*100, v[:,1].mean(), v[:,2].mean()*1e4])
    df = pd.DataFrame(rows, columns=["Scenario","Method","Mean Sharpe","Median Sharpe","5th pct Sharpe","% paths Sharpe>0","Turnover (units/yr)","RMSE gap (bp)"])
    pd.set_option("display.width", 250); print(df.round(2).to_string(index=False)); df.to_csv("comparison_table.csv", index=False)

    # ---- Fig 4: fair-value tracking ----
    rng2 = np.random.default_rng(5); x, m, y = sim(rng2); km, kg, ph = kalmanA(x)
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8)); sl = slice(1500, 2000); t = np.arange(T)[sl]
    ax[0].plot(t, m[sl], "k", lw=2, label="true fair value $m_t$ (simulated)")
    for lab, est, c in [("Rolling 20d", roll_mean(x, 20), "tab:green"), ("Rolling 120d", roll_mean(x, 120), "tab:orange"),
                        ("EWMA (hl=30d)", ewma(x, 30), "tab:purple"), ("Kalman (MLE)", km, "tab:red")]:
        ax[0].plot(t, est[sl], lw=1.1, c=c, label=lab)
    ax[0].set_xlabel("trading day"); ax[0].set_ylabel("log AUDNZD (dimensionless)"); ax[0].legend(fontsize=8); ax[0].set_title("Tracking of latent fair value (single simulated path)")
    ws = [5, 10, 20, 40, 60, 90, 120, 180, 250, 400]; mc = 80; E = np.zeros((mc, len(ws))); EK = np.zeros(mc); EE = np.zeros(mc)
    for i in range(mc):
        x, m, y = sim(rng2); km, _, _ = kalmanA(x); EK[i] = np.sqrt(np.mean((km[SPLIT:]-m[SPLIT:])**2)); EE[i] = np.sqrt(np.mean((ewma(x, 30)[SPLIT:]-m[SPLIT:])**2))
        for j, w in enumerate(ws): E[i, j] = np.sqrt(np.mean((roll_mean(x, w)[SPLIT:]-m[SPLIT:])**2))
    ax[1].plot(ws, E.mean(0)*1e4, "o-", label="Rolling mean"); ax[1].axhline(EK.mean()*1e4, c="r", lw=2, label="Kalman (MLE, frozen params)")
    ax[1].axhline(EE.mean()*1e4, c="tab:purple", ls="--", label="EWMA (hl=30d)"); ax[1].set_xscale("log")
    ax[1].set_xlabel("rolling window length (trading days)"); ax[1].set_ylabel("RMSE of fair-value estimate (bp of log price)")
    ax[1].set_title(f"Bias-variance trade-off (mean of {mc} simulated paths)"); ax[1].legend()
    plt.tight_layout(); plt.savefig("fig4_fairvalue_tracking.png", dpi=130); plt.close()

    # ---- Fig 5: Sharpe distributions by scenario ----
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.8), sharey=True)
    for a_, s in zip(ax, SCEN):
        a_.boxplot([[r[0] for r in res[s][k]] for k in METHODS], showfliers=False); a_.set_xticklabels(METHODS, rotation=35, ha="right", fontsize=8)
        a_.axhline(0, c="k", lw=.8); a_.set_title(s, fontsize=10); a_.set_ylabel("out-of-sample Sharpe (net, annualised)")
    plt.tight_layout(); plt.savefig("fig5_sharpe_by_scenario.png", dpi=130); plt.close()

    # ---- Fig 6: dynamic hedge ratio ----
    def simB(rng, sb=0.001):
        n = np.log(0.65)+np.cumsum(rng.normal(0, .006, T)); al = np.cumsum(rng.normal(0, 3e-4, T)); be = 1+np.cumsum(rng.normal(0, sb, T))
        ph = np.exp(-6/252); e = np.zeros(T)
        for t in range(1, T): e[t] = ph*e[t-1]+rng.normal(0, .02*np.sqrt(1-ph**2))
        return al+be*n+e+rng.normal(0, 5e-4, T), n, al, be
    def kalB(a, n):
        f = lambda p: -kfB(a[:SPLIT], n[:SPLIT], np.exp(2*p[0]), np.exp(2*p[1]), np.exp(2*p[2]))[1]
        r = min((minimize(f, p0, method="Nelder-Mead", options=dict(maxiter=3000)) for p0 in ([-8,-8,-4], [-9,-7,-5])), key=lambda r: r.fun)
        return kfB(a, n, np.exp(2*r.x[0]), np.exp(2*r.x[1]), np.exp(2*r.x[2]))[0][:, 1]
    rng3 = np.random.default_rng(21); wsB = [30, 60, 120, 250, 500]; mcB = 60; EB = np.zeros((mcB, len(wsB))); EKB = np.zeros(mcB); EOB = np.zeros(mcB)
    for i in range(mcB):
        a, n, al, be = simB(rng3); EKB[i] = np.sqrt(np.mean((kalB(a, n)[SPLIT:]-be[SPLIT:])**2))
        EOB[i] = np.sqrt(np.mean((np.full(T-SPLIT, 1.0)-be[SPLIT:])**2))
        for j, w in enumerate(wsB): EB[i, j] = np.sqrt(np.mean((roll_ols(a, n, w)[1][SPLIT:]-be[SPLIT:])**2))
    a, n, al, be = simB(np.random.default_rng(3))
    fig, ax = plt.subplots(1, 2, figsize=(14, 4.8)); b0 = 300
    ax[0].plot(np.arange(T)[b0:], be[b0:], "k", lw=2, label="true $\\beta_t$ (simulated)"); ax[0].plot(np.arange(T)[b0:], roll_ols(a, n, 120)[1][b0:], label="rolling OLS 120d", c="tab:orange")
    ax[0].plot(np.arange(T)[b0:], roll_ols(a, n, 500)[1][b0:], label="rolling OLS 500d", c="tab:green"); ax[0].plot(np.arange(T)[b0:], kalB(a, n)[b0:], c="r", label="Kalman (MLE)")
    ax[0].set_xlabel("trading day"); ax[0].set_ylabel("hedge ratio $\\beta_t$ (dimensionless)"); ax[0].legend(fontsize=8); ax[0].set_title("Hedge-ratio tracking (single simulated path)")
    ax[1].plot(wsB, EB.mean(0), "o-", label="rolling OLS"); ax[1].axhline(EKB.mean(), c="r", lw=2, label="Kalman (MLE)"); ax[1].axhline(EOB.mean(), c="gray", ls=":", label="fixed $\\beta=1$ (structural null)")
    ax[1].set_xscale("log"); ax[1].set_xlabel("rolling window length (trading days)"); ax[1].set_ylabel("RMSE of $\\hat\\beta_t$ (dimensionless)"); ax[1].legend(); ax[1].set_title(f"Hedge-ratio RMSE (mean of {mcB} simulated paths)")
    plt.tight_layout(); plt.savefig("fig6_hedge_ratio.png", dpi=130); plt.close()
    print("\nFair value RMSE (bp): Kalman %.1f | EWMA %.1f | best rolling %.1f at w=%d" % (EK.mean()*1e4, EE.mean()*1e4, E.mean(0).min()*1e4, ws[E.mean(0).argmin()]))
    print("Hedge ratio RMSE: Kalman %.4f | fixed beta=1 %.4f | rolling:" % (EKB.mean(), EOB.mean()), dict(zip(wsB, EB.mean(0).round(4))))
