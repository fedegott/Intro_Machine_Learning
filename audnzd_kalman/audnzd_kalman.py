"""Kalman-filter toolkit for AUDNZD (SIMULATED data; replace with real closes)."""
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import minimize

rng = np.random.default_rng(7)
T = 2520                                   # ~10y of daily bars
# ---------------- 1. simulate a two-leg system (SIMULATED) ----------------
kappa, dt = 6.0, 1/252                     # OU speed -> half-life ln2/kappa ~ 29 trading days
phi_true = np.exp(-kappa*dt)
sig_e_stat = 0.02                          # stationary std of the spread
sig_e = sig_e_stat*np.sqrt(1-phi_true**2)
n = np.log(0.65) + np.cumsum(rng.normal(0, 0.006, T))      # log NZDUSD
alpha = np.cumsum(rng.normal(0, 0.0003, T))                # intercept drift
beta = 1.0 + np.cumsum(rng.normal(0, 0.0004, T))           # hedge ratio drift
e = np.zeros(T)
for t in range(1, T): e[t] = phi_true*e[t-1] + rng.normal(0, sig_e)
a = alpha + beta*n + e + rng.normal(0, 0.0005, T)          # log AUDUSD (+ quote noise)
x = a - n                                                   # log AUDNZD cross
ret = np.diff(x, prepend=x[0])

# ---------------- 2. generic Kalman filter ----------------
def kf(y, H, F, Q, R, x0, P0):
    T, k = H.shape
    xs, Ps, es, Ss = np.zeros((T,k)), np.zeros((T,k,k)), np.zeros(T), np.zeros(T)
    xf, Pf = x0.copy(), P0.copy(); ll = 0.0
    for t in range(T):
        xp = F@xf; Pp = F@Pf@F.T + Q                 # predict
        h = H[t]; S = h@Pp@h + R; innov = y[t]-h@xp  # innovation, its variance
        K = Pp@h/S                                   # gain
        xf = xp + K*innov; Pf = Pp - np.outer(K, h)@Pp   # update
        xs[t], Ps[t], es[t], Ss[t] = xf, Pf, innov, S
        ll += -0.5*(np.log(2*np.pi*S) + innov**2/S)
    return xs, Ps, es, Ss, ll

# ---------------- 3. Model A: local level + AR(1) (fair value + OU gap) ----------------
def modelA(p):
    sm, sy, se = np.exp(p[:3]); ph = 1/(1+np.exp(-p[3]))
    return sm, sy, se, ph
def runA(p, y):
    sm, sy, se, ph = modelA(p)
    F = np.diag([1.0, ph]); Q = np.diag([sm**2, sy**2]); H = np.ones((len(y),2))
    return kf(y, H, F, Q, se**2, np.array([y[0], 0.0]), np.diag([1e-2, sy**2/(1-ph**2)]))
def fitA(y):
    best = None
    for p0 in ([-7,-5,-7,3.0], [-8,-4.5,-8,2.0]):
        r = minimize(lambda p: -runA(p, y)[-1], p0, method="Nelder-Mead",
                     options=dict(maxiter=4000, xatol=1e-4, fatol=1e-6))
        if best is None or r.fun < best.fun: best = r
    return best

split = T//2
resA = fitA(x[:split])
sm, sy, se, ph = modelA(resA.x)
hl = np.log(2)/-np.log(ph)
print(f"Model A (fit on first {split} obs): sigma_m={sm:.5f} sigma_y={sy:.5f} sigma_eps={se:.5f} "
      f"phi={ph:.4f} (true {phi_true:.4f}) half-life={hl:.1f}d (true {np.log(2)/kappa*252:.1f}d)")
xsA, PsA, esA, SsA, llA = runA(resA.x, x)        # parameters frozen after split -> OOS filtering
m_f, y_f = xsA[:,0], xsA[:,1]; y_sd = np.sqrt(PsA[:,1,1])

# steady-state gain of the plain local-level model <-> EWMA
q, r = sm**2, se**2
P = (q+np.sqrt(q*q+4*q*r))/2; K = P/(P+r)
print(f"Local-level steady-state gain K={P/(P+r):.4f} -> EWMA span ~ {2/K-1:.1f} days")

# ---------------- 4. Model B: dynamic hedge ratio  a_t = alpha_t + beta_t n_t + eps ----------------
def runB(p, a, n):
    qa, qb, r = np.exp(p)
    H = np.column_stack([np.ones_like(n), n])
    return kf(a, H, np.eye(2), np.diag([qa**2, qb**2]), r**2, np.array([0.0, 1.0]), np.diag([1.0, 1.0]))
rB = minimize(lambda p: -runB(p, a[:split], n[:split])[-1], [-8,-8,-4], method="Nelder-Mead",
              options=dict(maxiter=4000, xatol=1e-4, fatol=1e-6))
qa, qb, rB_ = np.exp(rB.x)
print(f"Model B: sigma_alpha={qa:.5f} sigma_beta={qb:.5f} sigma_obs={rB_:.5f} (true sigma_beta=0.0004)")
xsB, PsB, esB, SsB, llB = runB(rB.x, a, n)
zB = esB/np.sqrt(SsB)

# ---------------- 5. Out-of-sample strategy comparison (SIMULATED) ----------------
def pnl(pos, cost_bp=1.5):
    pos = np.clip(pos, -1, 1); gross = pos[:-1]*ret[1:]       # position set at close t, earns t+1
    turn = np.abs(np.diff(pos, prepend=0))[:-1]
    return gross - turn*cost_bp*1e-4
sig_stat = sy/np.sqrt(1-ph**2)
posK = -y_f/(2*sig_stat)                                       # Kalman OU gap, 2-sigma = full size
w = 60; mu = np.convolve(x, np.ones(w)/w, mode="full")[:T]; sd = np.array([x[max(0,i-w+1):i+1].std() if i>5 else 1 for i in range(T)])
posR = -np.where(np.arange(T) > w, (x-mu)/(2*sd), 0)           # rolling 60d z-score benchmark
def stats(p):
    p = p[split:]; return p.mean()*252, p.std()*np.sqrt(252), p.mean()/p.std()*np.sqrt(252)
for name, pos in [("Kalman OU gap", posK), ("Rolling 60d z", posR)]:
    ar, av, sh = stats(pnl(pos)); print(f"{name:15s} OOS ann.ret={ar*100:6.2f}%  ann.vol={av*100:5.2f}%  Sharpe={sh:5.2f}")

# ---------------- 6. Plots ----------------
t = np.arange(T); sl = slice(split, T)
fig, ax = plt.subplots(3, 1, figsize=(11, 10), sharex=True)
ax[0].plot(t, np.exp(x), lw=.8, label="AUDNZD (simulated)"); ax[0].plot(t, np.exp(m_f), "r", lw=1.5, label="Kalman fair value $\\exp(\\hat m_t)$")
ax[0].axvline(split, c="k", ls=":"); ax[0].set_ylabel("AUDNZD (price)"); ax[0].legend(); ax[0].set_title("Model A: local level + AR(1) gap (simulated data)")
ax[1].plot(t, y_f, label="filtered gap $\\hat y_t$"); ax[1].plot(t, e*0 + (x - (alpha + (beta-1)*n)) - (x-(alpha+(beta-1)*n)).mean(), alpha=.0)
ax[1].fill_between(t, y_f-2*y_sd, y_f+2*y_sd, alpha=.2, label="$\\pm2$ filter s.d."); ax[1].axvline(split, c="k", ls=":")
ax[1].set_ylabel("log-gap (dimensionless)"); ax[1].legend()
cum = lambda p: np.cumsum(np.r_[0, p])
ax[2].plot(t[split:], cum(pnl(posK)[split:])[:T-split], label="Kalman OU gap"); ax[2].plot(t[split:], cum(pnl(posR)[split:])[:T-split], label="Rolling 60d z-score")
ax[2].set_ylabel("cumulative log-return (OOS, net 1.5bp/turn)"); ax[2].set_xlabel("trading day"); ax[2].legend()
plt.tight_layout(); plt.savefig("fig1_modelA.png", dpi=130); plt.close()

fig, ax = plt.subplots(2, 1, figsize=(11, 7), sharex=True)
for i, (nm, tru) in enumerate([("$\\beta_t$ (hedge ratio)", beta), ("$\\alpha_t$ (intercept)", alpha)]):
    j = 1-i
    b0 = 150; s = np.sqrt(PsB[:,j,j]); ax[i].plot(t[b0:], xsB[b0:,j], label="Kalman estimate"); ax[i].plot(t[b0:], tru[b0:], "k--", lw=1, label="true (simulated)")
    ax[i].fill_between(t[b0:], (xsB[:,j]-2*s)[b0:], (xsB[:,j]+2*s)[b0:], alpha=.2); ax[i].set_ylabel(nm); ax[i].legend()
ax[1].set_xlabel("trading day"); ax[0].set_title("Model B: time-varying hedge ratio (simulated data)")
plt.tight_layout(); plt.savefig("fig2_modelB.png", dpi=130); plt.close()

zA = (esA/np.sqrt(SsA))[split:]
def acf(z, L=30): z = z-z.mean(); return np.array([np.sum(z[k:]*z[:len(z)-k])/np.sum(z*z) for k in range(1, L+1)])
fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for a_, z, nm in [(ax[0], zA, "Model A"), (ax[1], zB[split:], "Model B")]:
    a_.bar(range(1,31), acf(z)); a_.axhline(1.96/np.sqrt(len(z)), c="r", ls="--"); a_.axhline(-1.96/np.sqrt(len(z)), c="r", ls="--")
    a_.set_xlabel("lag (days)"); a_.set_ylabel("ACF of std. innovations"); a_.set_title(nm)
ax[2].hist(zA, bins=50, density=True, alpha=.6, label="Model A"); g = np.linspace(-4,4,200)
ax[2].plot(g, np.exp(-g**2/2)/np.sqrt(2*np.pi), "k", label="N(0,1)"); ax[2].set_xlabel("standardised innovation"); ax[2].set_ylabel("density"); ax[2].legend()
plt.tight_layout(); plt.savefig("fig3_diagnostics.png", dpi=130); plt.close()
from scipy.stats import jarque_bera
from statsmodels.stats.diagnostic import acorr_ljungbox
print("Model A OOS innovations: mean=%.3f std=%.3f  JB p=%.3f  Ljung-Box(20) p=%.3f" %
      (zA.mean(), zA.std(), jarque_bera(zA)[1], acorr_ljungbox(zA, lags=[20])["lb_pvalue"].iloc[0]))
