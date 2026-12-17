"""
Asian NDF 1M basis / spread analytics pipeline  (ALL DATA SIMULATED)
====================================================================
Generates a synthetic but structurally realistic panel for six Asian NDF
markets, runs the quant analytics used by the dashboard, writes data.json.

Pairs      : USDKRW USDTWD USDINR USDIDR USDPHP USDMYR  (1M NDF)
Definitions: tau = 1/12
  F_cip   = S (1 + r_on tau) / (1 + r_usd tau)              (onshore-implied forward)
  F_ndf   = S (1 + (r_on + b/1e4) tau) / (1 + r_usd tau)    (simulated NDF 1M outright)
  basis b = NDF-implied local yield - onshore yield  [annualised bp]
            (= the NDF 'spread' to the onshore curve)
Methods    : OU calibration, ADF / variance-ratio / Hurst, Kalman level+AR(1),
             2-state Markov-switching HMM, GARCH(1,1)-t, EWMA vol, PCA of basis,
             Kalman dynamic-hedge cross-pair spreads, Engle-Granger, Fama UIP
             regression (HAC), filtered-historical-simulation VaR/ES,
             walk-forward basis mean-reversion backtest (PSR).
"""
import json, warnings, sys
import numpy as np
import pandas as pd
from scipy import optimize, stats, signal, special
import statsmodels.api as sm
from statsmodels.tsa.stattools import adfuller, coint
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression

warnings.filterwarnings("ignore")
RNG = np.random.default_rng(20261217)
N = 1043                       # ~4 business years
TRAIN = 500                    # in-sample window for parameter estimation
TAU = 1.0 / 12.0
NOTIONAL = 10e6                # USD per leg
ASOF = pd.Timestamp("2026-12-17")
dates = pd.bdate_range(end=ASOF, periods=N)

PAIRS = {
    #          S0       vol   rho  r_on  b_mu  b_sd  lam  half  spr(bp of spot) pip
    "USDKRW": dict(S0=1330., vol=.085, rho=.80, r_on=3.0, b_mu=22, b_sd=22, lam=28, half=9,  spr=0.55, pip=0.01,   nm="Korean won"),
    "USDTWD": dict(S0=31.5,  vol=.050, rho=.65, r_on=1.8, b_mu=-12, b_sd=16, lam=20, half=12, spr=0.65, pip=0.001, nm="Taiwan dollar"),
    "USDINR": dict(S0=83.0,  vol=.040, rho=.45, r_on=6.3, b_mu=55, b_sd=30, lam=35, half=7,  spr=0.40, pip=0.01,  nm="Indian rupee"),
    "USDIDR": dict(S0=15500, vol=.060, rho=.70, r_on=5.8, b_mu=110, b_sd=55, lam=55, half=14, spr=1.50, pip=1.0,   nm="Indonesian rupiah"),
    "USDPHP": dict(S0=56.0,  vol=.050, rho=.55, r_on=5.7, b_mu=40, b_sd=34, lam=30, half=11, spr=1.20, pip=0.001, nm="Philippine peso"),
    "USDMYR": dict(S0=4.60,  vol=.050, rho=.60, r_on=3.0, b_mu=50, b_sd=38, lam=35, half=16, spr=1.50, pip=0.0001, nm="Malaysian ringgit"),
}
K = list(PAIRS)
NP = len(K)


def r(x, d=3):
    a = np.asarray(x, float)
    return [None if not np.isfinite(v) else round(float(v), d) for v in a]


def t_std(nu, size):
    return RNG.standard_t(nu, size) / np.sqrt(nu / (nu - 2))


# ------------------------------------------------------------------ simulation
def simulate():
    # latent global regime (0 calm / 1 stress), expected durations 100d / 20d
    s = np.zeros(N, int)
    for t in range(1, N):
        p = 0.010 if s[t - 1] == 0 else 0.05
        s[t] = 1 - s[t - 1] if RNG.random() < p else s[t - 1]
    # latent offshore-USD-demand factor
    L = np.zeros(N)
    for t in range(1, N):
        L[t] = 0.94 * L[t - 1] + 0.06 * 2.5 * s[t] + 0.12 * RNG.standard_normal()
    L -= L.mean()
    zf = t_std(6, N)                                           # common return factor
    # USD rate (%), OU
    usd = np.zeros(N); usd[0] = 4.6
    for t in range(1, N):
        usd[t] = usd[t - 1] + 0.6 / 252 * (3.9 - usd[t - 1]) + 0.30 * np.sqrt(1 / 252) * RNG.standard_normal()
    out = {}
    for k, p in PAIRS.items():
        sd_d = p["vol"] / np.sqrt(252)
        a_, b_ = 0.07, 0.90
        om = sd_d ** 2 * (1 - a_ - b_)
        h = sd_d ** 2
        ret = np.zeros(N); mult = 1 + 1.2 * s; lS = np.log(p["S0"])
        z_i = t_std(6, N)
        for t in range(1, N):
            e_prev = ret[t - 1] / mult[t - 1]
            h = om + a_ * e_prev ** 2 + b_ * h
            innov = p["rho"] * zf[t] + np.sqrt(1 - p["rho"] ** 2) * z_i[t]
            ret[t] = (np.sqrt(h) * mult[t] * innov + 0.08 * sd_d * s[t]
                      - 0.0012 * (lS - np.log(p["S0"])))          # weak anchor keeps levels plausible
            lS += ret[t]
        S = p["S0"] * np.exp(np.cumsum(ret))
        # onshore rate (%), OU
        ron = np.zeros(N); ron[0] = p["r_on"]
        for t in range(1, N):
            ron[t] = ron[t - 1] + 0.8 / 252 * (p["r_on"] - ron[t - 1]) + 0.30 * np.sqrt(1 / 252) * RNG.standard_normal()
        # basis: slow level + common factor + OU idio w/ jumps
        phi = 2 ** (-1 / p["half"]); sx = p["b_sd"] * np.sqrt(1 - phi ** 2)
        x = np.zeros(N)
        for t in range(1, N):
            sh = sx * (1 + 0.6 * s[t]) * RNG.standard_normal()
            if RNG.random() < 0.004:
                sh += RNG.choice([-1, 1]) * 3 * p["b_sd"]
            x[t] = phi * x[t - 1] + sh
        lvl = p["b_mu"] + 15 * np.sin(2 * np.pi * np.arange(N) / 520 + RNG.uniform(0, 6.28))
        b = lvl + p["lam"] * L + x
        F = S * (1 + (ron / 100 + b / 1e4) * TAU) / (1 + usd / 100 * TAU)
        Fcip = S * (1 + ron / 100 * TAU) / (1 + usd / 100 * TAU)
        # bid-offer, bp of spot: elasticity ~0.5 to vol regime
        a = np.zeros(N)
        for t in range(1, N):
            a[t] = 0.8 * a[t - 1] + 0.15 * np.sqrt(1 - 0.64) * RNG.standard_normal()
        spr = p["spr"] * (mult ** 0.5) * np.exp(a) * (1 + 0.15 * s)
        out[k] = dict(S=S, F=F, Fcip=Fcip, b=b, ron=ron, ret=ret * 100, spr=spr)
    return s, L, usd, out


# ------------------------------------------------------------------ estimators
def ou_fit(b):
    y, x = b[1:], b[:-1]
    X = sm.add_constant(x)
    res = sm.OLS(y, X).fit()
    c, phi = res.params
    phi = min(max(phi, 1e-4), 0.9999)
    kappa = -np.log(phi) * 252
    mu = c / (1 - phi)
    sig = np.sqrt(res.scale)
    return dict(phi=phi, kappa=kappa, mu=mu, sig=sig, half=np.log(2) / -np.log(phi),
                sd_inf=sig / np.sqrt(1 - phi ** 2))


def var_ratio(x, q):
    d1 = np.diff(x); n = len(d1)
    dq = x[q:] - x[:-q]
    v1 = d1.var(ddof=1); vq = dq.var(ddof=1)
    vr = vq / (q * v1)
    z = (vr - 1) / np.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * n))
    return vr, z


def hurst(x):
    qs = np.arange(1, 33)
    v = [np.var(x[q:] - x[:-q]) for q in qs]
    return 0.5 * np.polyfit(np.log(qs), np.log(v), 1)[0]


def garch_t(ret):
    e = ret - ret.mean()

    def nll(th):
        om, al, be, nu = th
        if al + be >= 0.9995 or nu <= 2.05:
            return 1e10
        x = om + al * np.r_[e[0] ** 2, e[:-1] ** 2]
        h0 = e.var()
        h = signal.lfilter([1.0], [1.0, -be], x, zi=[be * h0])[0]
        ll = (special.gammaln((nu + 1) / 2) - special.gammaln(nu / 2) - 0.5 * np.log(np.pi * (nu - 2))
              - 0.5 * np.log(h) - (nu + 1) / 2 * np.log1p(e ** 2 / (h * (nu - 2))))
        return -ll.sum()

    v = e.var()
    best = None
    for st in ([0.05 * v, .07, .90, 7], [0.02 * v, .10, .85, 5]):
        o = optimize.minimize(nll, st, method="L-BFGS-B",
                              bounds=[(1e-8, None), (1e-4, .5), (.3, .999), (2.2, 60)])
        if best is None or o.fun < best.fun:
            best = o
    om, al, be, nu = best.x
    x = om + al * np.r_[e[0] ** 2, e[:-1] ** 2]
    h = signal.lfilter([1.0], [1.0, -be], x, zi=[be * e.var()])[0]
    hn = om + al * e[-1] ** 2 + be * h[-1]
    return dict(om=om, al=al, be=be, nu=nu, h=h, h_next=hn, e=e)


def ewma_vol(ret, lam=0.94):
    h = signal.lfilter([1 - lam], [1, -lam], np.r_[ret[0] ** 2, ret[:-1] ** 2] * 1.0, zi=[lam * ret[:20].var()])[0]
    return np.sqrt(h * 252)


def kalman_basis(b):
    """Local level + AR(1) state space. The level innovation variance is not identified
    by plain MLE here (jumps / regime variance inflate it), so it is profiled on a capped grid;
    remaining parameters are estimated by MLE on the training window only, then the filter is
    run forward (no look-ahead in the states)."""
    best = None
    for q in (0.02, 0.05, 0.1, 0.2, 0.4):
        mod = UnobservedComponents(b[:TRAIN], level="llevel", autoregressive=1)
        with mod.fix_params({"sigma2.level": q}):
            try:
                fit = mod.fit(disp=False, maxiter=300)
            except Exception:
                continue
        if best is None or fit.llf > best[0].llf:
            best = (fit, q)
    fit, q = best
    P = dict(zip(fit.model.param_names, fit.params)); P["sigma2.level"] = q
    full = UnobservedComponents(b, level="llevel", autoregressive=1).smooth(
        [P[n] for n in fit.model.param_names] if False else
        np.array([P[n] for n in UnobservedComponents(b, level="llevel", autoregressive=1).param_names]))
    lvl = full.filtered_state[0]
    phi = P.get("ar.L1", 0.8)
    # scale: empirical st.dev. of (b - filtered level) on the training window (model-implied
    # AR variance is inflated by jumps / regime variance), so z is ~unit variance by construction
    sd = float(np.std(b[:TRAIN] - lvl[:TRAIN]))
    return lvl, (b - lvl) / sd, sd, P


def hmm_regime(db):
    sc = db / db.std()
    try:
        m = MarkovRegression(pd.Series(sc), k_regimes=2, trend="c", switching_variance=True)
        res = m.fit(search_reps=10, disp=False)
        v = [res.params[f"sigma2[{i}]"] for i in range(2)]
        hi = int(np.argmax(v))
        pf = np.asarray(res.filtered_marginal_probabilities)[:, hi]
        trans = np.asarray(res.regime_transition)[:, :, 0]
        dur = np.asarray(res.expected_durations)
        return np.r_[0.0, pf], dict(dur_stress=float(dur[hi]), dur_calm=float(dur[1 - hi]),
                                    vol_ratio=float(np.sqrt(v[hi] / v[1 - hi])))
    except Exception as ex:
        print("HMM failed", ex, file=sys.stderr)
        return np.zeros(len(db) + 1), dict(dur_stress=np.nan, dur_calm=np.nan, vol_ratio=np.nan)


def fama(S, F, h=21):
    ls, lf = np.log(S), np.log(F)
    y = ls[h:] - ls[:-h]; x = (lf - ls)[:-h]
    res = sm.OLS(y, sm.add_constant(x)).fit(cov_type="HAC", cov_kwds={"maxlags": h})
    b, se = res.params[1], res.bse[1]
    return dict(beta=b, se=se, p_uip=2 * (1 - stats.norm.cdf(abs((b - 1) / se))), r2=res.rsquared)


def kalman_hedge(y, x, delta=1e-5, ve=None):
    n = len(y); theta = np.zeros(2); P = np.eye(2) * 1.0
    Vw = delta / (1 - delta) * np.eye(2)
    ve = ve if ve is not None else np.var(y) * 0.03
    z = np.full(n, np.nan); beta = np.zeros(n)
    theta[0] = 1.0
    for t in range(n):
        H = np.array([x[t], 1.0])
        P = P + Vw
        e = y[t] - H @ theta
        Q = H @ P @ H + ve
        Kg = P @ H / Q
        theta = theta + Kg * e
        P = P - np.outer(Kg, H) @ P
        z[t] = e / np.sqrt(Q); beta[t] = theta[0]
    return z, beta


def psr(x):
    sr = x.mean() / x.std(ddof=1)
    n = len(x); sk = stats.skew(x); ku = stats.kurtosis(x, fisher=False)
    return stats.norm.cdf(sr * np.sqrt(n - 1) / np.sqrt(1 - sk * sr + (ku - 1) / 4 * sr ** 2))


def backtest(b, z, spr, prob, pv01, use_regime, zin=1.5, zout=0.3, zstop=4.0):
    n = len(b); pos = np.zeros(n); pnl = np.zeros(n); cost = np.zeros(n)
    cool = 0; entries = []
    for t in range(TRAIN, n):
        p = pos[t - 1]
        new = p
        if cool > 0:
            cool -= 1
        if p == 0:
            if cool == 0 and abs(z[t]) > zin and abs(z[t]) < zstop and not (use_regime and prob[t] > 0.5):
                new = 1.0 if z[t] > 0 else -1.0       # +1 = short basis (z high -> expect fall)
                entries.append((t, new))
        else:
            if abs(z[t]) < zout or np.sign(z[t]) != p or abs(z[t]) > zstop:
                new = 0.0
                if abs(z[t]) > zstop:
                    cool = 5
        pos[t] = new
        cost[t] = abs(new - p) * NOTIONAL * 0.5 * spr[t] * 1e-4
        if t + 1 < n:
            pass
    for t in range(TRAIN, n - 1):
        pnl[t + 1] = pos[t] * (b[t] - b[t + 1]) * pv01[t]
    net = pnl - cost
    return pos, pnl, cost, net, entries


def bt_stats(net, gross, cost, pos_all, entries_n):
    x = net[TRAIN:]
    sr = x.mean() / x.std(ddof=1) * np.sqrt(252) if x.std() > 0 else np.nan
    cum = np.cumsum(net[TRAIN:]); dd = (cum - np.maximum.accumulate(cum)).min()
    inpos = (np.abs(pos_all[TRAIN:]) > 0).mean()
    return dict(ann_pnl=x.mean() * 252, ann_vol=x.std(ddof=1) * np.sqrt(252), sharpe=sr,
                max_dd=dd, hit=(x[x != 0] > 0).mean() if (x != 0).any() else np.nan,
                gross=gross[TRAIN:].sum(), cost=cost[TRAIN:].sum(), net=x.sum(),
                trades=entries_n, in_mkt=inpos, psr=psr(x) if x.std() > 0 else np.nan,
                skew=stats.skew(x), kurt=stats.kurtosis(x, fisher=False))


# ------------------------------------------------------------------ main
def main(out_path):
    s_true, L, usd, sim = simulate()
    out = dict(pairs={}, common={})
    B = np.column_stack([sim[k]["b"] for k in K])
    RET = np.column_stack([sim[k]["ret"] for k in K])
    dB = np.diff(B, axis=0)

    # PCA on standardised basis changes
    sd_dB = dB.std(0)
    Zc = (dB - dB.mean(0)) / sd_dB
    ev, evec = np.linalg.eigh(np.corrcoef(Zc.T))
    idx = np.argsort(ev)[::-1]; ev, evec = ev[idx], evec[:, idx]
    if evec[:, 0].sum() < 0:
        evec[:, 0] *= -1
    Zlev = (B - B.mean(0)) / B.std(0)
    F1 = Zlev @ evec[:, 0] / np.sqrt(ev[0])
    F1 = (F1 - F1.mean()) / F1.std()
    # EWMA correlation (lambda 0.97)
    def ewma_corr(X, lam=0.97):
        C = np.cov(X[:60].T)
        for t in range(60, len(X)):
            C = lam * C + (1 - lam) * np.outer(X[t], X[t])
        d = np.sqrt(np.diag(C)); return C / np.outer(d, d)
    corr_b = ewma_corr(dB - dB.mean(0)); corr_r = ewma_corr(RET[1:] - RET[1:].mean(0))

    rows = {}
    port_net = {False: np.zeros(N), True: np.zeros(N)}
    port_gross = {False: np.zeros(N), True: np.zeros(N)}
    port_cost = {False: np.zeros(N), True: np.zeros(N)}
    Zres = {}
    for j, k in enumerate(K):
        d = sim[k]; p = PAIRS[k]; b = d["b"]; S = d["S"]; F = d["F"]
        ret = d["ret"]
        ou_in = ou_fit(b[:TRAIN]); ou_all = ou_fit(b)
        adf_p = adfuller(b, regression="c", autolag="AIC")[1]
        vr5, vr5z = var_ratio(b, 5); vr20, vr20z = var_ratio(b, 20)
        H = hurst(b)
        lvl, z, sdk, kp = kalman_basis(b)
        prob, hm = hmm_regime(ret[1:])
        g = garch_t(ret[1:])
        vol_g = np.r_[np.nan, np.sqrt(g["h"] * 252)]
        vol_e = np.r_[np.nan, ewma_vol(ret[1:])]
        vol_r = pd.Series(ret).rolling(21).std().values * np.sqrt(252)
        vol_g[0] = vol_g[1]; vol_e[0] = vol_e[1]
        vol_next = np.sqrt(g["h_next"] * 252)
        prem = (F / S - 1) / TAU * 100                       # annualised fwd premium %
        ndf_yld = ((F / S) * (1 + usd / 100 * TAU) - 1) / TAU * 100
        cr = prem / vol_g
        fm = fama(S, F)
        # microstructure elasticity
        lx = np.log(vol_g[30:]); ly = np.log(d["spr"][30:])
        sl = stats.linregress(lx, ly)
        # FHS VaR/ES, short USDXXX NDF (loss when spot rises), 1-day
        zstd = g["e"] / np.sqrt(g["h"])
        sims = np.sqrt(g["h_next"]) * RNG.choice(zstd, 40000)           # % returns
        var99 = np.quantile(sims, 0.99); es99 = sims[sims >= var99].mean()
        var975 = np.quantile(sims, 0.975)
        nu = g["nu"]; tq = stats.t.ppf(0.99, nu) * np.sqrt((nu - 2) / nu) * np.sqrt(g["h_next"])
        pv01_t = NOTIONAL * TAU * 1e-4 / (1 + usd / 100 * TAU)
        db_sd = pd.Series(np.diff(b)).ewm(alpha=0.06).std().values[-1]
        basis_var99 = 2.326 * db_sd * pv01_t[-1]
        # backtests
        res_bt = {}
        for ur in (False, True):
            pos, pnl, cost, net, ent = backtest(b, z, d["spr"], prob, pv01_t, ur)
            port_net[ur] += net; port_gross[ur] += pnl; port_cost[ur] += cost
            res_bt[ur] = (pos, pnl, cost, net, ent)
        pos, pnl, cost, net, ent = res_bt[False]
        st_bt = bt_stats(net, pnl, cost, pos, len(ent))
        st_bt_r = bt_stats(res_bt[True][3], res_bt[True][1], res_bt[True][2], res_bt[True][0], len(res_bt[True][4]))
        # histogram
        bins = np.linspace(-6, 6, 49); cnt, _ = np.histogram(zstd, bins=bins, density=True)
        mid = (bins[:-1] + bins[1:]) / 2
        sc_ = np.sqrt(nu / (nu - 2))
        tpdf = stats.t.pdf(mid * sc_, nu) * sc_
        # PCA residual
        beta_f = np.polyfit(F1, Zlev[:, j], 1); resid = Zlev[:, j] - np.polyval(beta_f, F1)
        zres = resid / resid.std(); Zres[k] = zres
        pctl = (b[-250:] < b[-1]).mean() * 100
        thr = 1.5
        sig = "SHORT BASIS" if z[-1] > thr else ("LONG BASIS" if z[-1] < -thr else "FLAT")
        spr_now = d["spr"][-1]
        pip = p["pip"]
        out["pairs"][k] = dict(
            name=p["nm"], pip=pip,
            series=dict(spot=r(S, 4), ndf=r(F, 4), fcip=r(d["Fcip"], 4), basis=r(b, 2), fv=r(lvl, 2),
                        band=r(2 * sdk * np.ones(N), 2), z=r(z, 2), prob=r(prob, 3),
                        prem=r(prem, 3), ndfyld=r(ndf_yld, 3), ron=r(d["ron"], 3),
                        vol_g=r(vol_g, 2), vol_e=r(vol_e, 2), vol_r=r(vol_r, 2),
                        cr=r(cr, 3), spr=r(d["spr"], 3), zres=r(zres, 2),
                        pos=r(pos, 0), cum=r(np.cumsum(net[TRAIN:]) / 1e3, 2),
                        cum_r=r(np.cumsum(res_bt[True][3][TRAIN:]) / 1e3, 2),
                        cum_g=r(np.cumsum(pnl[TRAIN:]) / 1e3, 2)),
            entries=[[int(t), int(sd)] for t, sd in ent],
            stats=dict(
                spot=S[-1], ndf=F[-1], pts=(F[-1] - S[-1]) / pip, prem=prem[-1], ron=d["ron"][-1],
                ndfyld=ndf_yld[-1], basis=b[-1], b_pctl=pctl, z=z[-1], prob=prob[-1], fv=lvl[-1],
                half_in=ou_in["half"], half_all=ou_all["half"], kappa=ou_all["kappa"], mu=ou_all["mu"],
                sd_inf=ou_all["sd_inf"], adf_p=adf_p, vr5=vr5, vr5z=vr5z, vr20=vr20, vr20z=vr20z, hurst=H,
                kal_phi=kp.get("ar.L1"), kal_sd=sdk,
                vol_g=vol_g[-1], vol_next=vol_next, vol_e=vol_e[-1], vol_r=vol_r[-1], cr=cr[-1],
                g_alpha=g["al"], g_beta=g["be"], g_nu=g["nu"], g_pers=g["al"] + g["be"],
                spr_bp=spr_now, spr_pips=spr_now * 1e-4 * F[-1] / pip,
                bid=F[-1] - spr_now * 1e-4 * F[-1] / 2, ask=F[-1] + spr_now * 1e-4 * F[-1] / 2,
                spr_elast=sl.slope, spr_r2=sl.rvalue ** 2,
                fama_b=fm["beta"], fama_se=fm["se"], fama_p=fm["p_uip"], fama_r2=fm["r2"],
                var99=var99, es99=es99, var975=var975, var99_t=tq,
                var99_usd=var99 / 100 * NOTIONAL, es99_usd=es99 / 100 * NOTIONAL,
                pv01=pv01_t[-1], basis_var99_usd=basis_var99, db_sd=db_sd,
                hmm_dur_stress=hm["dur_stress"], hmm_dur_calm=hm["dur_calm"], hmm_vol_ratio=hm["vol_ratio"],
                signal=sig, pc1_load=evec[j, 0], pc2_load=evec[j, 1], pc1_beta=beta_f[0],
                regime_acc=float(((prob > 0.5) == (s_true == 1)).mean()),
                bt=st_bt, bt_reg=st_bt_r),
            hist=dict(x=r(mid, 2), y=r(cnt, 4), tpdf=r(tpdf, 4),
                      npdf=r(stats.norm.pdf(mid), 4), nu=nu),
            scatter=dict(x=r(lx[::3], 3), y=r(ly[::3], 3), a=sl.intercept, b=sl.slope),
        )
    # ---- common block
    out["common"] = dict(
        usd=r(usd, 3), L=r(L, 3), F1=r(F1, 3), s_true=[int(v) for v in s_true],
        pca=dict(ev=r(ev / ev.sum() * 100, 2), load=[[round(float(v), 3) for v in evec[:, i]] for i in range(3)]),
        corr_b=[[round(float(v), 2) for v in row] for row in corr_b],
        corr_r=[[round(float(v), 2) for v in row] for row in corr_r],
    )
    # portfolio backtest
    port = {}
    for ur, key in ((False, "base"), (True, "regime")):
        net, gross, cost = port_net[ur], port_gross[ur], port_cost[ur]
        cum = np.cumsum(net[TRAIN:]); dd = cum - np.maximum.accumulate(cum)
        port[key] = dict(cum=r(cum / 1e3, 2), dd=r(dd / 1e3, 2),
                         stats=bt_stats(net, gross, cost, np.zeros(N), sum(len(res) for res in [[]])))
        x = net[TRAIN:]
        port[key]["stats"].update(dict(trades=int(sum(out["pairs"][k]["stats"]["bt" if ur is False else "bt_reg"]["trades"] for k in K)),
                                       in_mkt=float(np.mean([out["pairs"][k]["stats"]["bt" if ur is False else "bt_reg"]["in_mkt"] for k in K]))))
    out["common"]["portfolio"] = port
    # cross-pair Kalman hedge spreads
    cross = {}
    for i in range(NP):
        for j in range(i + 1, NP):
            y, x = B[:, i], B[:, j]
            z, bt = kalman_hedge(y, x, ve=0.05 * np.var(y))
            ols = sm.OLS(y, sm.add_constant(x)).fit()
            res = ols.resid
            phi = np.polyfit(res[:-1], res[1:], 1)[0]
            ep = coint(y, x)[1]
            cross[f"{K[i]}|{K[j]}"] = dict(z=r(z, 2), beta=r(bt, 3), ols_beta=float(ols.params[1]),
                                          r2=float(ols.rsquared), eg_p=float(ep),
                                          half=float(np.log(2) / -np.log(min(max(phi, 1e-4), .9999))),
                                          z_last=float(z[-1]))
    out["common"]["cross"] = cross
    out["meta"] = dict(asof=str(ASOF.date()), n=N, train=TRAIN, notional=NOTIONAL, tau=TAU,
                       dates=[d.strftime("%Y-%m-%d") for d in dates], pairs=K,
                       names={k: PAIRS[k]["nm"] for k in K})
    def clean(o):
        if isinstance(o, dict): return {a: clean(b) for a, b in o.items()}
        if isinstance(o, (list, tuple)): return [clean(v) for v in o]
        if isinstance(o, (np.floating, float)): return None if not np.isfinite(o) else round(float(o), 5)
        if isinstance(o, (np.integer,)): return int(o)
        if isinstance(o, (np.bool_,)): return bool(o)
        return o
    with open(out_path, "w") as f:
        json.dump(clean(out), f, separators=(",", ":"))
    return out


if __name__ == "__main__":
    o = main(sys.argv[1] if len(sys.argv) > 1 else "data.json")
    for k in K:
        s = o["pairs"][k]["stats"]
        print(k, "basis %.1f z %.2f half %.1f adf_p %.3f vol %.1f prob %.2f sig %s sharpe %.2f regacc %.2f elast %.2f" %
              (s["basis"], s["z"], s["half_all"], s["adf_p"], s["vol_g"], s["prob"], s["signal"], s["bt"]["sharpe"], s["regime_acc"], s["spr_elast"]))
    p = o["common"]["portfolio"]
    print("PORT base", {a: (round(b, 2) if isinstance(b, float) else b) for a, b in p["base"]["stats"].items()})
    print("PORT regime", {a: (round(b, 2) if isinstance(b, float) else b) for a, b in p["regime"]["stats"].items()})
    print("PCA", o["common"]["pca"]["ev"])
