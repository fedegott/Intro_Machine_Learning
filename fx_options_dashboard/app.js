/* FX options laboratory: UI, charts and modules. Maths lives in fx.js. */
'use strict';
const $ = (id) => document.getElementById(id);
const val = (id) => parseFloat($(id).value);
const esc = (s) => String(s).replace(/[&<>"]/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;' }[c]));
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lin = (a, b, n) => Array.from({ length: n }, (_, i) => a + (b - a) * i / (n - 1));

/* ---------- formatting ---------- */
const nf = (x, d = 2) => (isFinite(x) ? x.toLocaleString('en-US', { minimumFractionDigits: d, maximumFractionDigits: d }) : '–');
const pct = (x, d = 2) => nf(x * 100, d) + '%';
const sgnf = (x, d = 2) => (x > 0 ? '+' : '') + nf(x, d);
const money = (x) => nf(x, 0);
let G = null; // current global market snapshot
const px = (x) => nf(x, G.dp); // price level
const pips = (x, d = 1) => nf(x * G.pipF, d);

/* ---------- global market ---------- */
const PRESETS = {
  EURUSD: { S: 1.0850, rd: 4.25, rf: 2.50, atm: 7.8, rr: -0.40, bf: 0.25, days: 180, dp: 4, pipF: 1e4, base: 'EUR', quote: 'USD' },
  GBPUSD: { S: 1.2700, rd: 4.25, rf: 4.00, atm: 8.2, rr: -0.30, bf: 0.25, days: 180, dp: 4, pipF: 1e4, base: 'GBP', quote: 'USD' },
  AUDUSD: { S: 0.6600, rd: 4.25, rf: 3.75, atm: 10.0, rr: -0.50, bf: 0.35, days: 180, dp: 4, pipF: 1e4, base: 'AUD', quote: 'USD' },
  USDJPY: { S: 150.00, rd: 0.50, rf: 4.25, atm: 9.5, rr: -1.10, bf: 0.30, days: 180, dp: 2, pipF: 100, base: 'USD', quote: 'JPY' },
};
let PAIR = 'EURUSD';
function readMarket() {
  const p = PRESETS[PAIR], days = Math.max(1, val('g-days'));
  const m = { S: val('g-spot'), days, T: days / 365, rd: val('g-rd') / 100, rf: val('g-rf') / 100, atm: val('g-atm') / 100, rr: val('g-rr') / 100, bf: val('g-bf') / 100, conv: $('g-conv').value, N: val('g-not') * 1e6, dp: p.dp, pipF: p.pipF, base: p.base, quote: p.quote, pair: PAIR };
  m.F = m.S * Math.exp((m.rd - m.rf) * m.T);
  m.sm = FX.makeSmile(m);
  return m;
}
function applyPreset(name) {
  PAIR = name; const p = PRESETS[name];
  $('g-spot').value = p.S; $('g-rd').value = p.rd; $('g-rf').value = p.rf; $('g-atm').value = p.atm; $('g-rr').value = p.rr; $('g-bf').value = p.bf; $('g-days').value = p.days;
  $('g-spot').step = p.dp === 4 ? 0.0005 : 0.05;
  const k = (f) => +(p.S * f).toFixed(p.dp);
  if ($('v-strike')) { $('v-strike').value = k(1.02); $('t-k').value = k(0.965); $('b-k').value = k(1.0); $('b-h').value = k(1.05); $('d-k').value = k(1.02); $('d-h').value = k(1.04); $('t-target').value = 500; }
}
function marketReadout(m) {
  $('g-readout').innerHTML = tbl(['Derived', ''], [
    ['Pair', `${m.base}/${m.quote}`], ['Forward', px(m.F)], ['Forward points', nf((m.F - m.S) * m.pipF, 1) + ' pips'], ['T (years)', nf(m.T, 4)], ['ATM strike (DNS)', px(m.sm.atmStrikeDNS)],
    ['25Δ call vol', pct(m.atm + m.bf + m.rr / 2, 2)], ['25Δ put vol', pct(m.atm + m.bf - m.rr / 2, 2)], ['Notional', `${nf(m.N / 1e6, 1)}m ${m.base}`],
  ], 'compact');
}

/* ---------- html helpers ---------- */
function tbl(head, rows, cls = '') {
  return `<div class="tw"><table class="${cls}"><thead><tr>${head.map((h) => `<th>${h}</th>`).join('')}</tr></thead><tbody>${rows.map((r) => `<tr>${r.map((c, i) => `<td${i === 0 ? '' : ' class="n"'}>${c}</td>`).join('')}</tr>`).join('')}</tbody></table></div>`;
}
function tiles(id, items) {
  $(id).innerHTML = items.map((t) => `<div class="tile"><div class="tk">${t.k}</div><div class="tv ${t.cls || ''}">${t.v}</div><div class="ts">${t.s || ''}</div></div>`).join('');
}
function fld(id, label, v, o = {}) {
  return `<label class="f" for="${id}"><span>${label}</span><input id="${id}" type="number" value="${v}" step="${o.step ?? 'any'}"${o.min !== undefined ? ` min="${o.min}"` : ''}${o.max !== undefined ? ` max="${o.max}"` : ''}>${o.unit ? `<em>${o.unit}</em>` : ''}</label>`;
}
function rng_(id, label, v, min, max, step, unit = '') {
  return `<label class="f r" for="${id}"><span>${label}</span><input id="${id}" type="range" value="${v}" min="${min}" max="${max}" step="${step}" data-unit="${unit}"><output id="${id}-o">${v}${unit}</output></label>`;
}
function sel(id, label, opts, v) {
  return `<label class="f" for="${id}"><span>${label}</span><select id="${id}">${opts.map(([a, b]) => `<option value="${a}"${a === v ? ' selected' : ''}>${b}</option>`).join('')}</select></label>`;
}
function chartBox(id, title, sub) {
  return `<figure class="cbox"><figcaption><b>${title}</b>${sub ? `<span>${sub}</span>` : ''}</figcaption><div id="${id}" class="chart"></div></figure>`;
}
function pyBox(code) { return `<details class="py"><summary>Python reference implementation</summary><button class="copy" type="button">Copy</button><pre><code>${esc(code)}</code></pre></details>`; }

/* ---------- charts (SVG, drawn from tokens so they follow the theme) ---------- */
let CH_ID = 0;
function niceTicks(lo, hi, n) {
  const span = hi - lo || 1, s0 = span / n, mag = Math.pow(10, Math.floor(Math.log10(s0))), r = s0 / mag;
  const step = (r < 1.5 ? 1 : r < 3 ? 2 : r < 7 ? 5 : 10) * mag, t = [];
  for (let v = Math.ceil(lo / step - 1e-9) * step; v <= hi + step * 1e-9; v += step) t.push(+v.toFixed(12));
  return t;
}
function autoFmt(v) { const a = Math.abs(v); return a >= 1000 ? nf(v, 0) : a >= 100 ? nf(v, 1) : a >= 1 ? nf(v, 2) : a === 0 ? '0' : nf(v, 3); }
function chart(id, cfg) { const el = $(id); el.__cfg = cfg; paint(el); if (!el.__ro && window.ResizeObserver) { el.__ro = new ResizeObserver(() => { if (Math.abs((el.__w || 0) - el.clientWidth) > 3) paint(el); }); el.__ro.observe(el); } }
function paint(el) {
  const c = el.__cfg, W = Math.max(260, el.clientWidth || 640), H = c.h || 280; el.__w = el.clientWidth;
  const m = { l: 66, r: 14, t: 10, b: 46 }, pw = W - m.l - m.r, ph = H - m.t - m.b, uid = 'cp' + (++CH_ID);
  let xs = [], ys = [];
  c.series.forEach((s) => s.x.forEach((v, i) => { if (isFinite(s.y[i]) && isFinite(v)) { xs.push(v); ys.push(s.y[i]); if (s.bars) { xs.push(v - s.bw / 2, v + s.bw / 2); } } }));
  if (!xs.length) { el.innerHTML = '<div class="empty">No data for these inputs.</div>'; return; }
  let x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  if (c.zero || c.series.some((s) => s.bars)) { y0 = Math.min(y0, 0); y1 = Math.max(y1, 0); }
  if (c.yDomain) { y0 = c.yDomain[0]; y1 = c.yDomain[1]; } else { const pad = (y1 - y0 || 1) * 0.07; if (!(c.zero && y0 === 0)) y0 -= pad; y1 += pad; if (y1 === y0) { y1 += 1; y0 -= 1; } }
  if (x1 === x0) { x1 += 1; x0 -= 1; }
  const X = (v) => m.l + (v - x0) / (x1 - x0) * pw, Y = (v) => m.t + (1 - (v - y0) / (y1 - y0)) * ph;
  const xt = c.xTicks || niceTicks(x0, x1, Math.max(3, Math.floor(pw / 90))).map((v) => ({ x: v, label: (c.xFmt || autoFmt)(v) }));
  const yt = niceTicks(y0, y1, 5), yf = c.yFmt || autoFmt;
  let g = `<svg viewBox="0 0 ${W} ${H}" width="${W}" height="${H}" role="img" aria-label="${esc(c.ariaLabel || c.yLabel || 'chart')}"><defs><clipPath id="${uid}"><rect x="${m.l}" y="${m.t}" width="${pw}" height="${ph}"/></clipPath></defs>`;
  yt.forEach((v) => { g += `<line class="gl" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="tk" x="${m.l - 8}" y="${Y(v) + 4}" text-anchor="end">${yf(v)}</text>`; });
  xt.forEach((t) => { if (t.x >= x0 - 1e-12 && t.x <= x1 + 1e-12) g += `<line class="gl v" x1="${X(t.x)}" x2="${X(t.x)}" y1="${m.t}" y2="${m.t + ph}"/><text class="tk" x="${X(t.x)}" y="${m.t + ph + 16}" text-anchor="middle">${t.label}</text>`; });
  if (y0 < 0 && y1 > 0) g += `<line class="zl" x1="${m.l}" x2="${W - m.r}" y1="${Y(0)}" y2="${Y(0)}"/>`;
  g += `<g clip-path="url(#${uid})">`;
  (c.hlines || []).forEach((h) => { g += `<line class="rl" x1="${m.l}" x2="${W - m.r}" y1="${Y(h.y)}" y2="${Y(h.y)}"/>`; });
  c.series.forEach((s, k) => {
    const col = `var(--c${s.color || k + 1})`;
    if (s.bars) { s.x.forEach((v, i) => { if (!isFinite(s.y[i])) return; const a = X(v - s.bw / 2), b = X(v + s.bw / 2), ya = Y(s.y[i]), yb = Y(0); const fill = s.cols ? s.cols[i] : col; g += `<rect x="${a + 0.5}" y="${Math.min(ya, yb)}" width="${Math.max(1, b - a - 1)}" height="${Math.max(0.5, Math.abs(ya - yb))}" style="fill:${fill}" opacity="0.85"/>`; }); return; }
    let d = '', pen = false;
    s.x.forEach((v, i) => { if (!isFinite(s.y[i])) { pen = false; return; } d += (pen ? 'L' : 'M') + X(v).toFixed(1) + ',' + Y(s.y[i]).toFixed(1); pen = true; });
    if (s.area) g += `<path d="${d}L${X(s.x[s.x.length - 1]).toFixed(1)},${Y(Math.max(y0, Math.min(0, y1))).toFixed(1)}L${X(s.x[0]).toFixed(1)},${Y(Math.max(y0, Math.min(0, y1))).toFixed(1)}Z" style="fill:${col}" opacity="0.12"/>`;
    g += `<path d="${d}" fill="none" style="stroke:${col}" stroke-width="${s.w || 2}" ${s.dash ? `stroke-dasharray="${s.dash}"` : ''} stroke-linejoin="round"/>`;
  });
  (c.vlines || []).forEach((v, k) => { g += `<line class="vl" x1="${X(v.x)}" x2="${X(v.x)}" y1="${m.t}" y2="${m.t + ph}"/><text class="vt" x="${X(v.x) + 4}" y="${m.t + 12 + k * 12}">${esc(v.label)}</text>`; });
  g += '</g>';
  g += `<text class="al" x="${m.l + pw / 2}" y="${H - 6}" text-anchor="middle">${esc(c.xLabel || '')}</text><text class="al" transform="translate(13 ${m.t + ph / 2}) rotate(-90)" text-anchor="middle">${esc(c.yLabel || '')}</text>`;
  g += `<line id="${uid}x" class="xh" y1="${m.t}" y2="${m.t + ph}" x1="0" x2="0" style="display:none"/><rect class="hit" x="${m.l}" y="${m.t}" width="${pw}" height="${ph}"/></svg>`;
  const showLeg = c.series.length > 1 || c.legend;
  const leg = showLeg ? `<div class="legend">${c.series.map((s, k) => `<span><i style="background:var(--c${s.color || k + 1})"></i>${esc(s.name)}</span>`).join('')}</div>` : '';
  el.innerHTML = leg + `<div class="plot">${g}<div class="tip" style="display:none"></div></div>`;
  const svg = el.querySelector('svg'), tip = el.querySelector('.tip'), xh = svg.querySelector('.xh'), plot = el.querySelector('.plot');
  const xf = c.xFmt || autoFmt;
  svg.querySelector('.hit').addEventListener('pointermove', (e) => {
    const r = svg.getBoundingClientRect(), px_ = (e.clientX - r.left) * (W / r.width), xv = x0 + (px_ - m.l) / pw * (x1 - x0);
    let rows = '', best = null;
    c.series.forEach((s, k) => { let bi = 0, bd = Infinity; s.x.forEach((v, i) => { const dd = Math.abs(v - xv); if (dd < bd && isFinite(s.y[i])) { bd = dd; bi = i; } }); if (bd < Infinity) { if (best === null) best = s.x[bi]; rows += `<div><i style="background:var(--c${s.color || k + 1})"></i>${esc(s.name)}<b>${yf(s.y[bi])}</b></div>`; } });
    if (best === null) return;
    const lab = c.xTicks ? (c.xTicks.find((t) => t.x === best) || {}).label || xf(best) : xf(best);
    tip.innerHTML = `<div class="th">${esc(c.xLabel ? c.xLabel.split(' (')[0] : 'x')}: ${lab}</div>` + rows; tip.style.display = 'block'; xh.style.display = ''; xh.setAttribute('x1', X(best)); xh.setAttribute('x2', X(best));
    const tw = tip.offsetWidth; let left = X(best) * (r.width / W) + 12; if (left + tw > plot.clientWidth - 4) left = X(best) * (r.width / W) - tw - 12; tip.style.left = Math.max(4, left) + 'px'; tip.style.top = '8px';
  });
  svg.querySelector('.hit').addEventListener('pointerleave', () => { tip.style.display = 'none'; xh.style.display = 'none'; });
}
function histogram(vals, nb, lo, hi) {
  const bw = (hi - lo) / nb, cnt = new Array(nb).fill(0);
  vals.forEach((v) => { const i = Math.floor((v - lo) / bw); if (i >= 0 && i < nb) cnt[i]++; else if (i >= nb) cnt[nb - 1]++; else cnt[0]++; });
  return { x: cnt.map((_, i) => lo + (i + 0.5) * bw), y: cnt.map((c) => c / vals.length * 100), bw };
}

/* ---------- Python reference snippets ---------- */
const PY = {};
PY.vanilla = String.raw`import numpy as np
from scipy.stats import norm

def gk(cp, S, K, T, rd, rf, vol):
    """Garman-Kohlhagen. cp=+1 call, -1 put. Price: domestic ccy per 1 unit of foreign."""
    F = S*np.exp((rd-rf)*T); sT = vol*np.sqrt(T)
    d1 = (np.log(S/K) + (rd-rf+0.5*vol**2)*T)/sT; d2 = d1 - sT
    dfd, dff = np.exp(-rd*T), np.exp(-rf*T)
    return dict(
        price = cp*(S*dff*norm.cdf(cp*d1) - K*dfd*norm.cdf(cp*d2)),
        spot_delta = cp*dff*norm.cdf(cp*d1),
        fwd_delta  = cp*norm.cdf(cp*d1),
        pa_delta   = cp*dff*(K/F)*norm.cdf(cp*d2),      # premium paid in foreign ccy
        gamma = dff*norm.pdf(d1)/(S*sT),
        vega  = S*dff*norm.pdf(d1)*np.sqrt(T),          # per 1.00 of vol
        vanna = -dff*norm.pdf(d1)*d2/vol,
        volga = S*dff*norm.pdf(d1)*np.sqrt(T)*d1*d2/vol)

print(gk(+1, 1.0850, 1.1100, 0.5, 0.0425, 0.025, 0.078))`;
PY.smile = String.raw`import numpy as np
from scipy.stats import norm
from scipy.optimize import brentq

def smile_vol(K, F, T, atm, rr, bf):
    """Quadratic smile in forward call-delta x: s(x)=atm-2*rr*(x-.5)+16*bf*(x-.5)^2.
    Reproduces s(25C)=atm+bf+rr/2 and s(25P)=atm+bf-rr/2 exactly."""
    s = atm
    for _ in range(100):
        d1 = (np.log(F/K)+0.5*s*s*T)/(s*np.sqrt(T))
        x = np.clip(norm.cdf(d1), 0.02, 0.98)
        s_new = atm - 2*rr*(x-0.5) + 16*bf*(x-0.5)**2
        if abs(s_new-s) < 1e-12: break
        s = 0.5*(s+s_new)
    return s

def strike_from_delta(cp, delta, S, T, rd, rf, atm, rr, bf, conv="spot"):
    F = S*np.exp((rd-rf)*T)
    def f(K):
        v = smile_vol(K, F, T, atm, rr, bf); sT = v*np.sqrt(T)
        d1 = (np.log(F/K)+0.5*v*v*T)/sT; d2 = d1-sT
        d = {"spot": cp*np.exp(-rf*T)*norm.cdf(cp*d1),
             "fwd":  cp*norm.cdf(cp*d1),
             "pa":   cp*np.exp(-rf*T)*(K/F)*norm.cdf(cp*d2)}[conv]
        return d - cp*delta
    return brentq(f, F*0.999, 4*F) if cp == 1 else brentq(f, F/4, F*1.001)

# Breeden-Litzenberger density: q(K) = exp(rd*T) * d2C/dK2 on the smile-consistent call curve`;
PY.life = String.raw`import numpy as np

def scenario_pnl(pos, S0, S1, vol0, vol1, days):
    """Taylor attribution of an option position. pos: dict of per-position Greeks (delta, gamma, vega, vanna, volga, theta_day)."""
    dS, dv = S1-S0, vol1-vol0
    parts = dict(delta = pos["delta"]*dS,
                 gamma = 0.5*pos["gamma"]*dS**2,
                 vega  = pos["vega"]*dv,
                 vanna = pos["vanna"]*dS*dv,
                 volga = 0.5*pos["volga"]*dv**2,
                 theta = pos["theta_day"]*days)
    return parts, sum(parts.values())

def hedge_pnl(gk, S0, K, T, rd, rf, vol_i, vol_r, n, seed=0, cp=+1):
    """Discrete delta hedge of a long option priced at vol_i while spot realises vol_r."""
    rng = np.random.default_rng(seed); dt = T/n; S = S0
    g = gk(cp, S, K, T, rd, rf, vol_i); V, h = g["price"], g["spot_delta"]; pnl = 0.0
    for i in range(n):
        S1 = S*np.exp((rd-rf-0.5*vol_r**2)*dt + vol_r*np.sqrt(dt)*rng.standard_normal())
        T1 = T-(i+1)*dt
        if i == n-1: V1, h1 = max(cp*(S1-K), 0.0), 0.0
        else:
            g1 = gk(cp, S1, K, T1, rd, rf, vol_i); V1, h1 = g1["price"], g1["spot_delta"]
        pnl += (V1 - V - rd*V*dt) - h*(S1 - S - (rd-rf)*S*dt)
        S, V, h = S1, V1, h1
    return pnl      # E[pnl] ~ sum(0.5*Gamma*S^2*(vol_r^2-vol_i^2)*dt)`;
PY.digital = String.raw`import numpy as np
from scipy.stats import norm

def digital_flat(cp, S, K, T, rd, rf, vol):
    F = S*np.exp((rd-rf)*T); d2 = (np.log(F/K)-0.5*vol**2*T)/(vol*np.sqrt(T))
    return np.exp(-rd*T)*norm.cdf(cp*d2)

def digital_smile(S, K, T, rd, rf, vol_fn, h=1e-4):
    """Cash-or-nothing call = -dC/dK = flat-vol digital - vega * dsigma/dK."""
    dsdk = (vol_fn(K*(1+h)) - vol_fn(K*(1-h)))/(2*K*h)
    F = S*np.exp((rd-rf)*T); v = vol_fn(K); sT = v*np.sqrt(T)
    d1 = (np.log(F/K)+0.5*v*v*T)/sT
    vega = S*np.exp(-rf*T)*norm.pdf(d1)*np.sqrt(T)
    return digital_flat(+1, S, K, T, rd, rf, v) - vega*dsdk

def touch_prob(S, H, T, rd, rf, vol):
    m = rd-rf-0.5*vol**2; sT = vol*np.sqrt(T); a = abs(np.log(H/S)); v2 = vol**2
    if H > S: return norm.cdf((-a+m*T)/sT) + np.exp( 2*m*a/v2)*norm.cdf((-a-m*T)/sT)
    return          norm.cdf((-a-m*T)/sT) + np.exp(-2*m*a/v2)*norm.cdf((-a+m*T)/sT)
# one-touch paying at expiry = exp(-rd*T)*touch_prob ; no-touch = exp(-rd*T)*(1-touch_prob)`;
PY.dual = String.raw`import numpy as np
from scipy.stats import norm, multivariate_normal

def dual_digital(S1, S2, K1, K2, v1, v2, rho, T, rd, rf1, rf2, s1=+1, s2=+1):
    """Pays 1 (domestic) if S1_T beyond K1 and S2_T beyond K2 (s=+1 above, -1 below).
    Both pairs must share the payout currency as quote currency."""
    d2 = lambda S, K, rf, v: (np.log(S*np.exp((rd-rf)*T)/K) - 0.5*v*v*T)/(v*np.sqrt(T))
    a1, a2 = s1*d2(S1, K1, rf1, v1), s2*d2(S2, K2, rf2, v2)
    cov = [[1, s1*s2*rho], [s1*s2*rho, 1]]
    p = multivariate_normal(mean=[0, 0], cov=cov).cdf([a1, a2])
    return np.exp(-rd*T)*p

# Correlation implied by a triangle: S1/S2 is the cross (e.g. EURUSD/GBPUSD = EURGBP)
implied_rho = lambda v1, v2, vx: (v1**2 + v2**2 - vx**2)/(2*v1*v2)`;
PY.barrier = String.raw`import numpy as np

def barrier_mc(S, K, H, T, rd, rf, vol, kind="up-out-call", rebate=0.0, n=200_000, steps=250, seed=1):
    """Continuous barrier via Brownian-bridge crossing probability (kills the discrete-monitoring bias).
    Closed form (Reiner-Rubinstein) is in QuantLib: AnalyticBarrierEngine."""
    rng = np.random.default_rng(seed); dt = T/steps; a = np.log(H)
    x = np.full(n, np.log(S)); alive = np.ones(n, bool); t_hit = np.zeros(n)
    for i in range(steps):
        new = x + (rd-rf-0.5*vol**2)*dt + vol*np.sqrt(dt)*rng.standard_normal(n)
        p = np.where(new >= a, 1.0, np.exp(-2*(a-x)*(a-new)/(vol**2*dt)))
        hit = alive & (rng.random(n) < p)
        t_hit[hit] = (i+0.5)*dt; alive &= ~hit; x = new
    pay = np.where(alive, np.maximum(np.exp(x)-K, 0.0), 0.0)
    return np.exp(-rd*T)*pay.mean() + rebate*np.mean(np.where(~alive, np.exp(-rd*t_hit), 0.0))

# Static decomposition for K < H (up-and-out call):
#   UOC(K,H) = (H-K)*NoTouch(H) - UOP(H,H) + UOP(K,H)`;
PY.tarf = String.raw`import numpy as np

def tarf_pv(S0, K, lev, target, times, rd, rf, vol, side=+1, mode="full", n=40_000, seed=1):
    """PV per unit notional-per-fixing, in domestic currency. side=+1: client buys foreign at K."""
    rng = np.random.default_rng(seed); m = len(times)
    dt = np.diff(np.r_[0.0, times])
    W = np.cumsum(np.sqrt(dt)*rng.standard_normal((n, m)), axis=1)
    S = S0*np.exp((rd-rf-0.5*vol**2)*times + vol*W)
    g = side*(S-K); gain = np.where(g > 0, g, 0.0)
    cum = np.cumsum(gain, axis=1)
    hit = cum >= target
    first = np.where(hit.any(1), hit.argmax(1), m)               # KO fixing index (m = never)
    alive = np.arange(m)[None, :] <= np.minimum(first, m-1)[:, None]
    cf = np.where(g > 0, g, lev*g)
    if mode == "cap":                                            # pro-rata final fixing
        excess = np.clip(cum - target, 0, None)
        cf = cf - np.where(hit & (np.arange(m)[None, :] == first[:, None]), excess, 0.0)
    if mode == "none": alive[:] = True
    return (np.exp(-rd*times)*cf*alive).sum(1).mean()

# zero-cost strike: scipy.optimize.brentq(lambda K: tarf_pv(..., K=K, ...), 0.6*S0, 1.4*S0)  (fix the seed)`;

/* ---------- module registry ---------- */
const MODS = [];
const DEF = (id, label, html, render) => MODS.push({ id, label, html, render });
let ACTIVE = 'primer';

/* =====================  1. PRIMER  ===================== */
DEF('primer', 'Primer', () => `
<div class="card prose"><h3>How to use this laboratory</h3>
<p>The left panel holds a single market snapshot (spot, rates, volatility surface quotes). Every module reprices from that snapshot, so a change to spot, a rate or a volatility quote propagates to all tabs. Market data are <b>illustrative inputs, not live quotes</b>. Prices are computed in the browser; Monte Carlo results are labelled as simulated. Hover any chart for exact values.</p>
<p>Suggested path: <b>Vanilla</b> (pricing and Greeks at inception) → <b>Smile and quotes</b> (how a desk turns ATM, risk reversal and butterfly into strikes and vols) → <b>Strategies</b> → <b>Over time</b> (P&amp;L attribution, theta, delta-hedging) → <b>Digitals</b> → <b>Dual digital</b> → <b>Barriers, RKO and ERKO</b> → <b>TARF</b>.</p></div>

<div class="card prose"><h3>Conventions that decide a price</h3>
${tbl(['Item', 'Convention', 'Why it matters'], [
  ['Pair and direction', 'Base/quote, e.g. EUR/USD: 1 EUR costs S USD. Domestic currency = quote, foreign = base.', 'A EUR call is a USD put. Notional, premium and delta currency follow from this choice.'],
  ['Rates', 'rd = quote-currency rate; rf = base-currency rate. Forward F = S·exp((rd−rf)T).', 'Forward points are the cost of carry, not a forecast.'],
  ['Volatility', 'Quoted as ATM, 25Δ risk reversal (σ25C − σ25P), 25Δ butterfly.', 'The smile is built from these three numbers per tenor (see Smile tab).'],
  ['ATM', 'Delta-neutral straddle (DNS) for tenors up to 1Y in G10, forward ATM beyond. K_DNS = F·exp(σ²T/2).', 'ATM strike is not the spot nor the forward.'],
  ['Delta', 'Spot, forward, or premium-adjusted (premium paid in foreign currency).', 'The same “25Δ” is a different strike under each convention.'],
  ['Premium', 'Quoted in domestic pips, % domestic, foreign pips or % foreign.', 'Premium currency alters the hedge amount (premium-adjusted delta).'],
  ['Dates', 'Trade date T0; spot date T0+2 business days (T+1 for USD/CAD); expiry at 10:00 New York cut; delivery two business days after expiry; premium settles on spot date.', 'Option time is measured from the trade date to expiry; carry accrues from spot date.'],
], 'prose')}</div>

<div class="card"><h3>Product map</h3>
${tbl(['Product', 'Payoff at expiry (long)', 'Typical user', 'Dominant risk', 'Greek signature', 'Tab'], [
  ['Vanilla call / put', 'max(φ(S−K), 0)', 'Corporates, funds', 'Spot, vol', 'Smooth Γ peak at ATM; vega ∝ √T', 'Vanilla'],
  ['Risk reversal / collar', 'call(K₁) − put(K₂)', 'Importers, exporters', 'Skew (vanna)', 'Zero-cost, long skew', 'Strategies'],
  ['Seagull', 'call(K₁) − call(K₂) − put(K₃)', 'Corporates wanting cap and floor', 'Skew, tail', 'Capped upside', 'Strategies'],
  ['Straddle / strangle', 'call + put', 'Vol traders', 'Realised vs implied vol', 'Long Γ, long vega', 'Strategies'],
  ['Digital (cash-or-nothing)', '1{φ(S−K)>0}', 'Structured notes, hedges of binary events', 'Pin risk at expiry, skew', 'Γ changes sign around K; Δ spikes', 'Digitals'],
  ['One-touch / no-touch', '1{max S ≥ H}', 'Event risk, range trades', 'Smile (vanna-volga)', 'OT ≈ 2× digital in magnitude', 'Digitals'],
  ['Dual digital', '1{S₁>K₁}·1{S₂>K₂}', 'Cross-asset structures', 'Correlation, two skews', 'Long correlation for same-sign legs', 'Dual digital'],
  ['Knock-out / knock-in', 'vanilla if barrier not (is) hit', 'Cost reduction', 'Barrier gamma, vega', 'Gap risk near the barrier', 'Barriers'],
  ['Reverse KO (RKO), ERKO', 'call(K) killed at H > K (in the money)', 'Hedgers seeking cheap cover', 'Exploding Δ, Γ near H', 'Δ discontinuous in the limit', 'Barriers'],
  ['TARF', 'strip of forwards with leverage, terminated at a profit target', 'Corporates (often Asia)', 'Short vol, short skew, tail gap', 'Δ and vega change with path', 'TARF'],
], 'prose')}</div>

<div class="card prose"><h3>Core results used throughout</h3>
<pre class="eq">Garman–Kohlhagen (φ = +1 call, −1 put)
  V = φ [ S e^(−rf T) N(φ d₁) − K e^(−rd T) N(φ d₂) ],   d₁,₂ = [ ln(S/K) + (rd − rf ± σ²/2) T ] / (σ √T)

Greeks (per unit foreign)
  Δ_spot = φ e^(−rf T) N(φ d₁)     Δ_fwd = φ N(φ d₁)     Δ_PA = φ e^(−rf T) (K/F) N(φ d₂)
  Γ = e^(−rf T) n(d₁) / (S σ √T)   ν = S e^(−rf T) n(d₁) √T
  vanna = ∂Δ/∂σ = −e^(−rf T) n(d₁) d₂ / σ        volga = ν d₁ d₂ / σ
  Carry identity:  Θ ≈ −½ σ² S² Γ + carry terms</pre></div>`, () => {});

/* =====================  2. VANILLA  ===================== */
DEF('vanilla', 'Vanilla', () => `
<div class="split">
<div class="card prose"><h3>Concept</h3>
<p>A vanilla FX option is a European call or put on an exchange rate. A call on the foreign (base) currency with strike K is simultaneously a put on the domestic currency with strike 1/K. Under Garman–Kohlhagen the foreign rate plays the role of a continuous dividend yield. The premium is the risk-neutral expectation of the payoff discounted at rd.</p>
<p>At inception the three decisions are strike (directly, or via a delta), expiry and the volatility used. The volatility is read from the smile at the strike, not from the ATM quote, unless you select otherwise. Compare the three premium measures: they differ only by the currency in which they are expressed.</p></div>
<div class="card"><h3>Instrument</h3><div class="fg">
${sel('v-type', 'Type', [['C', 'Call on base'], ['P', 'Put on base']], 'C')}
${sel('v-side', 'Position', [['buy', 'Long (buy)'], ['sell', 'Short (sell)']], 'buy')}
${sel('v-kmode', 'Strike input', [['delta', 'By delta'], ['strike', 'Absolute strike']], 'delta')}
${fld('v-delta', 'Delta', 25, { step: 1, unit: 'Δ%' })}
${fld('v-strike', 'Strike', 1.1067, { step: 0.0005 })}
${sel('v-vmode', 'Volatility', [['smile', 'Smile at strike'], ['atm', 'Flat ATM'], ['manual', 'Manual']], 'smile')}
${fld('v-vol', 'Manual vol', 8.0, { step: 0.1, unit: '%' })}
</div></div></div>
<div id="v-tiles" class="tiles"></div>
<div class="cgrid">
${chartBox('v-c1', 'Value versus spot', 'Long option, per unit foreign. Expiry payoff, today and at half the remaining life')}
${chartBox('v-c2', 'Spot delta versus spot', 'Delta steepens as expiry approaches')}
${chartBox('v-c3', 'Cash gamma versus spot', 'Change in delta (% of notional) for a 1% spot move')}
${chartBox('v-c4', 'Vega versus spot', 'Value change per 1 vol point, in domestic pips')}
${chartBox('v-c5', 'Theta versus spot', 'Value change per calendar day, in domestic pips')}
${chartBox('v-c6', 'Premium versus strike', 'Smile-consistent premium against flat ATM vol')}
</div>
<div class="card"><h3>Risk report</h3><div id="v-greeks"></div></div>
${pyBox(PY.vanilla)}`, () => {
  const m = G, sm = m.sm, type = $('v-type').value, sgn = $('v-side').value === 'buy' ? 1 : -1;
  $('v-delta').disabled = $('v-kmode').value !== 'delta'; $('v-strike').disabled = !$('v-delta').disabled; $('v-vol').disabled = $('v-vmode').value !== 'manual';
  let K = $('v-kmode').value === 'delta' ? FX.strikeFromDelta(type, val('v-delta') / 100, m.conv, sm, m.S, m.T, m.rd, m.rf) : val('v-strike');
  if (!K || !isFinite(K)) { $('v-tiles').innerHTML = '<div class="warn">No strike found for this delta. Adjust the delta or switch to an absolute strike.</div>'; return; }
  const vm = $('v-vmode').value, vol = vm === 'smile' ? sm.volK(K) : vm === 'atm' ? m.atm : val('v-vol') / 100;
  const g = FX.gk(type, m.S, K, m.T, m.rd, m.rf, vol), Nf = m.N * sgn, P = g.price;
  const be = type === 'C' ? K + P : K - P;
  tiles('v-tiles', [
    { k: 'Strike', v: px(K), s: `Forward ${px(m.F)}; strike ${K > m.F ? 'above' : 'below'} forward` },
    { k: 'Volatility used', v: pct(vol, 3), s: `ATM ${pct(m.atm, 2)}` },
    { k: 'Premium (domestic pips)', v: pips(P), s: `${pct(P / K, 3)} of domestic notional` },
    { k: 'Premium (% foreign)', v: pct(P / m.S, 3), s: `${money(P * m.N)} ${m.quote} total` },
    { k: 'Break-even at expiry', v: px(be), s: `${nf(Math.abs(be / m.S - 1) * 100, 2)}% from spot` },
    { k: 'Cash flow at inception', v: `${sgn > 0 ? '−' : '+'}${money(P * m.N)} ${m.quote}`, cls: sgn > 0 ? 'neg' : 'pos', s: sgn > 0 ? 'You pay premium' : 'You receive premium' },
  ]);
  const dfN = (d) => nf(d, 4);
  $('v-greeks').innerHTML = tbl(['Quantity', 'Per 1 foreign unit', 'Position', 'Unit / interpretation'], [
    ['Spot delta', dfN(g.delta), money(g.delta * Nf), `${m.base} to trade to hedge (sign: hedge is the opposite)`],
    ['Forward delta', dfN(g.deltaF), money(g.deltaF * Nf), `${m.base} forward delta`],
    ['Premium-adjusted delta', dfN(g.deltaPA), money(g.deltaPA * Nf), `${m.base} when premium paid in ${m.base}`],
    ['Gamma (1% spot move)', dfN(g.gamma * m.S * 0.01), money(g.gamma * m.S * 0.01 * Nf), `${m.base} change in delta per +1% in spot`],
    ['Vega (1 vol pt)', nf(g.vega * 0.01 * m.pipF, 2) + ' pips', money(g.vega * 0.01 * Nf), `${m.quote} per +1 vol point`],
    ['Theta (1 day)', nf(g.theta * m.pipF, 2) + ' pips', money(g.theta * Nf), `${m.quote} per calendar day`],
    ['Rho domestic (1%)', nf(g.rhoD * 0.01 * m.pipF, 2) + ' pips', money(g.rhoD * 0.01 * Nf), `${m.quote} per +1% in ${m.quote} rate`],
    ['Rho foreign (1%)', nf(g.rhoF * 0.01 * m.pipF, 2) + ' pips', money(g.rhoF * 0.01 * Nf), `${m.quote} per +1% in ${m.base} rate`],
    ['Vanna (per 1 vol pt)', nf(g.vanna * 0.01, 5), money(g.vanna * 0.01 * Nf), `Change in ${m.base} delta per +1 vol point`],
    ['Volga (per 1 vol pt²)', nf(g.volga * 0.0001 * m.pipF, 3) + ' pips', money(g.volga * 0.0001 * Nf), `${m.quote}, convexity in vol`],
  ]);
  const sx = lin(m.S * 0.88, m.S * 1.12, 61), Ts = [m.T, m.T / 4, m.T / 16], nm = (t) => `${nf(t * 365, 0)}d`;
  const vl = [{ x: K, label: 'Strike' }, { x: m.F, label: 'Forward' }];
  const val_ = (S, T, f) => f(FX.gk(type, S, K, T, m.rd, m.rf, vol));
  chart('v-c1', { series: [
    { name: 'Expiry payoff', x: sx, y: sx.map((S) => (type === 'C' ? Math.max(S - K, 0) : Math.max(K - S, 0)) * m.pipF), dash: '5 4', color: 3 },
    { name: `Today (${nm(m.T)})`, x: sx, y: sx.map((S) => val_(S, m.T, (g) => g.price) * m.pipF), color: 1 },
    { name: `Half life (${nm(m.T / 2)})`, x: sx, y: sx.map((S) => val_(S, m.T / 2, (g) => g.price) * m.pipF), color: 2 }],
    xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: `Value (${m.quote} pips)`, xFmt: px, vlines: vl, zero: true });
  chart('v-c2', { series: Ts.map((t, i) => ({ name: nm(t), x: sx, y: sx.map((S) => val_(S, t, (g) => g.delta)) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: 'Spot delta (per unit foreign)', xFmt: px, vlines: vl });
  chart('v-c3', { series: Ts.map((t) => ({ name: nm(t), x: sx, y: sx.map((S) => val_(S, t, (g) => g.gamma * S * 0.01 * 100)) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: 'Cash gamma (% notional per 1% spot)', xFmt: px, vlines: vl, zero: true });
  chart('v-c4', { series: Ts.map((t) => ({ name: nm(t), x: sx, y: sx.map((S) => val_(S, t, (g) => g.vega * 0.01 * m.pipF)) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: `Vega (${m.quote} pips per vol pt)`, xFmt: px, vlines: vl, zero: true });
  chart('v-c5', { series: Ts.map((t) => ({ name: nm(t), x: sx, y: sx.map((S) => val_(S, t, (g) => g.theta * m.pipF)) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: `Theta (${m.quote} pips per day)`, xFmt: px, vlines: vl });
  const kx = lin(m.F * Math.exp(-2.2 * m.atm * Math.sqrt(m.T)), m.F * Math.exp(2.2 * m.atm * Math.sqrt(m.T)), 50);
  chart('v-c6', { series: [
    { name: 'Smile vol', x: kx, y: kx.map((k) => FX.gk(type, m.S, k, m.T, m.rd, m.rf, sm.volK(k)).price * m.pipF), color: 1 },
    { name: 'Flat ATM vol', x: kx, y: kx.map((k) => FX.gk(type, m.S, k, m.T, m.rd, m.rf, m.atm).price * m.pipF), color: 2, dash: '5 4' }],
    xLabel: `Strike (${m.quote} per ${m.base})`, yLabel: `Premium (${m.quote} pips)`, xFmt: px, vlines: [{ x: K, label: 'Strike' }], zero: true });
});

/* =====================  3. SMILE  ===================== */
DEF('smile', 'Smile and quotes', () => `
<div class="split">
<div class="card prose"><h3>From three quotes to a smile</h3>
<p>FX desks quote volatility per tenor as three numbers: ATM, the 25Δ risk reversal RR = σ₂₅C − σ₂₅P and the 25Δ butterfly BF = ½(σ₂₅C + σ₂₅P) − σ_ATM. The wings follow as</p>
<pre class="eq">σ₂₅C = σ_ATM + BF + RR/2        σ₂₅P = σ_ATM + BF − RR/2</pre>
<p>Here the smile is interpolated by a quadratic in forward call-delta x, σ(x) = σ_ATM − 2·RR·(x−½) + 16·BF·(x−½)², which reproduces the three quotes exactly. Strikes then solve <i>K = K(Δ, σ(K))</i> self-consistently. Production desks distinguish the market strangle from the smile strangle and use vanna–volga or SABR/SVI fits; the quadratic is a transparent teaching approximation.</p>
<p>The lower chart applies Breeden–Litzenberger: q(K) = e^(rd T) ∂²C/∂K². The risk-reversal tilts the density, the butterfly fattens both tails relative to the lognormal with flat ATM volatility.</p></div>
<div class="card"><h3>Reading the quotes</h3><div id="s-table"></div></div></div>
<div class="cgrid">
${chartBox('s-c1', 'Implied volatility versus strike', 'Smile-consistent vols')}
${chartBox('s-c2', 'Implied volatility versus forward call-delta', 'Quote space: 25Δ put at x = 0.75, 25Δ call at x = 0.25')}
${chartBox('s-c3', 'Risk-neutral density of terminal spot', 'Breeden–Litzenberger on the smile, versus flat ATM vol')}
${chartBox('s-c4', 'Cumulative probability', 'Smile versus flat ATM vol: tail probabilities')}
</div>
${pyBox(PY.smile)}`, () => {
  const m = G, sm = m.sm, conv = m.conv, cn = { spot: 'spot Δ', fwd: 'forward Δ', pa: 'premium-adj. Δ' }[conv];
  const rows = []; const pts = [['10Δ put', 'P', 0.10], ['25Δ put', 'P', 0.25], ['35Δ put', 'P', 0.35], ['ATM (DNS)', null, 0], ['35Δ call', 'C', 0.35], ['25Δ call', 'C', 0.25], ['10Δ call', 'C', 0.10]];
  pts.forEach(([n, t, d]) => {
    const K = t ? FX.strikeFromDelta(t, d, conv, sm, m.S, m.T, m.rd, m.rf) : sm.atmStrikeDNS;
    if (!K) { rows.push([n, '–', '–', '–', '–']); return; }
    const v = sm.volK(K), g = FX.gk(t || 'C', m.S, K, m.T, m.rd, m.rf, v);
    rows.push([n, px(K), pct(v, 3), pips(g.price), pct(g.price / m.S, 3)]);
  });
  $('s-table').innerHTML = tbl(['Point', 'Strike', 'Vol', `Premium (${m.quote} pips)`, '% foreign'], rows) + `<p class="note">Delta convention: ${cn}. 10Δ points are extrapolated by the quadratic and are indicative.</p>`;
  const w = m.atm * Math.sqrt(m.T), ks = lin(m.F * Math.exp(-2.6 * w), m.F * Math.exp(2.6 * w), 120);
  const vs = ks.map((k) => sm.volK(k) * 100);
  chart('s-c1', { series: [{ name: 'Smile', x: ks, y: vs, area: true }], xLabel: `Strike (${m.quote} per ${m.base})`, yLabel: 'Implied vol (%)', xFmt: px, vlines: [{ x: sm.atmStrikeDNS, label: 'ATM DNS' }, { x: m.F, label: 'Forward' }], hlines: [{ y: m.atm * 100 }] });
  const xs = lin(0.05, 0.95, 60);
  chart('s-c2', { series: [{ name: 'Smile', x: xs, y: xs.map((x) => sm.sig(x) * 100) }], xLabel: 'Forward call delta x', yLabel: 'Implied vol (%)', xFmt: (v) => nf(v, 2), vlines: [{ x: 0.25, label: '25Δ call' }, { x: 0.75, label: '25Δ put' }] });
  const kd = lin(m.F * Math.exp(-3.4 * w), m.F * Math.exp(3.4 * w), 260), h = (kd[1] - kd[0]);
  const C = (k, v) => FX.gk('C', m.S, k, m.T, m.rd, m.rf, v).price;
  const dens = (volf) => kd.map((k, i) => (i === 0 || i === kd.length - 1) ? NaN : Math.exp(m.rd * m.T) * (C(k + h, volf(k + h)) - 2 * C(k, volf(k)) + C(k - h, volf(k - h))) / (h * h));
  const dS = dens((k) => sm.volK(k)), dF = dens(() => m.atm);
  chart('s-c3', { series: [{ name: 'Smile', x: kd, y: dS, color: 1, area: true }, { name: 'Flat ATM vol', x: kd, y: dF, color: 2, dash: '5 4' }], xLabel: `Terminal spot (${m.quote} per ${m.base})`, yLabel: `Density (per ${m.quote})`, xFmt: px, vlines: [{ x: m.F, label: 'Forward' }], zero: true });
  const cdf = (volf) => kd.map((k, i) => { const e = k * 1e-4; return (i === 0 || i === kd.length - 1) ? NaN : 1 + Math.exp(m.rd * m.T) * (C(k + e, volf(k + e)) - C(k - e, volf(k - e))) / (2 * e); });
  chart('s-c4', { series: [{ name: 'Smile', x: kd, y: cdf((k) => sm.volK(k)).map((v) => v * 100), color: 1 }, { name: 'Flat ATM vol', x: kd, y: cdf(() => m.atm).map((v) => v * 100), color: 2, dash: '5 4' }], xLabel: `Terminal spot (${m.quote} per ${m.base})`, yLabel: 'P(S_T < K) (%)', xFmt: px, vlines: [{ x: m.F, label: 'Forward' }] });
});

/* =====================  4. STRATEGIES  ===================== */
DEF('strat', 'Strategies', () => `
<div class="split">
<div class="card prose"><h3>Concept</h3>
<p>Most corporate hedges are packages of vanillas. A <b>collar / risk reversal</b> finances the purchase of a call with the sale of an out-of-the-money put, and is quoted at zero cost by solving for the put strike. A <b>seagull</b> additionally sells a further-out call to cap the upside and lower the cost. A <b>straddle</b> or <b>strangle</b> is a pure volatility position. Every leg is priced at its own smile vol (sticky strike), so the net premium contains the skew cost: a zero-cost collar is not symmetric in delta unless the risk reversal is zero.</p>
<p>The chart shows the net value per unit of foreign notional for a buyer of the package; the dashed line is the expiry payoff net of the premium financing at spot (no carry).</p></div>
<div class="card"><h3>Structure</h3><div class="fg">
${sel('st-kind', 'Package', [['collarB', 'Collar: buy base call, sell put'], ['collarS', 'Collar: buy base put, sell call'], ['seagull', 'Seagull: long call, short call, short put'], ['straddle', 'Straddle (ATM DNS)'], ['strangle', 'Strangle'], ['cspread', 'Call spread'], ['call', 'Single call'], ['put', 'Single put']], 'collarB')}
${fld('st-d1', 'Main leg delta', 25, { step: 1, unit: 'Δ%' })}
${fld('st-d2', 'Second leg delta', 10, { step: 1, unit: 'Δ%' })}
${sel('st-zero', 'Short-leg strike', [['solve', 'Solve for zero cost'], ['delta', 'Use delta (above)']], 'solve')}
</div></div></div>
<div id="st-tiles" class="tiles"></div>
<div class="card"><h3>Legs</h3><div id="st-legs"></div></div>
<div class="cgrid">
${chartBox('st-c1', 'Package value versus spot', 'Expiry payoff, value today and value at half life')}
${chartBox('st-c2', 'Package delta and vega profile', 'Net spot delta (foreign units per unit) and net vega (pips per vol pt)')}
</div>`, () => {
  const m = G, sm = m.sm, kind = $('st-kind').value, d1 = val('st-d1') / 100, d2 = val('st-d2') / 100, solve = $('st-zero').value === 'solve';
  $('st-d2').disabled = !['seagull', 'cspread'].includes(kind);
  const sk = (t, d) => FX.strikeFromDelta(t, d, m.conv, sm, m.S, m.T, m.rd, m.rf);
  const leg = (t, s, K, name) => ({ t, s, K, v: sm.volK(K), name });
  const prem = (L) => FX.gk(L.t, m.S, L.K, m.T, m.rd, m.rf, L.v).price * L.s;
  const solvePut = (target) => { const f = (K) => FX.gk('P', m.S, K, m.T, m.rd, m.rf, sm.volK(K)).price - target; return FX.bisect(f, m.F / 4, m.F * 1.0001); };
  const solveCall = (target) => { const f = (K) => FX.gk('C', m.S, K, m.T, m.rd, m.rf, sm.volK(K)).price - target; return FX.bisect((K) => -f(K), m.F * 0.9999, m.F * 4); };
  let L = [];
  try {
    if (kind === 'call') L = [leg('C', 1, sk('C', d1), 'Buy call')];
    else if (kind === 'put') L = [leg('P', 1, sk('P', d1), 'Buy put')];
    else if (kind === 'straddle') L = [leg('C', 1, sm.atmStrikeDNS, 'Buy call'), leg('P', 1, sm.atmStrikeDNS, 'Buy put')];
    else if (kind === 'strangle') L = [leg('C', 1, sk('C', d1), 'Buy call'), leg('P', 1, sk('P', d1), 'Buy put')];
    else if (kind === 'cspread') L = [leg('C', 1, sk('C', Math.max(d1, d2)), 'Buy call'), leg('C', -1, sk('C', Math.min(d1, d2)), 'Sell call')];
    else if (kind === 'collarB') { const c = leg('C', 1, sk('C', d1), 'Buy call'); const Kp = solve ? solvePut(prem(c)) : sk('P', d1); L = [c, leg('P', -1, Kp, 'Sell put')]; }
    else if (kind === 'collarS') { const p = leg('P', 1, sk('P', d1), 'Buy put'); const Kc = solve ? solveCall(prem(p)) : sk('C', d1); L = [p, leg('C', -1, Kc, 'Sell call')]; }
    else if (kind === 'seagull') { const c1 = leg('C', 1, sk('C', d1), 'Buy call'), c2 = leg('C', -1, sk('C', Math.min(d2, d1 * 0.9)), 'Sell call'); const Kp = solve ? solvePut(prem(c1) + prem(c2)) : sk('P', d1); L = [c1, c2, leg('P', -1, Kp, 'Sell put')]; }
  } catch (e) { L = []; }
  if (!L.length || L.some((l) => !l.K || !isFinite(l.K))) { $('st-tiles').innerHTML = '<div class="warn">A strike could not be found for these inputs. Change the deltas or choose "Use delta".</div>'; $('st-legs').innerHTML = ''; return; }
  const net = L.reduce((a, l) => a + prem(l), 0);
  const gs = L.map((l) => FX.gk(l.t, m.S, l.K, m.T, m.rd, m.rf, l.v));
  const nd = gs.reduce((a, g, i) => a + g.delta * L[i].s, 0), nv = gs.reduce((a, g, i) => a + g.vega * L[i].s, 0), ng = gs.reduce((a, g, i) => a + g.gamma * L[i].s, 0), nth = gs.reduce((a, g, i) => a + g.theta * L[i].s, 0);
  tiles('st-tiles', [
    { k: 'Net premium (pips)', v: (net >= 0 ? '' : '+') + pips(Math.abs(net)), s: net > 1e-6 ? 'You pay' : net < -1e-6 ? 'You receive' : 'Zero cost', cls: Math.abs(net) < 1e-5 ? '' : net > 0 ? 'neg' : 'pos' },
    { k: 'Net spot delta', v: nf(nd, 4), s: `${money(nd * m.N)} ${m.base}` },
    { k: 'Net vega (1 vol pt)', v: `${money(nv * 0.01 * m.N)}`, s: `${m.quote}` },
    { k: 'Net gamma (1% move)', v: money(ng * m.S * 0.01 * m.N), s: `${m.base} delta change` },
    { k: 'Net theta (1 day)', v: money(nth * m.N), s: `${m.quote} per day` },
  ]);
  $('st-legs').innerHTML = tbl(['Leg', 'Strike', 'Vol', 'Delta', `Premium (${m.quote} pips)`, 'Vega (1 pt, pips)'], L.map((l, i) => [l.name, px(l.K), pct(l.v, 3), nf(gs[i].delta * l.s, 3), pips(prem(l)), nf(gs[i].vega * l.s * 0.01 * m.pipF, 2)]));
  const sx = lin(m.S * 0.86, m.S * 1.14, 69), V = (S, T) => L.reduce((a, l) => a + l.s * FX.gk(l.t, S, l.K, T, m.rd, m.rf, l.v).price, 0);
  const pay = (S) => L.reduce((a, l) => a + l.s * (l.t === 'C' ? Math.max(S - l.K, 0) : Math.max(l.K - S, 0)), 0);
  chart('st-c1', { series: [
    { name: 'Expiry payoff', x: sx, y: sx.map((S) => pay(S) * m.pipF), dash: '5 4', color: 3 },
    { name: 'Expiry P&L (net of premium)', x: sx, y: sx.map((S) => (pay(S) - net) * m.pipF), color: 4 },
    { name: 'Value today', x: sx, y: sx.map((S) => V(S, m.T) * m.pipF), color: 1 },
    { name: 'Value at half life', x: sx, y: sx.map((S) => V(S, m.T / 2) * m.pipF), color: 2 }],
    xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: `Value (${m.quote} pips)`, xFmt: px, vlines: [{ x: m.F, label: 'Forward' }], zero: true });
  chart('st-c2', { series: [
    { name: 'Net spot delta', x: sx, y: sx.map((S) => L.reduce((a, l) => a + l.s * FX.gk(l.t, S, l.K, m.T, m.rd, m.rf, l.v).delta, 0)), color: 1 },
    { name: 'Net vega / 100 (pips)', x: sx, y: sx.map((S) => L.reduce((a, l) => a + l.s * FX.gk(l.t, S, l.K, m.T, m.rd, m.rf, l.v).vega * 0.01 * m.pipF, 0) / 100), color: 2, dash: '5 4' }],
    xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: 'Net delta (units); vega scaled', xFmt: px, vlines: [{ x: m.F, label: 'Forward' }], zero: true });
});

/* =====================  5. OVER TIME  ===================== */
function currentOption(m) {
  const type = $('v-type').value, sgn = $('v-side').value === 'buy' ? 1 : -1;
  const K = $('v-kmode').value === 'delta' ? FX.strikeFromDelta(type, val('v-delta') / 100, m.conv, m.sm, m.S, m.T, m.rd, m.rf) : val('v-strike');
  const vm = $('v-vmode').value, vol = vm === 'smile' ? m.sm.volK(K) : vm === 'atm' ? m.atm : val('v-vol') / 100;
  return { type, sgn, K, vol };
}
DEF('life', 'Over time', () => `
<div class="split">
<div class="card prose"><h3>Concept</h3>
<p>After inception an option position changes value through five channels. For a small move,</p>
<pre class="eq">ΔV ≈ Δ·dS + ½Γ·dS² + ν·dσ + vanna·dS·dσ + ½ volga·dσ² + Θ·dt</pre>
<p>The Taylor attribution is compared with a full revaluation; the difference is the residual (higher-order terms). Volatility is held sticky-strike: the vol at the strike moves by the shock, independently of spot.</p>
<p>A delta-hedged long option earns, on each step, ≈ ½ Γ S² (σ²_realised − σ²_implied) dt. The simulator below hedges the option selected on the <b>Vanilla</b> tab and shows how realised volatility, hedging frequency and path shape drive the final P&amp;L (simulated, geometric Brownian motion, drift equal to the forward drift).</p></div>
<div class="card"><h3>Scenario</h3><div class="fg">
${rng_('l-ds', 'Spot move', 1.5, -10, 10, 0.25, '%')}
${rng_('l-dv', 'Vol move (parallel)', 0.5, -4, 4, 0.1, ' pts')}
${rng_('l-dd', 'Days elapsed', 20, 0, 179, 1, ' d')}
</div><p class="note">Applies to the option held on the Vanilla tab (direction, strike, volatility rule).</p></div></div>
<div id="l-tiles" class="tiles"></div>
<div class="cgrid">
${chartBox('l-c1', 'P&L attribution', 'Position, domestic currency; sum of Taylor terms against full revaluation')}
<figure class="cbox"><figcaption><b>Full revaluation grid</b><span>P&amp;L (domestic currency) for spot move × vol move, days elapsed as set</span></figcaption><div id="l-grid"></div></figure>
${chartBox('l-c2', 'Option value as time passes', 'At fixed spot; value in pips against days remaining')}
${chartBox('l-c3', 'Greeks at the strike as expiry approaches', 'Gamma explodes, vega fades, theta accelerates')}
</div>
<div class="card"><h3>Delta-hedging simulator</h3>
<div class="fg">
${fld('h-vr', 'Realised vol', 9.5, { step: 0.1, unit: '%' })}
${sel('h-freq', 'Hedge frequency', [['12', 'Monthly'], ['52', 'Weekly'], ['252', 'Daily'], ['1008', 'Four per day']], '252')}
${fld('h-seed', 'Seed', 7, { step: 1 })}
${sel('h-np', 'Paths', [['200', '200'], ['500', '500'], ['1000', '1000']], '500')}
</div>
<div id="h-tiles" class="tiles"></div>
<div class="cgrid">
<figure class="cbox"><figcaption><b>One simulated path</b><span>Spot and cumulative hedged P&amp;L (simulated)</span></figcaption><div id="h-c1" class="chart"></div><div id="h-c1b" class="chart"></div></figure>
${chartBox('h-c2', 'Terminal hedged P&L distribution', 'Long option delta-hedged at the pricing vol (simulated)')}
</div></div>
${pyBox(PY.life)}`, () => {
  const m = G, o = currentOption(m);
  if (!o.K || !isFinite(o.K)) { $('l-tiles').innerHTML = '<div class="warn">Define a valid strike on the Vanilla tab.</div>'; return; }
  const { type, sgn, K, vol } = o, Nf = m.N * sgn;
  $('l-dd').max = Math.max(0, Math.floor(m.days) - 1);
  ['l-ds', 'l-dv', 'l-dd'].forEach((id) => { $(id + '-o').textContent = $(id).value + ({ 'l-ds': '%', 'l-dv': ' pts', 'l-dd': ' d' })[id]; });
  const dsP = val('l-ds') / 100, dv = val('l-dv') / 100, dd = Math.min(val('l-dd'), m.days - 1);
  const g0 = FX.gk(type, m.S, K, m.T, m.rd, m.rf, vol), S1 = m.S * (1 + dsP), T1 = m.T - dd / 365;
  const full = (FX.gk(type, S1, K, T1, m.rd, m.rf, vol + dv).price - g0.price) * Nf, dS = S1 - m.S;
  const parts = [['Delta', g0.delta * dS], ['Gamma', 0.5 * g0.gamma * dS * dS], ['Vega', g0.vega * dv], ['Vanna', g0.vanna * dS * dv], ['Volga', 0.5 * g0.volga * dv * dv], ['Theta', g0.theta * dd]].map(([n, v]) => [n, v * Nf]);
  const tay = parts.reduce((a, p) => a + p[1], 0);
  tiles('l-tiles', [
    { k: 'Full revaluation P&L', v: `${sgnf(full, 0)}`, cls: full >= 0 ? 'pos' : 'neg', s: `${m.quote}` },
    { k: 'Taylor sum', v: sgnf(tay, 0), s: `${m.quote}` },
    { k: 'Residual', v: sgnf(full - tay, 0), s: `${nf(Math.abs(full) > 1 ? Math.abs((full - tay) / full) * 100 : 0, 1)}% of full` },
    { k: 'Option value today', v: money(g0.price * Nf), s: `${m.quote}, mark-to-market of the position` },
  ]);
  const cats = [...parts.map((p) => p[0]), 'Taylor', 'Full'], vals = [...parts.map((p) => p[1]), tay, full];
  chart('l-c1', { series: [{ name: 'P&L', x: cats.map((_, i) => i), y: vals, bars: true, bw: 0.7, cols: vals.map((v, i) => (i >= parts.length ? 'var(--c3)' : v >= 0 ? 'var(--good)' : 'var(--bad)')) }], xTicks: cats.map((c, i) => ({ x: i, label: c })), xLabel: 'Component', yLabel: `P&L (${m.quote})`, yFmt: (v) => nf(v / 1000, 1) + 'k', legend: false });
  const sh = [-6, -4, -2, 0, 2, 4, 6], vh = [-2, -1, 0, 1, 2];
  const cell = (a, b) => (FX.gk(type, m.S * (1 + a / 100), K, T1, m.rd, m.rf, vol + b / 100).price - g0.price) * Nf;
  const mx = Math.max(...sh.flatMap((a) => vh.map((b) => Math.abs(cell(a, b))))) || 1;
  $('l-grid').innerHTML = `<div class="tw"><table class="heat"><thead><tr><th>Vol ↓ / Spot →</th>${sh.map((a) => `<th>${sgnf(a, 0)}%</th>`).join('')}</tr></thead><tbody>${vh.map((b) => `<tr><th>${sgnf(b, 0)} pts</th>${sh.map((a) => { const c = cell(a, b), w = Math.min(100, Math.abs(c) / mx * 100); return `<td style="background:color-mix(in srgb, var(${c >= 0 ? '--good' : '--bad'}) ${w.toFixed(0)}%, transparent)">${nf(c / 1000, 0)}k</td>`; }).join('')}</tr>`).join('')}</tbody></table></div>`;
  const dgrid = lin(Math.max(m.days, 2), 1, 70);
  chart('l-c2', { series: [[K, 'At the strike'], [m.S, 'At current spot'], [m.S * 1.03, 'Spot +3%']].map(([s, n], i) => ({ name: n + ` (${px(s)})`, x: dgrid, y: dgrid.map((d) => FX.gk(type, s, K, d / 365, m.rd, m.rf, vol).price * m.pipF) })), xLabel: 'Days to expiry (d)', yLabel: `Value (${m.quote} pips)`, xFmt: (v) => nf(v, 0), zero: true });
  const at = dgrid.map((d) => FX.gk(type, K, K, d / 365, m.rd, m.rf, vol));
  const rel = (f) => { const a = at.map(f); return a.map((v) => v / a[0]); };
  chart('l-c3', { series: [
    { name: 'Vega', x: dgrid, y: rel((g) => g.vega) },
    { name: 'Theta (absolute)', x: dgrid, y: rel((g) => Math.abs(g.theta)) },
    { name: 'Gamma', x: dgrid, y: rel((g) => g.gamma) }],
    xLabel: 'Days to expiry (d)', yLabel: 'Greek relative to its value at inception (×)', xFmt: (v) => nf(v, 0), zero: true });
  // delta-hedge simulation (long option)
  const vr = val('h-vr') / 100, spy = +$('h-freq').value, n = Math.max(1, Math.round(m.T * spy)), np_ = +$('h-np').value, dt = m.T / n;
  const run = (rand, rec) => {
    let S = m.S, g = FX.gk(type, S, K, m.T, m.rd, m.rf, vol), V = g.price, h = g.delta, cum = 0, gam = 0; const sp = [S], pl = [0], tm = [0];
    for (let i = 0; i < n; i++) {
      const S1v = S * Math.exp((m.rd - m.rf - 0.5 * vr * vr) * dt + vr * Math.sqrt(dt) * rand()), T1 = m.T - (i + 1) * dt; let V1, g1 = null;
      if (i === n - 1) V1 = type === 'C' ? Math.max(S1v - K, 0) : Math.max(K - S1v, 0); else { g1 = FX.gk(type, S1v, K, T1, m.rd, m.rf, vol); V1 = g1.price; }
      cum += (V1 - V - m.rd * V * dt) - h * (S1v - S - (m.rd - m.rf) * S * dt); gam += 0.5 * g.gamma * S * S * (vr * vr - vol * vol) * dt;
      S = S1v; V = V1; g = g1; h = g1 ? g1.delta : 0; if (rec) { sp.push(S); pl.push(cum * m.pipF); tm.push((i + 1) * dt * 365); }
    }
    return { cum, gam, sp, pl, tm };
  };
  const gen = FX.normals(FX.rng(val('h-seed') | 0)); const first = run(gen, true), res = [first.cum];
  for (let p = 1; p < np_; p++) res.push(run(gen, false).cum);
  const mean = res.reduce((a, b) => a + b, 0) / res.length, sd = Math.sqrt(res.reduce((a, b) => a + (b - mean) ** 2, 0) / (res.length - 1));
  const theo = 0.5 * g0.gamma * m.S * m.S * (vr * vr - vol * vol) * m.T;
  tiles('h-tiles', [
    { k: 'Mean hedged P&L (pips)', v: sgnf(mean * m.pipF, 1), cls: mean >= 0 ? 'pos' : 'neg', s: `Std. error ${nf(sd / Math.sqrt(np_) * m.pipF, 2)} pips` },
    { k: 'Std. dev. across paths (pips)', v: nf(sd * m.pipF, 1), s: `${n} rebalances per path` },
    { k: 'Static ½ΓS²(σr²−σi²)T estimate', v: sgnf(theo * m.pipF, 1), s: 'Gamma at inception, pips; ignores path' },
    { k: 'Vega-based estimate', v: sgnf(g0.vega * (vr - vol) * m.pipF, 1), s: 'ν(σr − σi), pips; first-order guide' },
  ]);
  chart('h-c1', { series: [{ name: `Spot (${m.quote})`, x: first.tm, y: first.sp, color: 1 }], xLabel: 'Days elapsed (d)', yLabel: `Spot (${m.quote} per ${m.base})`, xFmt: (v) => nf(v, 0), vlines: [], hlines: [{ y: K }], h: 250 });
  chart('h-c1b', { series: [{ name: 'Cumulative hedged P&L (pips)', x: first.tm, y: first.pl, color: 2, area: true }], xLabel: 'Days elapsed (d)', yLabel: `Hedged P&L (${m.quote} pips)`, xFmt: (v) => nf(v, 0), zero: true, h: 220 });
  const lo = mean - 3.5 * sd, hi = mean + 3.5 * sd, hg = histogram(res.map((v) => v * m.pipF), 36, lo * m.pipF, hi * m.pipF);
  chart('h-c2', { series: [{ name: 'Paths (%)', x: hg.x, y: hg.y, bars: true, bw: hg.bw }], xLabel: `Terminal hedged P&L (${m.quote} pips)`, yLabel: 'Share of paths (%)', xFmt: (v) => nf(v, 0), legend: false, vlines: [{ x: 0, label: 'Zero' }] });
});


/* =====================  5b. GREEKS THROUGH TIME  ===================== */
DEF('gpath', 'Greeks to expiry', () => `
<div class="split">
<div class="card prose"><h3>Concept</h3>
<p>The Greeks of a fixed option are not constants: they are functions of spot and of time to expiry τ. Holding the option from inception to expiry along a spot path S(t), with volatility fixed at the strike (sticky strike), gives the trajectory of each sensitivity. Three paths are simulated deterministically: spot rising, falling, and unchanged.</p>
<pre class="eq">Γ ∝ 1 / (S σ √τ)     ν ∝ √τ · n(d₁)     Θ ≈ −½ σ² S² Γ + carry     Δ → 1{S &gt; K} as τ → 0</pre>
<p><b>At the money</b> gamma rises as 1/√τ while vega falls as √τ, so the position trades vega risk for gamma risk as expiry approaches. <b>Out of the money</b> (path moving away from the strike) all four Greeks decay towards zero. <b>In the money</b> delta saturates at ±1 and gamma, vega and theta vanish. The path that ends near the strike has the largest late-life gamma and theta (pin risk).</p>
<p>The option is the one defined on the <b>Vanilla</b> tab (strike, type, volatility rule); charts show a long position per unit of foreign notional.</p></div>
<div class="card"><h3>Scenario</h3><div class="fg">
${fld('gp-move', 'Terminal spot move', 5, { step: 0.5, unit: '% ±' })}
${sel('gp-shape', 'Path shape', [['lin', 'Steady drift'], ['late', 'Move late in life'], ['early', 'Move early in life']], 'lin')}
</div><p class="note">Up path: S<sub>T</sub> = S₀(1 + move); down path: S₀(1 − move); flat: S₀. Log-linear interpolation in between (shape alters timing).</p></div></div>
<div class="cgrid">
${chartBox('gp-c0', 'Spot paths', 'Deterministic scenarios, strike shown as dashed line')}
${chartBox('gp-c1', 'Option value', 'Pips of domestic currency per unit foreign')}
${chartBox('gp-c2', 'Delta', 'Spot delta, per unit foreign')}
${chartBox('gp-c3', 'Gamma', 'Cash gamma: % of notional change in delta per 1% spot move')}
${chartBox('gp-c4', 'Vega', 'Pips per vol point')}
${chartBox('gp-c5', 'Theta', 'Pips per calendar day')}
</div>
<div class="card"><h3>Checkpoints</h3><div id="gp-table"></div></div>`, () => {
  const m = G, o = currentOption(m);
  if (!o.K || !isFinite(o.K)) { $('gp-table').innerHTML = '<div class="warn">Define a valid strike on the Vanilla tab.</div>'; return; }
  const { type, K, vol } = o, mv = val('gp-move') / 100, shape = $('gp-shape').value, D = m.days;
  const sh = (u) => (shape === 'late' ? u * u * u : shape === 'early' ? 1 - Math.pow(1 - u, 3) : u);
  const ts = lin(0, D - 0.5, 90), sc = [['Up', 1 + mv, 1], ['Flat', 1, 2], ['Down', 1 - mv, 4]];
  const path = (k) => ts.map((t) => m.S * Math.exp(Math.log(k) * sh(t / D)));
  const gs = sc.map(([, k]) => path(k).map((S, i) => FX.gk(type, S, K, (D - ts[i]) / 365, m.rd, m.rf, vol)));
  const ser = (f) => sc.map(([n, , c], j) => ({ name: n, x: ts, y: gs[j].map((g, i) => f(g, path(sc[j][1])[i])), color: c === 4 ? 4 : c === 2 ? 3 : 1 }));
  const px_ = sc.map(([, k]) => path(k));
  const colr = (c) => (c === 4 ? 4 : c === 2 ? 3 : 1);
  const mk = (f) => sc.map(([n, , c], j) => ({ name: n, x: ts, y: gs[j].map((g, i) => f(g, px_[j][i])), color: colr(c) }));
  const base = { xLabel: 'Days elapsed since inception (d)', xFmt: (v) => nf(v, 0) };
  chart('gp-c0', { ...base, series: sc.map(([n, , c], j) => ({ name: n, x: ts, y: px_[j], color: colr(c) })), yLabel: `Spot (${m.quote} per ${m.base})`, yFmt: px, hlines: [{ y: K }] });
  chart('gp-c1', { ...base, series: mk((g) => g.price * m.pipF), yLabel: `Value (${m.quote} pips)`, zero: true });
  chart('gp-c2', { ...base, series: mk((g) => g.delta), yLabel: 'Spot delta (per unit foreign)', zero: true });
  chart('gp-c3', { ...base, series: mk((g, S) => g.gamma * S * 0.01 * 100), yLabel: 'Cash gamma (% notional per 1%)', zero: true });
  chart('gp-c4', { ...base, series: mk((g) => g.vega * 0.01 * m.pipF), yLabel: `Vega (${m.quote} pips per vol pt)`, zero: true });
  chart('gp-c5', { ...base, series: mk((g) => g.theta * m.pipF), yLabel: `Theta (${m.quote} pips per day)` });
  const marks = [0, 0.25, 0.5, 0.75, 0.9, 0.99], rows = [];
  sc.forEach(([n, k], j) => marks.forEach((u) => {
    const t = Math.min(u * D, D - 0.5), S = m.S * Math.exp(Math.log(k) * sh(t / D)), g = FX.gk(type, S, K, (D - t) / 365, m.rd, m.rf, vol);
    rows.push([n, nf(D - t, 0) + ' d', px(S), nf(g.delta, 3), nf(g.gamma * S * 1, 3) === '' ? '' : nf(g.gamma * S * 0.01 * 100, 2) + '%', nf(g.vega * 0.01 * m.pipF, 2), nf(g.theta * m.pipF, 2), nf(g.price * m.pipF, 1)]);
  }));
  $('gp-table').innerHTML = tbl(['Path', 'Days left', 'Spot', 'Delta', 'Cash gamma', `Vega (pips/pt)`, 'Theta (pips/d)', 'Value (pips)'], rows);
});


/* =====================  5c. GREEKS HEATMAP  ===================== */
const HM_GREEKS = {
  price: { n: 'Value', u: (m) => `${m.quote} pips`, f: (g, S, m) => g.price * m.pipF },
  delta: { n: 'Delta (spot)', u: () => 'per unit foreign', f: (g) => g.delta },
  gamma: { n: 'Cash gamma', u: () => '% notional per 1% spot', f: (g, S) => g.gamma * S * 0.01 * 100 },
  vega: { n: 'Vega', u: (m) => `${m.quote} pips per vol pt`, f: (g, S, m) => g.vega * 0.01 * m.pipF },
  theta: { n: 'Theta', u: (m) => `${m.quote} pips per day`, f: (g, S, m) => g.theta * m.pipF },
  vanna: { n: 'Vanna', u: () => 'Δ change per vol pt', f: (g) => g.vanna * 0.01 },
  volga: { n: 'Volga', u: (m) => `${m.quote} pips per vol pt²`, f: (g, S, m) => g.volga * 1e-4 * m.pipF },
};
let HM = null;
function rgbOf(v) { const c = document.createElement('canvas').getContext('2d'); c.fillStyle = getComputedStyle(document.documentElement).getPropertyValue(v).trim() || '#888'; const h = c.fillStyle; if (h[0] === '#') return [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16)); const q = h.match(/[\d.]+/g); return q.slice(0, 3).map(Number); }
const mixc = (a, b, t) => a.map((x, i) => Math.round(x + (b[i] - x) * t));
DEF('heat', 'Greeks heatmap', () => `
<div class="split">
<div class="card prose"><h3>Concept</h3>
<p>Each Greek is a surface G(S, τ) over spot and time to expiry. The map shows the whole surface for the Vanilla-tab option at once: vertical axis is the time left (expiry at the bottom), horizontal axis is spot. Read it along a row to see the profile at a fixed date, and down a column to see how a fixed spot level decays through time.</p>
<p>The dashed cone marks the ±1σ and ±2σ range of spot reachable from today under the option's vol, so the part of the surface a position is likely to traverse is visible. Colour limits are clipped at the 98th percentile so that the near-expiry singularity at the strike does not wash out the rest. Hover to read every Greek at a point.</p></div>
<div class="card"><h3>Surface</h3><div class="fg">
${sel('hm-g', 'Greek', Object.entries(HM_GREEKS).map(([k, v]) => [k, v.n]), 'gamma')}
${fld('hm-rng', 'Spot range', 12, { step: 1, unit: '% ±' })}
${rng_('hm-tau', 'Cross-section: days left', 90, 1, 365, 1, ' d')}
</div></div></div>
<figure class="cbox"><figcaption><b id="hm-title">Heatmap</b><span id="hm-sub"></span></figcaption>
<div class="hmwrap"><canvas id="hm-cv" aria-label="Greek heatmap over spot and time to expiry"></canvas></div>
<div id="hm-read" class="note"></div></figure>
<div class="cgrid">${chartBox('hm-c1', 'Cross-section at fixed time to expiry', 'The horizontal slices of the map above, for the chosen days left and two shorter horizons')}</div>`, () => {
  const m = G, o = currentOption(m);
  if (!o.K || !isFinite(o.K)) { $('hm-read').innerHTML = '<div class="warn">Define a valid strike on the Vanilla tab.</div>'; return; }
  const { type, K, vol } = o, key = $('hm-g').value, def = HM_GREEKS[key], D = m.days, rg = val('hm-rng') / 100;
  $('hm-tau').max = Math.max(2, Math.ceil(D)); if (+$('hm-tau').value > D) $('hm-tau').value = Math.ceil(D);
  const S0 = m.S * (1 - rg), S1 = m.S * (1 + rg), nx = 120, ny = 80, tmin = 0.5;
  const at = (S, tau) => FX.gk(type, S, K, tau / 365, m.rd, m.rf, vol);
  const vals = new Float64Array(nx * ny); const abs = [];
  for (let j = 0; j < ny; j++) { const tau = D - (D - tmin) * j / (ny - 1); for (let i = 0; i < nx; i++) { const S = S0 + (S1 - S0) * i / (nx - 1), v = def.f(at(S, tau), S, m); vals[j * nx + i] = v; abs.push(Math.abs(v)); } }
  abs.sort((a, b) => a - b);
  let lo = Math.min(...vals), hi = Math.max(...vals); const clip = abs[Math.floor(0.98 * (abs.length - 1))] || 1, signed = lo < -1e-9 * clip && hi > 1e-9 * clip;
  if (signed) { lo = -Math.min(clip, Math.max(-lo, hi)); hi = -lo; } else { const pos = hi > 0; lo = pos ? 0 : -clip; hi = pos ? clip : 0; if (pos && lo === hi) hi = 1; }
  HM = { m, S0, S1, D, tmin, nx, ny, vals, lo, hi, signed, key, def, at, K, vol, type };
  $('hm-title').textContent = `${def.n} versus spot and time to expiry`; $('hm-sub').textContent = `${def.u(m)}; long option per unit foreign notional; strike ${px(K)}, vol ${pct(vol, 2)}`;
  drawHeat();
  const tau0 = val('hm-tau'), xs = lin(S0, S1, 100), taus = [tau0, tau0 / 3, Math.max(tau0 / 10, tmin)];
  chart('hm-c1', { series: taus.map((t, k) => ({ name: `${nf(t, 1)} d left`, x: xs, y: xs.map((S) => def.f(at(S, t), S, m)) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: `${def.n} (${def.u(m)})`, xFmt: px, vlines: [{ x: K, label: 'Strike' }, { x: m.F, label: 'Forward' }], zero: true });
  hmReadout(K, Math.min(Math.max(tau0, tmin), D));
});
function hmReadout(S, tau) {
  if (!HM) return; const { m, at } = HM, g = at(S, tau);
  $('hm-read').innerHTML = `<b>Spot ${px(S)}, ${nf(tau, 1)} days left:</b> value ${pips(g.price)} pips · delta ${nf(g.delta, 3)} · cash gamma ${nf(g.gamma * S, 3) && nf(g.gamma * S * 0.01 * 100, 2)}% · vega ${nf(g.vega * 0.01 * m.pipF, 2)} pips/pt · theta ${nf(g.theta * m.pipF, 2)} pips/day · vanna ${nf(g.vanna * 0.01, 4)} · volga ${nf(g.volga * 1e-4 * m.pipF, 3)}`;
}
function drawHeat() {
  if (!HM) return; const cv = $('hm-cv'), wrap = cv.parentElement, W = Math.max(300, wrap.clientWidth), H = 430, dpr = window.devicePixelRatio || 1;
  cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + 'px'; cv.style.height = H + 'px';
  const c = cv.getContext('2d'); c.setTransform(dpr, 0, 0, dpr, 0, 0); c.clearRect(0, 0, W, H);
  const { m, S0, S1, D, tmin, nx, ny, vals, lo, hi, signed, K, vol } = HM, L = 62, R = 74, T = 8, B = 46, pw = W - L - R, ph = H - T - B;
  const panel = rgbOf('--panel'), neg = rgbOf('--c3'), pos = signed ? rgbOf('--c2') : rgbOf('--c1');
  const col = (v) => { if (signed) { const t = Math.max(-1, Math.min(1, v / hi)); return t >= 0 ? mixc(panel, pos, t) : mixc(panel, neg, -t); } const t = Math.max(0, Math.min(1, (v - lo) / (hi - lo || 1))); return mixc(panel, pos, t); };
  const off = document.createElement('canvas'); off.width = nx; off.height = ny; const oc = off.getContext('2d'), im = oc.createImageData(nx, ny);
  for (let k = 0; k < nx * ny; k++) { const [r, g, b] = col(vals[k]); im.data[4 * k] = r; im.data[4 * k + 1] = g; im.data[4 * k + 2] = b; im.data[4 * k + 3] = 255; }
  oc.putImageData(im, 0, 0); c.imageSmoothingEnabled = true; c.drawImage(off, L, T, pw, ph);
  const X = (S) => L + (S - S0) / (S1 - S0) * pw, Y = (tau) => T + (D - tau) / (D - tmin) * ph, muted = getComputedStyle(document.documentElement).getPropertyValue('--muted').trim(), ink = getComputedStyle(document.documentElement).getPropertyValue('--ink').trim();
  c.font = '11px "IBM Plex Mono", monospace'; c.fillStyle = muted; c.strokeStyle = muted; c.lineWidth = 1;
  niceTicks(S0, S1, Math.max(3, Math.floor(pw / 90))).forEach((v) => { c.textAlign = 'center'; c.fillText(px(v), X(v), T + ph + 16); c.beginPath(); c.moveTo(X(v), T + ph); c.lineTo(X(v), T + ph + 4); c.stroke(); });
  niceTicks(tmin, D, 6).forEach((v) => { c.textAlign = 'right'; c.fillText(nf(v, 0), L - 8, Y(v) + 4); c.beginPath(); c.moveTo(L - 4, Y(v)); c.lineTo(L, Y(v)); c.stroke(); });
  c.font = '11.5px "IBM Plex Sans", sans-serif'; c.textAlign = 'center'; c.fillText(`Spot (${m.quote} per ${m.base})`, L + pw / 2, H - 6);
  c.save(); c.translate(13, T + ph / 2); c.rotate(-Math.PI / 2); c.fillText('Days to expiry (d)', 0, 0); c.restore();
  c.setLineDash([5, 4]); c.strokeStyle = ink; c.globalAlpha = 0.75; [[K, 'Strike'], [m.F, 'Forward']].forEach(([v, n], i) => { if (v > S0 && v < S1) { c.beginPath(); c.moveTo(X(v), T); c.lineTo(X(v), T + ph); c.stroke(); c.fillStyle = ink; c.textAlign = 'left'; c.fillText(n, X(v) + 4, T + 12 + i * 12); } });
  c.setLineDash([2, 3]); [1, 2].forEach((z) => [1, -1].forEach((sg) => { c.beginPath(); let first = true; for (let e = 0; e <= D - tmin; e += (D - tmin) / 60) { const S = m.S * Math.exp(sg * z * vol * Math.sqrt(e / 365)), tau = D - e; if (S < S0 || S > S1) continue; if (first) { c.moveTo(X(S), Y(tau)); first = false; } else c.lineTo(X(S), Y(tau)); } c.stroke(); }));
  c.globalAlpha = 1; c.setLineDash([]); c.strokeStyle = muted; c.strokeRect(L, T, pw, ph);
  const bx = W - R + 18, bw = 14; for (let k = 0; k < ph; k++) { const v = hi - (hi - lo) * k / (ph - 1), [r, g, b] = col(v); c.fillStyle = `rgb(${r},${g},${b})`; c.fillRect(bx, T + k, bw, 1.5); }
  c.strokeStyle = muted; c.strokeRect(bx, T, bw, ph); c.fillStyle = muted; c.textAlign = 'left'; c.font = '10.5px "IBM Plex Mono", monospace';
  [[hi, T + 8], [(hi + lo) / 2, T + ph / 2 + 4], [lo, T + ph]].forEach(([v, y]) => c.fillText(autoFmt(v), bx + bw + 4, y));
  c.fillStyle = muted; c.font = '10px "IBM Plex Sans", sans-serif'; c.fillText('clipped', bx, T + ph + 14);
  if (!cv.__bound) {
    cv.__bound = true;
    cv.addEventListener('pointermove', (e) => { const r = cv.getBoundingClientRect(), x = e.clientX - r.left, y = e.clientY - r.top, H_ = HM; if (!H_) return; const w2 = r.width - L - R, h2 = r.height - T - B; if (x < L || x > L + w2 || y < T || y > T + h2) return; hmReadout(H_.S0 + (x - L) / w2 * (H_.S1 - H_.S0), Math.max(H_.tmin, H_.D - (y - T) / h2 * (H_.D - H_.tmin))); });
    if (window.ResizeObserver) new ResizeObserver(() => { if (Math.abs(cv.__w - wrap.clientWidth) > 3) { cv.__w = wrap.clientWidth; drawHeat(); } }).observe(wrap);
    matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => setTimeout(drawHeat, 50));
    new MutationObserver(() => setTimeout(drawHeat, 50)).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  }
  cv.__w = wrap.clientWidth;
}

/* =====================  6. DIGITALS AND TOUCHES  ===================== */
DEF('digital', 'Digitals', () => `
<div class="split">
<div class="card prose"><h3>Concept</h3>
<p>A cash-or-nothing digital call pays a fixed amount if S_T &gt; K. Its flat-vol price is e^(−rd T) N(d₂), the discounted risk-neutral probability. Because a digital is the strike derivative of a call, <b>skew enters at first order</b>:</p>
<pre class="eq">Digital call = −∂C/∂K = e^(−rd T) N(d₂) − ν(K) · ∂σ/∂K</pre>
<p>With a negative risk reversal (put skew), ∂σ/∂K &lt; 0, so the digital call is worth more than the flat-vol figure. Desks hedge a digital with a call spread of finite width, which also bounds the pin risk near expiry: a pure digital has an infinite gamma at the strike.</p>
<p>A one-touch pays if the barrier is touched before expiry. For continuous monitoring the touch probability is the reflection-principle result; a payment at expiry costs e^(−rd T)·P(touch), a payment at the hit costs more. In the zero-rate limit OT + NT = 1 and one-touch ≈ 2 × digital at the same level. Prices here are flat-vol theoretical values; the market adds a vanna–volga overlay.</p></div>
<div class="card"><h3>Inputs</h3><div class="fg">
${sel('d-type', 'Digital', [['C', 'Call (above K)'], ['P', 'Put (below K)']], 'C')}
${fld('d-k', 'Strike K', 1.107, { step: 0.0005 })}
${fld('d-w', 'Call-spread width', 0.5, { step: 0.05, unit: '% spot' })}
${fld('d-h', 'Barrier H (touch)', 1.128, { step: 0.0005 })}
${fld('d-pay', 'Payout', 1, { step: 0.1, unit: 'm domestic' })}
</div></div></div>
<div id="d-tiles" class="tiles"></div>
<div class="cgrid">
${chartBox('d-c1', 'Digital value versus spot', 'Smile-adjusted, % of payout, three remaining lives')}
${chartBox('d-c2', 'Digital delta versus spot', '% of payout per 1% spot move: the pin-risk profile')}
${chartBox('d-c3', 'Call-spread replication', 'Spread price / width converges to the smile digital as width → 0')}
${chartBox('d-c4', 'Touch and no-touch prices versus barrier', 'Flat ATM vol; % of payout')}
</div>
${pyBox(PY.digital)}`, () => {
  const m = G, sm = m.sm, K = val('d-k'), type = $('d-type').value, pay = val('d-pay') * 1e6, df = Math.exp(-m.rd * m.T);
  if (!(K > 0)) return;
  const vK = sm.volK(K), h = K * 1e-4, slope = (sm.volK(K + h) - sm.volK(K - h)) / (2 * h);
  const digCall = (S, T) => { const g = FX.gk('C', S, K, T, m.rd, m.rf, vK), flat = Math.exp(-m.rd * T) * FX.N(g.d2); return { flat, smile: flat - g.vega * slope }; };
  const dig = (S, T, sm_) => { const d = digCall(S, T), c = type === 'C' ? d : { flat: Math.exp(-m.rd * T) - d.flat, smile: Math.exp(-m.rd * T) - d.smile }; return sm_ ? c.smile : c.flat; };
  const w = val('d-w') / 100 * m.S, csPrice = (ww) => { const a = (FX.gk('C', m.S, K - ww / 2, m.T, m.rd, m.rf, sm.volK(K - ww / 2)).price - FX.gk('C', m.S, K + ww / 2, m.T, m.rd, m.rf, sm.volK(K + ww / 2)).price) / ww; return type === 'C' ? a : df - a; };
  const H = val('d-h'), up = H > m.S, volT = m.atm;
  const pT = FX.touchProb(m.S, H, m.T, m.rd, m.rf, volT), ot = df * pT;
  const otHit = FX.barrier({ S: m.S, K: up ? H * 1000 : H / 1000, H, T: m.T, rd: m.rd, rf: m.rf, vol: volT, type: up ? 'C' : 'P', dir: up ? 'up' : 'down', io: 'out', R: 1 });
  const dflat = dig(m.S, m.T, false), dsm = dig(m.S, m.T, true), eps = m.S * 5e-4, dl = (dig(m.S + eps, m.T, true) - dig(m.S - eps, m.T, true)) / (2 * eps);
  tiles('d-tiles', [
    { k: `Digital ${type === 'C' ? 'call' : 'put'}, flat vol`, v: pct(dflat, 2), s: `vol ${pct(vK, 2)} at K · ${money(dflat * pay)} per ${money(pay)} payout` },
    { k: 'Digital, smile-adjusted', v: pct(dsm, 2), s: `Skew term ${sgnf((dsm - dflat) * 100, 2)} pp of payout` },
    { k: 'Call-spread price', v: pct(csPrice(w), 2), s: `Width ${nf(w * m.pipF, 0)} pips` },
    { k: 'Digital delta', v: nf(dl * m.S * 0.01 * 100, 2) + '%', s: 'of payout per +1% spot' },
    { k: `${up ? 'Up' : 'Down'} one-touch (pay at expiry)`, v: pct(ot, 2), s: `P(touch) ${pct(pT, 1)} · discounted` },
    { k: 'One-touch (pay at hit)', v: pct(otHit, 2), s: 'Higher than expiry-paid by the early-payment value' },
    { k: 'No-touch', v: pct(df - ot, 2), s: 'OT + NT = discount factor' },
  ]);
  const sx = lin(m.S * 0.94, m.S * 1.06, 81), Ts = [m.T, m.T / 10, Math.max(m.T / 100, 1 / 365)], nm = (t) => `${nf(t * 365, 1)}d`;
  chart('d-c1', { series: Ts.map((t) => ({ name: nm(t), x: sx, y: sx.map((S) => dig(S, t, true) * 100) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: 'Value (% of payout)', xFmt: px, vlines: [{ x: K, label: 'Strike' }], zero: true });
  chart('d-c2', { series: Ts.map((t) => ({ name: nm(t), x: sx, y: sx.map((S) => (dig(S + eps, t, true) - dig(S - eps, t, true)) / (2 * eps) * S * 0.01 * 100) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: 'Delta (% payout per 1% spot)', xFmt: px, vlines: [{ x: K, label: 'Strike' }], zero: true });
  const ws = Array.from({ length: 40 }, (_, i) => 0.02 * Math.pow(250, i / 39)); // 0.02% .. 5% of spot
  chart('d-c3', { series: [
    { name: 'Call spread', x: ws, y: ws.map((q) => csPrice(q / 100 * m.S) * 100), color: 1 },
    { name: 'Smile digital', x: ws, y: ws.map(() => dsm * 100), color: 2, dash: '5 4' },
    { name: 'Flat-vol digital', x: ws, y: ws.map(() => dflat * 100), color: 3, dash: '2 3' }],
    xLabel: 'Spread width (% of spot)', yLabel: 'Price (% of payout)', xFmt: (v) => nf(v, 2) });
  const hs = [...lin(m.S * 0.9, m.S * 0.995, 30), ...lin(m.S * 1.005, m.S * 1.1, 30)];
  chart('d-c4', { series: [
    { name: 'One-touch (expiry)', x: hs, y: hs.map((x) => df * FX.touchProb(m.S, x, m.T, m.rd, m.rf, volT) * 100), color: 1 },
    { name: 'No-touch', x: hs, y: hs.map((x) => df * (1 - FX.touchProb(m.S, x, m.T, m.rd, m.rf, volT)) * 100), color: 2 }],
    xLabel: `Barrier level (${m.quote} per ${m.base})`, yLabel: 'Price (% of payout)', xFmt: px, vlines: [{ x: m.S, label: 'Spot' }], zero: true });
});

/* =====================  7. DUAL DIGITAL  ===================== */
DEF('dual', 'Dual digital', () => `
<div class="split">
<div class="card prose"><h3>Concept</h3>
<p>A dual digital pays a fixed amount if two conditions hold at expiry, e.g. EUR/USD above K₁ <i>and</i> GBP/USD above K₂. With joint log-normal terminal rates, correlation ρ, and the payout currency equal to the quote currency of both pairs,</p>
<pre class="eq">V = e^(−rd T) · Φ₂( a₁, a₂ ; s₁s₂ρ ),    aᵢ = sᵢ · [ ln(Fᵢ/Kᵢ) − ½σᵢ²T ] / (σᵢ√T),   sᵢ = +1 (above), −1 (below)</pre>
<p>where Φ₂ is the bivariate normal CDF. For same-direction legs, a higher ρ increases V: the product is <b>long correlation</b>. The price is bounded by the Fréchet limits max(p₁+p₂−1, 0) ≤ P ≤ min(p₁, p₂), and equals p₁p₂ at ρ = 0.</p>
<p>The correlation is not directly traded. When the cross is liquid, it is implied by the triangle: for X = S₁/S₂ (here EUR/GBP), σ_X² = σ₁² + σ₂² − 2ρσ₁σ₂, hence ρ = (σ₁² + σ₂² − σ_X²)/(2σ₁σ₂). Pairs with a different quote currency need a quanto adjustment, omitted here. Each leg is priced with a single vol; the skews matter and are the main model risk.</p></div>
<div class="card"><h3>Legs</h3><div class="fg">
${fld('dd-s1', 'Spot 1', 1.0850, { step: 0.0005 })}${fld('dd-k1', 'Strike 1', 1.1000, { step: 0.0005 })}${fld('dd-v1', 'Vol 1', 7.8, { step: 0.1, unit: '%' })}${fld('dd-f1', 'Foreign rate 1', 2.5, { step: 0.05, unit: '%' })}${sel('dd-a1', 'Condition 1', [['1', 'Above'], ['-1', 'Below']], '1')}
${fld('dd-s2', 'Spot 2', 1.2700, { step: 0.0005 })}${fld('dd-k2', 'Strike 2', 1.2900, { step: 0.0005 })}${fld('dd-v2', 'Vol 2', 8.5, { step: 0.1, unit: '%' })}${fld('dd-f2', 'Foreign rate 2', 4.0, { step: 0.05, unit: '%' })}${sel('dd-a2', 'Condition 2', [['1', 'Above'], ['-1', 'Below']], '1')}
${rng_('dd-rho', 'Correlation ρ', 0.65, -0.95, 0.99, 0.01)}
${fld('dd-vx', 'Cross vol (EUR/GBP)', 6.0, { step: 0.1, unit: '%' })}
${fld('dd-pay', 'Payout', 1, { step: 0.1, unit: 'm domestic' })}
</div><p class="note">Expiry and domestic rate come from the market panel. Payout is in the quote currency (USD here).</p></div></div>
<div id="dd-tiles" class="tiles"></div>
<div class="card"><h3>Decomposition</h3><div id="dd-table"></div></div>
<div class="cgrid">
${chartBox('dd-c1', 'Dual digital price versus correlation', 'Fréchet bounds and the independent product')}
${chartBox('dd-c2', 'Joint probability versus strike 2', 'For four correlations; single-leg probability for reference')}
</div>
${pyBox(PY.dual)}`, () => {
  const m = G, rho = val('dd-rho'); $('dd-rho-o').textContent = nf(rho, 2);
  const o = (r, ex = {}) => FX.dualDigital({ S1: val('dd-s1'), S2: val('dd-s2'), K1: val('dd-k1'), K2: val('dd-k2'), s1: +$('dd-a1').value, s2: +$('dd-a2').value, v1: val('dd-v1') / 100, v2: val('dd-v2') / 100, rho: r, T: m.T, rd: m.rd, rf1: val('dd-f1') / 100, rf2: val('dd-f2') / 100, ...ex });
  const r0 = o(rho), pay = val('dd-pay') * 1e6, v1 = val('dd-v1') / 100, v2 = val('dd-v2') / 100, vx = val('dd-vx') / 100, impl = (v1 * v1 + v2 * v2 - vx * vx) / (2 * v1 * v2);
  const dR = (o(Math.min(rho + 0.01, 0.99)).price - o(Math.max(rho - 0.01, -0.95)).price) / (Math.min(rho + 0.01, 0.99) - Math.max(rho - 0.01, -0.95)) * 0.01;
  const bump = (k, f) => { const up_ = o(rho, { [k]: val(k === 'S1' ? 'dd-s1' : 'dd-s2') * 1.005 }).price, dn = o(rho, { [k]: val(k === 'S1' ? 'dd-s1' : 'dd-s2') * 0.995 }).price; return (up_ - dn) / (0.01 * val(k === 'S1' ? 'dd-s1' : 'dd-s2')) * f; };
  tiles('dd-tiles', [
    { k: 'Dual digital price', v: pct(r0.price / r0.df * r0.df, 2), s: `${money(r0.price * pay)} per ${money(pay)} payout; leverage ${nf(1 / r0.price, 1)}×` },
    { k: 'Joint probability (risk-neutral)', v: pct(r0.pj, 2), s: `Marginals ${pct(r0.p1, 1)} and ${pct(r0.p2, 1)}` },
    { k: 'Correlation implied by cross vol', v: nf(impl, 3), s: impl < -1 || impl > 1 ? 'Inconsistent triangle inputs' : `Cross vol ${pct(vx, 2)}`, cls: Math.abs(impl) > 1 ? 'neg' : '' },
    { k: 'Price at implied ρ', v: Math.abs(impl) <= 1 ? pct(o(impl).price, 2) : '–', s: 'Using the triangle correlation' },
    { k: 'ρ sensitivity (per +0.01)', v: sgnf(dR * pay, 0), s: `${m.quote} per ${money(pay)} payout` },
    { k: 'Delta leg 1 (per +1%)', v: sgnf(bump('S1', 0.01) * pay, 0), s: `${m.quote}` },
    { k: 'Delta leg 2 (per +1%)', v: sgnf(bump('S2', 0.01) * pay, 0), s: `${m.quote}` },
  ]);
  $('dd-table').innerHTML = tbl(['Item', 'Price (% payout)', 'Comment'], [
    ['Single digital, leg 1', pct(r0.df * r0.p1, 2), 'Marginal probability discounted'],
    ['Single digital, leg 2', pct(r0.df * r0.p2, 2), 'Marginal probability discounted'],
    ['Independent product (ρ = 0)', pct(r0.indep, 2), 'p₁ · p₂ discounted'],
    ['Dual digital at ρ', pct(r0.price, 2), 'Bivariate normal'],
    ['Lower Fréchet bound', pct(r0.lower, 2), 'Perfect counter-monotonicity'],
    ['Upper Fréchet bound', pct(r0.upper, 2), 'Perfect comonotonicity, min(p₁, p₂)'],
    ['Sum of two digitals', pct(r0.df * (r0.p1 + r0.p2), 2), 'Upper hedge: 1ₐ + 1_b ≥ 1ₐ·1_b'],
  ]);
  const rs = lin(-0.95, 0.99, 60);
  chart('dd-c1', { series: [
    { name: 'Dual digital', x: rs, y: rs.map((r) => o(r).price * 100), color: 1, area: true },
    { name: 'Upper bound', x: rs, y: rs.map(() => r0.upper * 100), color: 2, dash: '5 4' },
    { name: 'Lower bound', x: rs, y: rs.map(() => r0.lower * 100), color: 3, dash: '5 4' },
    { name: 'Independent', x: rs, y: rs.map(() => r0.indep * 100), color: 4, dash: '2 3' }],
    xLabel: 'Correlation ρ (dimensionless)', yLabel: 'Price (% of payout)', xFmt: (v) => nf(v, 2), vlines: [{ x: rho, label: 'ρ' }], zero: true });
  const k2s = lin(val('dd-s2') * 0.94, val('dd-s2') * 1.08, 50);
  chart('dd-c2', { series: [
    ...[-0.5, 0, 0.5, 0.9].map((r, i) => ({ name: `ρ = ${r}`, x: k2s, y: k2s.map((k) => o(r, { K2: k }).pj * 100), color: i + 1 })),
    { name: 'Leg 2 alone', x: k2s, y: k2s.map((k) => o(rho, { K2: k }).p2 * 100), color: 3, dash: '2 3', w: 1.5 }],
    xLabel: 'Strike 2 (quote currency per base 2)', yLabel: 'Joint probability (%)', xFmt: px, vlines: [{ x: val('dd-k2'), label: 'K₂' }] });
});

/* =====================  8. BARRIERS, RKO, ERKO  ===================== */
DEF('barrier', 'Barriers, RKO, ERKO', () => `
<div class="split">
<div class="card prose"><h3>Concept</h3>
<p>A knock-out option is cancelled if spot touches a barrier H before expiry; a knock-in is activated by it. In/out parity holds for the same strike and barrier: KI + KO = vanilla. A <b>regular</b> KO has its barrier out of the money (e.g. down-and-out call, H &lt; K): it is cheap, and its Greeks are well behaved. A <b>reverse</b> KO (RKO) has the barrier in the money (e.g. up-and-out call, H &gt; K): the maximum payout is H − K, so premium falls sharply, but delta, gamma and vega <b>explode</b> as spot approaches H, because the position loses all value precisely where it is worth most.</p>
<p><b>ERKO.</b> The acronym is not standardised across desks; it is commonly expanded as “enhanced”, “extendible” or “exploding” reverse knock-out, usually an RKO with an improved feature such as a rebate paid on knock-out, a better strike, or a strip of expiries. This tab models the core mechanics shared by all variants: an RKO with an optional <b>rebate R paid at the hit</b> (set R &gt; 0 for the enhanced form). Confirm the definition in the term sheet before relying on it.</p>
<p>Barrier prices use the continuous-monitoring Reiner–Rubinstein formulae with the volatility at the strike (flat-vol theoretical value). Smile adds vanna–volga costs that matter for RKOs, and desks price with a barrier shift to reflect discrete fixing and hedging cost, shown in the table below.</p></div>
<div class="card"><h3>Barrier option</h3>
<div class="presets"><button type="button" data-p="rko">RKO call</button><button type="button" data-p="erko">ERKO (RKO + rebate)</button><button type="button" data-p="ko">Regular KO call</button><button type="button" data-p="ki">Knock-in call</button><button type="button" data-p="put">RKO put</button></div>
<div class="fg">
${sel('b-type', 'Type', [['C', 'Call on base'], ['P', 'Put on base']], 'C')}
${sel('b-dir', 'Barrier direction', [['up', 'Up'], ['down', 'Down']], 'up')}
${sel('b-io', 'Knock', [['out', 'Out'], ['in', 'In']], 'out')}
${fld('b-k', 'Strike K', 1.085, { step: 0.0005 })}
${fld('b-h', 'Barrier H', 1.14, { step: 0.0005 })}
${fld('b-r', 'Rebate R', 0, { step: 10, unit: 'pips' })}
</div></div></div>
<div id="b-tiles" class="tiles"></div>
<div class="cgrid">
${chartBox('b-c1', 'Value versus spot', 'Barrier option against vanilla, in pips')}
${chartBox('b-c2', 'Delta versus spot', 'Spot delta (per unit foreign) for three remaining lives')}
${chartBox('b-c3', 'Gamma versus spot', 'Cash gamma, % notional per 1% move')}
${chartBox('b-c4', 'Vega versus spot', 'Pips per vol point; sign changes near an in-the-money barrier')}
</div>
<div class="split"><div class="card"><h3>Barrier shift (pricing buffer)</h3><div id="b-shift"></div></div>
<div class="card"><h3>Static decomposition check</h3><div id="b-repl"></div></div></div>
${pyBox(PY.barrier)}`, () => {
  const m = G, sm = m.sm, type = $('b-type').value, dir = $('b-dir').value, io = $('b-io').value, K = val('b-k'), H = val('b-h'), R = val('b-r') / m.pipF;
  if (!(K > 0 && H > 0)) return;
  const vol = sm.volK(K), base = { K, H, rd: m.rd, rf: m.rf, type, dir, io, R };
  const P = (S, v, T, hh) => FX.barrier({ ...base, S, vol: v, T, H: hh === undefined ? H : hh });
  const breached = dir === 'up' ? m.S >= H : m.S <= H;
  if (breached) { $('b-tiles').innerHTML = `<div class="warn">Spot is already beyond the barrier. ${io === 'out' ? 'A knock-out is dead (pays the rebate).' : 'A knock-in is already active and equals the vanilla.'} Move the barrier to the other side of spot.</div>`; return; }
  const price = P(m.S, vol, m.T), van = FX.gk(type, m.S, K, m.T, m.rd, m.rf, vol).price;
  const e = m.S * 5e-4, d = (P(m.S + e, vol, m.T) - P(m.S - e, vol, m.T)) / (2 * e), gm = (P(m.S + e, vol, m.T) - 2 * price + P(m.S - e, vol, m.T)) / (e * e), vg = (P(m.S, vol + 0.005, m.T) - P(m.S, vol - 0.005, m.T)) / 0.01 * 0.01;
  const th = P(m.S, vol, m.T - 1 / 365) - price, pT = FX.touchProb(m.S, H, m.T, m.rd, m.rf, vol);
  const reverse = (type === 'C' && dir === 'up' && H > K) || (type === 'P' && dir === 'down' && H < K);
  const maxPay = reverse ? Math.abs(H - K) + R : NaN;
  tiles('b-tiles', [
    { k: `${io === 'out' ? 'Knock-out' : 'Knock-in'} premium (pips)`, v: pips(price), s: `${pct(price / m.S, 3)} foreign · ${nf(price / van * 100, 1)}% of vanilla` },
    { k: 'Vanilla premium (pips)', v: pips(van), s: `Vol at strike ${pct(vol, 2)}` },
    { k: 'Probability of touching H', v: pct(pT, 1), s: 'Risk-neutral, continuous monitoring' },
    { k: 'Maximum payoff (pips)', v: isNaN(maxPay) ? 'n/a' : nf(maxPay * m.pipF, 0), s: reverse ? 'Reverse barrier: capped at (H − K) plus rebate' : 'Not a reverse barrier' },
    { k: 'Delta / gamma', v: `${nf(d, 3)}`, s: `Γ cash ${nf(gm * m.S * 0.01 * 100, 1)}% per 1%; vanilla Δ ${nf(FX.gk(type, m.S, K, m.T, m.rd, m.rf, vol).delta, 3)}` },
    { k: 'Vega (pips per vol pt)', v: sgnf(vg * m.pipF, 2), s: `Theta ${sgnf(th * m.pipF, 2)} pips per day`, cls: vg < 0 ? 'neg' : '' },
  ]);
  const lo = dir === 'up' ? m.S * 0.90 : H * 1.0005, hi = dir === 'up' ? H * 0.9995 : m.S * 1.10, sx = lin(Math.min(lo, hi), Math.max(lo, hi), 90);
  chart('b-c1', { series: [
    { name: io === 'out' ? 'Knock-out' : 'Knock-in', x: sx, y: sx.map((S) => P(S, vol, m.T) * m.pipF), color: 1, area: true },
    { name: 'Vanilla', x: sx, y: sx.map((S) => FX.gk(type, S, K, m.T, m.rd, m.rf, vol).price * m.pipF), color: 2, dash: '5 4' }],
    xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: `Value (${m.quote} pips)`, xFmt: px, vlines: [{ x: K, label: 'Strike' }, { x: H, label: 'Barrier' }], zero: true });
  const Ts = [m.T, m.T / 4, m.T / 16], nm = (t) => `${nf(t * 365, 0)}d`;
  const gk_ = (S, T) => { const p0 = P(S, vol, T), ee = S * 5e-4; return { d: (P(S + ee, vol, T) - P(S - ee, vol, T)) / (2 * ee), g: (P(S + ee, vol, T) - 2 * p0 + P(S - ee, vol, T)) / (ee * ee), v: (P(S, vol + 0.005, T) - P(S, vol - 0.005, T)) / 0.01 * 0.01 }; };
  const grids = Ts.map((t) => sx.map((S) => gk_(S, t)));
  const gx = sx.filter((S) => dir === 'up' ? S < H * 0.9985 : S > H * 1.0015), cut = sx.length - gx.length;
  const sel_ = (arr, f) => arr.map((o, i) => (dir === 'up' ? i < sx.length - cut : i >= cut) ? f(o) : NaN);
  chart('b-c2', { series: Ts.map((t, k) => ({ name: nm(t), x: sx, y: sel_(grids[k], (o) => o.d) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: 'Spot delta (per unit foreign)', xFmt: px, vlines: [{ x: K, label: 'Strike' }, { x: H, label: 'Barrier' }], zero: true });
  chart('b-c3', { series: Ts.map((t, k) => ({ name: nm(t), x: sx, y: sx.map((S, i) => (isNaN(sel_(grids[k], (o) => o.g)[i]) ? NaN : grids[k][i].g * S * 0.01 * 100)) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: 'Cash gamma (% notional per 1%)', xFmt: px, vlines: [{ x: K, label: 'Strike' }, { x: H, label: 'Barrier' }], zero: true });
  chart('b-c4', { series: Ts.map((t, k) => ({ name: nm(t), x: sx, y: sel_(grids[k], (o) => o.v * m.pipF) })), xLabel: `Spot (${m.quote} per ${m.base})`, yLabel: `Vega (${m.quote} pips per vol pt)`, xFmt: px, vlines: [{ x: K, label: 'Strike' }, { x: H, label: 'Barrier' }], zero: true });
  const adj = dir === 'up' ? 1 : -1; // positive shift = barrier moved away from spot
  $('b-shift').innerHTML = tbl(['Shift (pips, + = away from spot)', 'Barrier used', 'Premium (pips)', 'Change vs unshifted (pips)'], [-50, -25, 0, 25, 50, 100].map((s) => { const hh = H + adj * s / m.pipF, pr = (dir === 'up' ? m.S < hh : m.S > hh) ? P(m.S, vol, m.T, hh) : NaN; return [sgnf(s, 0), px(hh), pips(pr), sgnf((pr - price) * m.pipF, 1)]; })) + '<p class="note">A barrier further from spot makes a knock-out more likely to survive and raises its value. A desk that sells a reverse knock-out prices with the shift that raises premium, to pay for discrete hedging and gap risk near the barrier.</p>';
  if (type === 'C' && dir === 'up' && io === 'out' && K < H && !R) {
    const nt = Math.exp(-m.rd * m.T) * (1 - FX.touchProb(m.S, H, m.T, m.rd, m.rf, vol)), uo = (k) => FX.barrier({ S: m.S, K: k, H, T: m.T, rd: m.rd, rf: m.rf, vol, type: 'P', dir: 'up', io: 'out' });
    const rep = (H - K) * nt - uo(H) + uo(K);
    $('b-repl').innerHTML = tbl(['Component', 'Pips'], [['(H − K) × no-touch(H)', pips((H - K) * nt)], ['− up-and-out put (K = H, barrier H)', pips(-uo(H))], ['+ up-and-out put (strike K, barrier H)', pips(uo(K))], ['Sum', pips(rep)], ['Up-and-out call, closed form', pips(price)]]) + '<p class="note">Identity: on no-touch paths (S_T &lt; H), (S_T − K)⁺ = (H − K) − (H − S_T) + (K − S_T)⁺. The RKO is therefore a no-touch plus knock-out puts, which is how desks decompose and statically hedge it.</p>';
  } else $('b-repl').innerHTML = '<p class="note">Shown for an up-and-out call with K &lt; H and no rebate (select the “RKO call” preset).</p>';
});

/* =====================  9. TARF  ===================== */
let TARF_CACHE = { key: '', W: null };
DEF('tarf', 'TARF', () => `
<div class="split">
<div class="card prose"><h3>Concept</h3>
<p>A Target Redemption Forward is a strip of forward contracts at a single strike K. On each fixing date i the client (here, a buyer of the base currency) receives g = S_i − K per unit if positive and pays L·(K − S_i) if negative, where L is the <b>leverage</b> (typically 2). Cumulative gains are tracked; once they reach the <b>target</b>, the structure terminates and all later fixings are cancelled. The strike is set well in the client's favour relative to the forward, and the leverage on losses finances this at zero premium.</p>
<p>In option terms the client is long a strip of calls at K, short a strip of L puts at K, and short a path-dependent knock-out on the accumulated gain. The client is therefore <b>short volatility and short a left tail</b>, while the bank hedges the early termination by being long a barrier-like exposure whose delta and vega change with the realised path. Termination variants: <i>Full</i> pays the fixing that reaches the target in full; <i>Pro-rata</i> pays only the part of that gain needed to reach the target; <i>No target</i> is the plain leveraged strip.</p>
<p>Valuation uses Monte Carlo (flat ATM vol, drift rd − rf, antithetic paths, common random numbers for bumped quantities). Smile and stochastic vol shift the zero-cost strike materially; production models use local-stochastic vol. All outputs are simulated.</p></div>
<div class="card"><h3>Structure</h3><div class="fg">
${sel('t-side', 'Client', [['1', 'Buys base at K'], ['-1', 'Sells base at K']], '1')}
${fld('t-k', 'Strike K', 1.047, { step: 0.0005 })}
${fld('t-lev', 'Leverage on losses', 2, { step: 0.5, min: 1 })}
${fld('t-target', 'Target (cumulative gain)', 500, { step: 25, unit: 'pips' })}
${fld('t-n', 'Fixings', 12, { step: 1, min: 2, max: 52 })}
${fld('t-ten', 'Tenor', 12, { step: 1, min: 1, max: 60, unit: 'months' })}
${sel('t-mode', 'Termination', [['full', 'Full last fixing'], ['cap', 'Pro-rata last fixing'], ['none', 'No target (plain strip)']], 'full')}
${sel('t-paths', 'Paths', [['2000', '2,000'], ['4000', '4,000'], ['10000', '10,000']], '4000')}
${fld('t-seed', 'Seed', 11, { step: 1 })}
${rng_('t-path', 'Scenario: spot at last fixing', 0, -15, 15, 0.5, '%')}
</div><div class="presets"><button type="button" id="t-zc">Set strike to zero-cost</button></div></div></div>
<div id="t-tiles" class="tiles"></div>
<div class="cgrid">
${chartBox('t-c1', 'Payoff of one fixing', 'Client P&L per fixing, pips of price per unit notional')}
${chartBox('t-c2', 'Total cash P&L distribution', 'Undiscounted, per path, domestic currency (simulated)')}
${chartBox('t-c3', 'Number of fixings completed', 'Share of paths by termination date (simulated)')}
${chartBox('t-c4', 'PV versus strike', 'Zero-cost strike is where the curve crosses zero')}
${chartBox('t-c5', 'PV versus spot', 'Client PV, domestic currency, for the full structure')}
${chartBox('t-c6', 'Delta versus spot', 'Foreign units of delta of the client position (positive = client long base)')}
</div>
<div class="card"><h3>Scenario explorer (deterministic path)</h3><div id="t-scen"></div></div>
${pyBox(PY.tarf)}`, () => {
  const m = G, side = +$('t-side').value, K = val('t-k'), lev = val('t-lev'), target = val('t-target') / m.pipF, n = clamp(Math.round(val('t-n')), 2, 52), ten = val('t-ten') / 12, mode = $('t-mode').value, paths = +$('t-paths').value, seed = val('t-seed') | 0, Nfx = m.N;
  if (!(K > 0)) return;
  const times = Array.from({ length: n }, (_, i) => (i + 1) / n * ten), key = [paths, n, ten, seed].join('|');
  if (TARF_CACHE.key !== key) TARF_CACHE = { key, W: FX.brownianGrid(paths, times, seed) };
  const W = TARF_CACHE.W, vol = m.atm;
  const pvFn = (S0, k, v) => FX.tarf({ S0, K: k, lev, target, times, rd: m.rd, rf: m.rf, vol: v === undefined ? vol : v, mode, side, W });
  const r = pvFn(m.S, K), plain = times.reduce((a, t) => a + side * (m.S * Math.exp(-m.rf * t) - K * Math.exp(-m.rd * t)), 0);
  const sdPV = Math.sqrt(r.pvArr.reduce((a, v) => a + (v - r.pv) ** 2, 0) / (paths - 1)) / Math.sqrt(paths);
  const zc = FX.bisect((k) => pvFn(m.S, k).pv, m.S * 0.5, m.S * 1.5, 40);
  const hS = m.S * 0.005, dlt = (pvFn(m.S + hS, K).pv - pvFn(m.S - hS, K).pv) / (2 * hS), vg = (pvFn(m.S, K, vol + 0.005).pv - pvFn(m.S, K, vol - 0.005).pv) / 0.01 * 0.01;
  const koP = r.ko.reduce((a, b) => a + b, 0) / paths, avgN = r.nfix.reduce((a, b) => a + b, 0) / paths, fwd = (t) => m.S * Math.exp((m.rd - m.rf) * t);
  $('t-zc').onclick = () => { if (zc) { $('t-k').value = +zc.toFixed(m.dp); $('t-k').dispatchEvent(new Event('input', { bubbles: true })); } };
  tiles('t-tiles', [
    { k: 'Client PV (domestic)', v: sgnf(r.pv * Nfx, 0), cls: r.pv >= 0 ? 'pos' : 'neg', s: `${m.quote}; ± ${money(sdPV * Nfx)} (1 s.e.) · ${nf(r.pv * m.pipF, 0)} pips per fixing` },
    { k: 'Zero-cost strike', v: zc ? px(zc) : 'none', s: zc ? `${nf((zc / fwd(ten) - 1) * 100, 2)}% vs final forward ${px(fwd(ten))}` : 'No sign change in range' },
    { k: 'Probability of early termination', v: pct(koP, 1), s: `Average ${nf(avgN, 1)} of ${n} fixings completed` },
    { k: 'Plain forward strip PV', v: sgnf(plain * Nfx, 0), s: `${m.quote}; same strike, no leverage, no target` },
    { k: 'Delta (client, foreign units)', v: sgnf(dlt * Nfx, 0), s: `${m.base}; ${nf(dlt, 3)} per unit fixing notional` },
    { k: 'Vega (1 vol pt)', v: sgnf(vg * Nfx, 0), s: `${m.quote}; ${vg < 0 ? 'client short vol' : 'client long vol'}`, cls: vg < 0 ? 'neg' : 'pos' },
    { k: 'Maximum client profit', v: mode === 'cap' ? `${nf(target * m.pipF, 0)} pips` : mode === 'none' ? 'Unbounded' : `≥ ${nf(target * m.pipF, 0)} pips`, s: 'Per unit notional; full mode may overshoot the target by one fixing' },
  ]);
  const sx = lin(m.S * 0.88, m.S * 1.12, 60);
  chart('t-c1', { series: [{ name: 'Client P&L per fixing', x: sx, y: sx.map((S) => { const g = side * (S - K); return (g > 0 ? g : lev * g) * m.pipF; }), color: 1, area: true }], xLabel: `Spot at fixing (${m.quote} per ${m.base})`, yLabel: 'P&L (pips per unit)', xFmt: px, vlines: [{ x: K, label: 'Strike' }, { x: m.S, label: 'Spot' }], zero: true, legend: false });
  const tot = Array.from(r.totArr).map((v) => v * Nfx), mu = tot.reduce((a, b) => a + b, 0) / tot.length;
  const sorted = tot.slice().sort((a, b) => a - b), lo = sorted[Math.floor(0.005 * tot.length)], hi = sorted[Math.floor(0.995 * tot.length)];
  const hg = histogram(tot, 40, lo, hi);
  chart('t-c2', { series: [{ name: 'Paths (%)', x: hg.x, y: hg.y, bars: true, bw: hg.bw, cols: hg.x.map((x) => (x >= 0 ? 'var(--good)' : 'var(--bad)')) }], xLabel: `Total cash P&L (${m.quote})`, yLabel: 'Share of paths (%)', xFmt: (v) => nf(v / 1e6, 2) + 'm', legend: false, vlines: [{ x: mu, label: 'Mean' }] });
  const cnt = new Array(n).fill(0); r.nfix.forEach((c) => { cnt[c - 1]++; });
  chart('t-c3', { series: [{ name: 'Paths (%)', x: cnt.map((_, i) => i + 1), y: cnt.map((c) => c / paths * 100), bars: true, bw: 0.8, color: 3 }], xLabel: 'Fixings completed', yLabel: 'Share of paths (%)', xFmt: (v) => nf(v, 0), legend: false });
  const ks = lin(m.S * 0.9, m.S * 1.08, 24);
  chart('t-c4', { series: [{ name: 'Client PV', x: ks, y: ks.map((k) => pvFn(m.S, k).pv * Nfx), color: 1 }], xLabel: `Strike (${m.quote} per ${m.base})`, yLabel: `PV (${m.quote})`, yFmt: (v) => nf(v / 1e6, 2) + 'm', xFmt: px, vlines: [{ x: K, label: 'Strike' }], zero: true, legend: false });
  const ss = lin(m.S * 0.9, m.S * 1.1, 17), pvs = ss.map((s) => pvFn(s, K).pv * Nfx);
  chart('t-c5', { series: [{ name: 'Client PV', x: ss, y: pvs, color: 1, area: true }], xLabel: `Spot today (${m.quote} per ${m.base})`, yLabel: `PV (${m.quote})`, yFmt: (v) => nf(v / 1e6, 2) + 'm', xFmt: px, vlines: [{ x: K, label: 'Strike' }], zero: true, legend: false });
  const dls = ss.map((s) => { const h = s * 0.005; return (pvFn(s + h, K).pv - pvFn(s - h, K).pv) / (2 * h) * Nfx; });
  chart('t-c6', { series: [{ name: 'Client delta', x: ss, y: dls, color: 2 }], xLabel: `Spot today (${m.quote} per ${m.base})`, yLabel: `Delta (${m.base})`, yFmt: (v) => nf(v / 1e6, 1) + 'm', xFmt: px, vlines: [{ x: K, label: 'Strike' }], zero: true, legend: false });
  const move = val('t-path') / 100; $('t-path-o').textContent = nf(val('t-path'), 1) + '%';
  let cum = 0, alive = true, rows = [], cash = 0;
  for (let i = 0; i < n; i++) {
    const S = m.S * Math.exp(Math.log(1 + move) * times[i] / ten), g = side * (S - K); let cf = 0, st = 'Terminated';
    if (alive) { if (g > 0) { cf = g; cum += g; if (mode !== 'none' && cum >= target) { if (mode === 'cap') cf = g - (cum - target); alive = false; st = 'Target reached: terminates'; } else st = 'Gain'; } else { cf = lev * g; st = 'Loss (leveraged)'; } cash += cf; }
    rows.push([i + 1, nf(times[i] * 12, 1), px(S), alive || st.startsWith('Target') || st === 'Gain' || st.startsWith('Loss') ? nf(cf * m.pipF, 0) : '0', nf(Math.min(cum, 1e9) * m.pipF, 0), st]);
  }
  $('t-scen').innerHTML = `<p class="note">Spot moves along a constant-growth path to ${px(m.S * (1 + move))} at the last fixing (slider above). Cash flows are per unit notional, in pips, undiscounted. Total: <b>${sgnf(cash * m.pipF, 0)} pips</b> (${sgnf(cash * Nfx, 0)} ${m.quote}).</p>` + tbl(['#', 'Month', 'Spot', 'Cash flow (pips)', 'Cumulative gain (pips)', 'Status'], rows);
});

/* =====================  SHELL  ===================== */
function buildShell() {
  const main = $('main'), nav = $('tabs');
  nav.innerHTML = MODS.map((m) => `<button type="button" role="tab" id="nav-${m.id}" data-tab="${m.id}">${m.label}</button>`).join('');
  MODS.forEach((m) => { const sct = document.createElement('section'); sct.id = 'tab-' + m.id; sct.className = 'tab'; sct.setAttribute('role', 'tabpanel'); sct.innerHTML = m.html(); main.appendChild(sct); });
  document.querySelectorAll('pre code').forEach(() => {});
}
function showTab(id) {
  if (!MODS.find((m) => m.id === id)) id = 'primer';
  ACTIVE = id;
  MODS.forEach((m) => { $('tab-' + m.id).hidden = m.id !== id; const b = $('nav-' + m.id); b.setAttribute('aria-selected', m.id === id); b.classList.toggle('on', m.id === id); });
  renderActive();
}
let pending = false;
function schedule() { if (pending) return; pending = true; requestAnimationFrame(() => { pending = false; renderActive(); }); }
function renderActive() {
  document.querySelectorAll('input[type=range]').forEach((r) => { const o = $(r.id + '-o'); if (o) o.textContent = r.value + (r.dataset.unit || ''); });
  const sct = $('tab-' + ACTIVE); sct.querySelectorAll('.err').forEach((e) => e.remove());
  try {
    G = readMarket(); marketReadout(G);
    if (![G.S, G.rd, G.rf, G.atm, G.T].every(isFinite) || G.S <= 0 || G.atm <= 0) { $('g-warn').textContent = 'Enter a positive spot, volatility and expiry.'; return; }
    $('g-warn').textContent = '';
    MODS.find((m) => m.id === ACTIVE).render();
  } catch (e) { console.error(e); sct.insertAdjacentHTML('afterbegin', `<div class="warn err">This view could not be computed for the current inputs (${esc(e.message)}). Change an input and it will recalculate.</div>`); }
}
function init() {
  buildShell();
  applyPreset('EURUSD');
  $('tabs').addEventListener('click', (e) => { const b = e.target.closest('button[data-tab]'); if (b) { location.hash = b.dataset.tab; } });
  addEventListener('hashchange', () => showTab(location.hash.slice(1)));
  $('g-pair').addEventListener('change', () => { applyPreset($('g-pair').value); schedule(); });
  document.addEventListener('input', (e) => { if (e.target.matches('input,select')) schedule(); });
  document.addEventListener('click', (e) => {
    const c = e.target.closest('.copy'); if (c) { const t = c.parentElement.querySelector('code').textContent; try { navigator.clipboard.writeText(t).then(() => { c.textContent = 'Copied'; setTimeout(() => (c.textContent = 'Copy'), 1500); }, () => { c.textContent = 'Select and copy'; }); } catch (err) { c.textContent = 'Select and copy'; } }
    const p = e.target.closest('button[data-p]'); if (p) {
      const S = val('g-spot'), k = (f) => +(S * f).toFixed(G.dp), set = (o) => Object.entries(o).forEach(([i, v]) => { $(i).value = v; });
      const P = { rko: { 'b-type': 'C', 'b-dir': 'up', 'b-io': 'out', 'b-k': k(1.0), 'b-h': k(1.05), 'b-r': 0 }, erko: { 'b-type': 'C', 'b-dir': 'up', 'b-io': 'out', 'b-k': k(0.99), 'b-h': k(1.05), 'b-r': 100 }, ko: { 'b-type': 'C', 'b-dir': 'down', 'b-io': 'out', 'b-k': k(1.0), 'b-h': k(0.95), 'b-r': 0 }, ki: { 'b-type': 'C', 'b-dir': 'down', 'b-io': 'in', 'b-k': k(1.0), 'b-h': k(0.95), 'b-r': 0 }, put: { 'b-type': 'P', 'b-dir': 'down', 'b-io': 'out', 'b-k': k(1.0), 'b-h': k(0.95), 'b-r': 0 } };
      set(P[p.dataset.p]); schedule();
    }
  });
  showTab(location.hash.slice(1) || 'primer');
}
init();
