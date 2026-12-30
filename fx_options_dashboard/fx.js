/* FX option mathematics. Domestic = quote currency (rd), foreign = base currency (rf).
   Prices are in domestic currency per 1 unit of foreign notional unless stated. */
(function (root) {
  'use strict';
  const SQ2PI = Math.sqrt(2 * Math.PI);
  const pdf = (x) => Math.exp(-0.5 * x * x) / SQ2PI;

  // Standard normal CDF (W. J. Cody / West 2005 double-precision implementation)
  function N(x) {
    const a = Math.abs(x);
    let c;
    if (a > 37) c = 0;
    else {
      const e = Math.exp(-a * a / 2);
      if (a < 7.07106781186547) {
        let b = 0.0352624965998911 * a + 0.700383064443688;
        b = b * a + 6.37396220353165; b = b * a + 33.912866078383;
        b = b * a + 112.079291497871; b = b * a + 221.213596169931;
        b = b * a + 220.206867912376; c = e * b;
        b = 0.0883883476483184 * a + 1.75566716318264;
        b = b * a + 16.064177579207; b = b * a + 86.7807322029461;
        b = b * a + 296.564248779674; b = b * a + 637.333633378831;
        b = b * a + 793.826512519948; b = b * a + 440.413735824752;
        c = c / b;
      } else {
        let b = a + 0.65; b = a + 4 / b; b = a + 3 / b; b = a + 2 / b; b = a + 1 / b;
        c = e / b / 2.506628274631;
      }
    }
    return x > 0 ? 1 - c : c;
  }

  // Inverse normal CDF (Acklam) with one Halley refinement step
  function Ninv(p) {
    if (p <= 0) return -Infinity; if (p >= 1) return Infinity;
    const a = [-3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02, 1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00];
    const b = [-5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02, 6.680131188771972e+01, -1.328068155288572e+01];
    const c = [-7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00, -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00];
    const d = [7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00, 3.754408661907416e+00];
    const pl = 0.02425; let x;
    if (p < pl) { const q = Math.sqrt(-2 * Math.log(p)); x = (((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    else if (p <= 1 - pl) { const q = p - 0.5, r = q * q; x = (((((a[0] * r + a[1]) * r + a[2]) * r + a[3]) * r + a[4]) * r + a[5]) * q / (((((b[0] * r + b[1]) * r + b[2]) * r + b[3]) * r + b[4]) * r + 1); }
    else { const q = Math.sqrt(-2 * Math.log(1 - p)); x = -(((((c[0] * q + c[1]) * q + c[2]) * q + c[3]) * q + c[4]) * q + c[5]) / ((((d[0] * q + d[1]) * q + d[2]) * q + d[3]) * q + 1); }
    const e = N(x) - p, u = e * SQ2PI * Math.exp(x * x / 2);
    return x - u / (1 + x * u / 2);
  }

  // Garman-Kohlhagen vanilla with full Greek set. type 'C' | 'P'
  function gk(type, S, K, T, rd, rf, vol) {
    const phi = type === 'C' ? 1 : -1;
    T = Math.max(T, 1e-8); vol = Math.max(vol, 1e-6);
    const sT = vol * Math.sqrt(T), F = S * Math.exp((rd - rf) * T);
    const d1 = (Math.log(S / K) + (rd - rf + 0.5 * vol * vol) * T) / sT, d2 = d1 - sT;
    const dfd = Math.exp(-rd * T), dff = Math.exp(-rf * T);
    const price = phi * (S * dff * N(phi * d1) - K * dfd * N(phi * d2));
    const delta = phi * dff * N(phi * d1);
    const deltaF = phi * N(phi * d1);
    const deltaPA = phi * dff * (K / F) * N(phi * d2);
    const gamma = dff * pdf(d1) / (S * sT);
    const vega = S * dff * pdf(d1) * Math.sqrt(T);
    const thetaY = -S * dff * pdf(d1) * vol / (2 * Math.sqrt(T)) - phi * (-rf * S * dff * N(phi * d1) + rd * K * dfd * N(phi * d2));
    const rhoD = phi * K * T * dfd * N(phi * d2);
    const rhoF = -phi * S * T * dff * N(phi * d1);
    const vanna = -dff * pdf(d1) * d2 / vol;
    const volga = vega * d1 * d2 / vol;
    return { price, delta, deltaF, deltaPA, gamma, vega, theta: thetaY / 365, rhoD, rhoF, vanna, volga, d1, d2, F };
  }

  // Smile in forward-delta space: sigma(x) = atm - 2 RR (x-.5) + 16 BF (x-.5)^2, x = forward call delta
  function makeSmile(p) {
    const { atm, rr, bf, S, T, rd, rf } = p;
    const F = S * Math.exp((rd - rf) * T), sq = Math.sqrt(T);
    const sig = (x) => Math.max(atm - 2 * rr * (x - 0.5) + 16 * bf * (x - 0.5) * (x - 0.5), 0.2 * atm);
    const volK = (K) => {
      let s = atm;
      for (let i = 0; i < 80; i++) {
        const d1 = (Math.log(F / K) + 0.5 * s * s * T) / (s * sq);
        const x = Math.min(0.98, Math.max(0.02, N(d1)));
        const sn = sig(x);
        if (Math.abs(sn - s) < 1e-11) { s = sn; break; }
        s = 0.5 * s + 0.5 * sn;
      }
      return s;
    };
    return { volK, F, sig, atmStrikeDNS: F * Math.exp(0.5 * atm * atm * T), p };
  }

  function bisect(f, lo, hi, it) {
    let flo = f(lo), fhi = f(hi);
    if (!isFinite(flo) || !isFinite(fhi) || flo * fhi > 0) return null;
    for (let i = 0; i < (it || 90); i++) {
      const mid = 0.5 * (lo + hi), fm = f(mid);
      if (flo * fm <= 0) { hi = mid; fhi = fm; } else { lo = mid; flo = fm; }
    }
    return 0.5 * (lo + hi);
  }

  // delta convention: 'spot' | 'fwd' | 'pa' (premium-adjusted spot). deltaAbs in (0,1)
  function strikeFromDelta(type, deltaAbs, conv, smile, S, T, rd, rf) {
    const F = S * Math.exp((rd - rf) * T);
    const sgn = type === 'C' ? 1 : -1;
    const f = (K) => {
      const g = gk(type, S, K, T, rd, rf, smile.volK(K));
      const d = conv === 'fwd' ? g.deltaF : conv === 'pa' ? g.deltaPA : g.delta;
      return d - sgn * deltaAbs;
    };
    return type === 'C' ? bisect(f, F * 0.999, F * 4) : bisect(f, F / 4, F * 1.001);
  }

  // Reiner-Rubinstein / Haug continuous barrier. dir 'up'|'down', io 'in'|'out'. Rebate R: out -> paid at hit, in -> paid at expiry.
  function barrier(o) {
    const { S, K, H, T, rd, rf, vol, type, dir, io } = o; const R = o.R || 0;
    const phi = type === 'C' ? 1 : -1, eta = dir === 'down' ? 1 : -1;
    const breached = dir === 'down' ? S <= H : S >= H;
    if (breached) return io === 'out' ? R : gk(type, S, K, T, rd, rf, vol).price;
    const t = Math.max(T, 1e-8), b = rd - rf, r = rd, v2 = vol * vol, sT = vol * Math.sqrt(t);
    const mu = (b - 0.5 * v2) / v2, lam = Math.sqrt(mu * mu + 2 * r / v2);
    const x1 = Math.log(S / K) / sT + (1 + mu) * sT, x2 = Math.log(S / H) / sT + (1 + mu) * sT;
    const y1 = Math.log(H * H / (S * K)) / sT + (1 + mu) * sT, y2 = Math.log(H / S) / sT + (1 + mu) * sT;
    const z = Math.log(H / S) / sT + lam * sT;
    const cf = S * Math.exp((b - r) * t), kd = K * Math.exp(-r * t), hs = H / S;
    const A = phi * cf * N(phi * x1) - phi * kd * N(phi * x1 - phi * sT);
    const B = phi * cf * N(phi * x2) - phi * kd * N(phi * x2 - phi * sT);
    const C = phi * cf * Math.pow(hs, 2 * (mu + 1)) * N(eta * y1) - phi * kd * Math.pow(hs, 2 * mu) * N(eta * y1 - eta * sT);
    const D = phi * cf * Math.pow(hs, 2 * (mu + 1)) * N(eta * y2) - phi * kd * Math.pow(hs, 2 * mu) * N(eta * y2 - eta * sT);
    const E = R * Math.exp(-r * t) * (N(eta * x2 - eta * sT) - Math.pow(hs, 2 * mu) * N(eta * y2 - eta * sT));
    const Fh = R * (Math.pow(hs, mu + lam) * N(eta * z) + Math.pow(hs, mu - lam) * N(eta * z - 2 * eta * lam * sT));
    const kAbove = K > H;
    let v;
    if (io === 'in') {
      if (type === 'C' && dir === 'down') v = kAbove ? C + E : A - B + D + E;
      else if (type === 'C' && dir === 'up') v = kAbove ? A + E : B - C + D + E;
      else if (type === 'P' && dir === 'down') v = kAbove ? B - C + D + E : A + E;
      else v = kAbove ? A - B + D + E : C + E;
    } else {
      if (type === 'C' && dir === 'down') v = kAbove ? A - C + Fh : B - D + Fh;
      else if (type === 'C' && dir === 'up') v = kAbove ? Fh : A - B + C - D + Fh;
      else if (type === 'P' && dir === 'down') v = kAbove ? A - B + C - D + Fh : Fh;
      else v = kAbove ? B - D + Fh : A - C + Fh;
    }
    return v;
  }

  // Touch probabilities under the domestic risk-neutral measure. dir 'up'|'down'
  function touchProb(S, H, T, rd, rf, vol) {
    const m = rd - rf - 0.5 * vol * vol, sT = vol * Math.sqrt(T), v2 = vol * vol;
    if (H > S) { const a = Math.log(H / S); return N((-a + m * T) / sT) + Math.exp(2 * m * a / v2) * N((-a - m * T) / sT); }
    const a = Math.log(S / H); return N((-a - m * T) / sT) + Math.exp(-2 * m * a / v2) * N((-a + m * T) / sT);
  }

  // Bivariate normal CDF P(X<h, Y<k; rho) via Plackett identity with sin-substitution (smooth integrand)
  function bvn(h, k, rho) {
    rho = Math.max(-0.99999, Math.min(0.99999, rho));
    const th = Math.asin(rho), n = 400, hh = th / n; let s = 0;
    for (let i = 0; i <= n; i++) {
      const t = i * hh, c2 = Math.cos(t) * Math.cos(t), sn = Math.sin(t);
      const f = Math.exp(-(h * h + k * k - 2 * h * k * sn) / (2 * c2));
      s += ((i === 0 || i === n) ? 1 : (i % 2 ? 4 : 2)) * f;
    }
    return N(h) * N(k) + (s * hh / 3) / (2 * Math.PI);
  }

  // Dual digital: pays 1 (domestic) if (S1_T above/below K1) and (S2_T above/below K2). s1,s2 = +1 above, -1 below
  function dualDigital(o) {
    const { S1, S2, K1, K2, s1, s2, v1, v2, rho, T, rd, rf1, rf2 } = o;
    const d2 = (S, K, rf, v) => (Math.log(S * Math.exp((rd - rf) * T) / K) - 0.5 * v * v * T) / (v * Math.sqrt(T));
    const a1 = s1 * d2(S1, K1, rf1, v1), a2 = s2 * d2(S2, K2, rf2, v2);
    const p1 = N(a1), p2 = N(a2), pj = bvn(a1, a2, s1 * s2 * rho), df = Math.exp(-rd * T);
    return { price: df * pj, p1, p2, pj, lower: df * Math.max(p1 + p2 - 1, 0), upper: df * Math.min(p1, p2), indep: df * p1 * p2, df };
  }

  // Seeded RNG and normals
  function rng(seed) { let a = seed >>> 0; return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; }; }
  function normals(rand) { let spare = null; return () => { if (spare !== null) { const s = spare; spare = null; return s; } let u = 0, v = 0; while (u === 0) u = rand(); v = rand(); const r = Math.sqrt(-2 * Math.log(u)); spare = r * Math.sin(2 * Math.PI * v); return r * Math.cos(2 * Math.PI * v); }; }

  // Brownian values W[path][i] at fixing times t_i (antithetic pairs)
  function brownianGrid(nPaths, times, seed) {
    const g = normals(rng(seed)), W = [];
    for (let p = 0; p < nPaths; p += 2) {
      const a = new Float64Array(times.length), b = new Float64Array(times.length); let w = 0, prev = 0;
      for (let i = 0; i < times.length; i++) { const z = g() * Math.sqrt(times[i] - prev); w += z; prev = times[i]; a[i] = w; }
      let w2 = 0; prev = 0; // antithetic: negate increments
      for (let i = 0; i < times.length; i++) { w2 = -a[i]; b[i] = w2; }
      W.push(a); if (p + 1 < nPaths) W.push(b);
    }
    return W;
  }

  // TARF. o: S0,K,lev,target,notional(per fixing),times[],rd,rf,vol,mode('full'|'cap'|'none'),side(+1 buy foreign / -1 sell foreign), W
  function tarf(o) {
    const { S0, K, lev, target, times, rd, rf, vol, mode, side, W } = o; const m = times.length;
    const drift = rd - rf - 0.5 * vol * vol, df = times.map((t) => Math.exp(-rd * t));
    const pv = new Float64Array(W.length), tot = new Float64Array(W.length), nfix = new Int32Array(W.length), ko = new Uint8Array(W.length);
    let sumPV = 0;
    for (let p = 0; p < W.length; p++) {
      let cum = 0, v = 0, t = 0, n = 0, hit = 0;
      for (let i = 0; i < m; i++) {
        const S = S0 * Math.exp(drift * times[i] + vol * W[p][i]);
        const g = side * (S - K); let cf;
        if (g > 0) {
          cf = g; cum += g;
          if (mode !== 'none' && cum >= target) { if (mode === 'cap') cf = g - (cum - target); hit = 1; }
        } else cf = lev * g;
        v += cf * df[i]; t += cf; n++;
        if (hit) break;
      }
      pv[p] = v; tot[p] = t; nfix[p] = n; ko[p] = hit; sumPV += v;
    }
    return { pv: sumPV / W.length, pvArr: pv, totArr: tot, nfix, ko };
  }

  root.FX = { N, Ninv, pdf, gk, makeSmile, strikeFromDelta, bisect, barrier, touchProb, bvn, dualDigital, rng, normals, brownianGrid, tarf };
  if (typeof module !== 'undefined') module.exports = root.FX;
})(typeof window !== 'undefined' ? window : globalThis);
