/*
 * core.js — math for the DDPM / DDIM toy-diffusion visualizer.
 *
 * Everything here is UI-free so it can be unit-tested outside a browser
 * (see tests/test_core.js, runnable with JavaScriptCore or Node).
 *
 * Conventions
 *   - Continuous time tau in [0, 1]; tau = 0 is clean data, tau = 1 is (almost) pure noise.
 *   - Forward process: x_tau = a(tau) x0 + b(tau) eps,  a^2 + b^2 = 1  (variance preserving).
 *   - a(tau)^2 = alphaBar(tau) = exp(-(betaMin tau + 0.5 (betaMax - betaMin) tau^2)),
 *     the continuous limit of the linear DDPM schedule (Ho et al. 2020; Song et al. 2021).
 *     On the grid tau_i = i / 1000 this gives beta_i ~= 1e-4 ... 2e-2, i.e. the original DDPM schedule.
 */
(function (root) {
  'use strict';
  const DV = root.DV || (root.DV = {});

  /* ------------------------------------------------------------------ RNG */

  function mulberry32(seed) {
    let a = seed >>> 0;
    return function () {
      a = (a + 0x6d2b79f5) | 0;
      let t = Math.imul(a ^ (a >>> 15), 1 | a);
      t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
      return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
    };
  }

  /** Seeded RNG with uniform and standard-normal draws (Box–Muller). */
  class RNG {
    constructor(seed) {
      this.u = mulberry32(seed);
      this.spare = null;
    }
    uniform() {
      return this.u();
    }
    normal() {
      if (this.spare !== null) {
        const s = this.spare;
        this.spare = null;
        return s;
      }
      let u1;
      do u1 = this.u(); while (u1 <= 1e-300);
      const u2 = this.u();
      const r = Math.sqrt(-2 * Math.log(u1));
      this.spare = r * Math.sin(2 * Math.PI * u2);
      return r * Math.cos(2 * Math.PI * u2);
    }
  }

  /** Combine several numbers into one 32-bit seed (FNV-1a style). */
  function hashSeed() {
    let h = 2166136261 >>> 0;
    for (let i = 0; i < arguments.length; i++) {
      const v = Math.round(Number(arguments[i]) * 1000) | 0;
      for (let k = 0; k < 4; k++) {
        h ^= (v >>> (8 * k)) & 0xff;
        h = Math.imul(h, 16777619) >>> 0;
      }
    }
    return h >>> 0;
  }

  /* ------------------------------------------------------------- Schedule */

  const SCHED = { betaMin: 0.1, betaMax: 20, T: 1000 };

  /** log alphaBar(tau). */
  function logAlphaBar(t) {
    return -(SCHED.betaMin * t + 0.5 * (SCHED.betaMax - SCHED.betaMin) * t * t);
  }

  /** Signal / noise coefficients a(tau), b(tau) and alphaBar(tau). */
  function coeffs(t) {
    if (t <= 0) return { a: 1, b: 0, ab: 1, lab: 0 };
    const lab = logAlphaBar(t);
    return { a: Math.exp(0.5 * lab), b: Math.sqrt(-Math.expm1(lab)), ab: Math.exp(lab), lab: lab };
  }

  /** log signal-to-noise ratio, log(a^2 / b^2). */
  function logSNR(t) {
    const lab = logAlphaBar(t);
    return lab - Math.log(-Math.expm1(lab));
  }

  /** Inverse of logSNR (closed form: alphaBar = sigmoid(lambda), then solve the quadratic). */
  function tauFromLogSNR(lam) {
    const lab = -Math.log1p(Math.exp(-lam)); // log sigmoid(lam)
    const d = SCHED.betaMax - SCHED.betaMin;
    return (-SCHED.betaMin + Math.sqrt(SCHED.betaMin * SCHED.betaMin - 2 * d * lab)) / d;
  }

  /**
   * Reverse-time grid with S steps: S + 1 values from tau = 1 down to tau = 0.
   *   uniform   : equally spaced in tau
   *   quadratic : tau_i = u_i^2  -> denser near tau = 0 (the low-noise end), as in the DDIM paper
   *   logsnr    : equally spaced in log-SNR between tau = 1 and tau = 1/T, then a final jump to 0
   */
  function makeTimesteps(S, placement) {
    S = Math.max(1, Math.round(S));
    const ts = new Array(S + 1);
    if (placement === 'logsnr' && S > 1) {
      const l1 = logSNR(1);
      const l2 = logSNR(1 / SCHED.T);
      for (let i = 0; i < S; i++) ts[i] = tauFromLogSNR(l1 + ((l2 - l1) * i) / (S - 1));
    } else {
      for (let i = 0; i <= S; i++) {
        const u = 1 - i / S;
        ts[i] = placement === 'quadratic' ? u * u : u;
      }
    }
    ts[0] = 1;
    ts[S] = 0;
    return ts;
  }

  /* -------------------------------------------------------- Distributions */

  /** Isotropic 2-D Gaussian mixture: components {w, mx, my, s}. */
  function mixture(comps) {
    const W = comps.reduce((acc, c) => acc + c.w, 0);
    return comps.map((c) => ({ w: c.w / W, mx: c.mx, my: c.my, s: c.s }));
  }

  const DISTRIBUTIONS = {
    ring8: {
      label: 'Ring of 8 Gaussians',
      comps: (function () {
        const out = [];
        for (let k = 0; k < 8; k++) {
          const th = (2 * Math.PI * k) / 8;
          out.push({ w: 1, mx: 2 * Math.cos(th), my: 2 * Math.sin(th), s: 0.15 });
        }
        return mixture(out);
      })(),
    },
    grid: {
      label: '4×4 grid',
      comps: (function () {
        const out = [];
        const pos = [-1.8, -0.6, 0.6, 1.8];
        for (const x of pos) for (const y of pos) out.push({ w: 1, mx: x, my: y, s: 0.12 });
        return mixture(out);
      })(),
    },
    unbalanced: {
      label: 'Unbalanced pair (80% / 20%)',
      comps: mixture([
        { w: 0.8, mx: -1.0, my: -0.6, s: 0.5 },
        { w: 0.2, mx: 1.6, my: 1.3, s: 0.12 },
      ]),
    },
    spiral: {
      label: 'Spiral (24 Gaussians)',
      comps: (function () {
        const out = [];
        const n = 24;
        for (let k = 0; k < n; k++) {
          const th = Math.PI / 2 + (3 * Math.PI * k) / (n - 1);
          const r = 0.27 * th;
          out.push({ w: 1, mx: r * Math.cos(th), my: r * Math.sin(th), s: 0.12 });
        }
        return mixture(out);
      })(),
    },
  };

  function sampleTarget(comps, N, seed) {
    const rng = new RNG(seed);
    const X = new Float64Array(2 * N);
    const cdf = [];
    let acc = 0;
    for (const c of comps) cdf.push((acc += c.w));
    for (let i = 0; i < N; i++) {
      const u = rng.uniform();
      let k = 0;
      while (k < comps.length - 1 && u > cdf[k]) k++;
      const c = comps[k];
      X[2 * i] = c.mx + c.s * rng.normal();
      X[2 * i + 1] = c.my + c.s * rng.normal();
    }
    return X;
  }

  function sampleGaussian(N, seed) {
    const rng = new RNG(seed);
    const X = new Float64Array(2 * N);
    for (let i = 0; i < 2 * N; i++) X[i] = rng.normal();
    return X;
  }

  /**
   * Density of the noisy marginal p_tau(x) = sum_k w_k N(x; a mu_k, (a^2 s_k^2 + b^2) I).
   * Returns a function (x, y) -> density for a fixed tau.
   */
  function densityAt(comps, t) {
    const { a, b } = coeffs(t);
    const pre = comps.map((c) => {
      const v = a * a * c.s * c.s + b * b;
      return { mx: a * c.mx, my: a * c.my, inv: 1 / (2 * v), norm: c.w / (2 * Math.PI * v) };
    });
    return function (x, y) {
      let p = 0;
      for (const c of pre) {
        const dx = x - c.mx;
        const dy = y - c.my;
        p += c.norm * Math.exp(-(dx * dx + dy * dy) * c.inv);
      }
      return p;
    };
  }

  /* ------------------------------------------------------------ Predictor */

  /** Fixed, repeatable smooth error field e(x, tau) with E|e|^2 ~= 1 (random Fourier features). */
  function makeErrorField(seed) {
    const rng = new RNG(seed);
    const M = 8;
    const feats = [];
    for (let j = 0; j < M; j++) {
      feats.push({
        wx: 1.2 * rng.normal(),
        wy: 1.2 * rng.normal(),
        wt: 2.0 * rng.normal(),
        ph: 2 * Math.PI * rng.uniform(),
        ax: rng.normal(),
        ay: rng.normal(),
      });
    }
    const scale = 1 / Math.sqrt(M);
    return function (x, y, t, out) {
      let ex = 0;
      let ey = 0;
      for (const f of feats) {
        const s = Math.sin(f.wx * x + f.wy * y + f.wt * t + f.ph);
        ex += f.ax * s;
        ey += f.ay * s;
      }
      out[0] = ex * scale;
      out[1] = ey * scale;
    };
  }

  /**
   * Build the noise predictor eps_hat(x, tau) used by BOTH samplers.
   *   exact: eps*(x, tau) = E[eps | x_tau = x] = -b(tau) grad log p_tau(x)
   *        = b * sum_k r_k(x) (x - a mu_k) / v_k,     v_k = a^2 s_k^2 + b^2,
   *     where r_k(x) are the posterior responsibilities of the components.
   *   errType: 'none' | 'field' (eps* + lambda e) | 'over' ((1+lambda) eps*) | 'under' ((1-lambda) eps*)
   * Returned object has predictBatch(X, tau, OUT): fills OUT (length 2N) with eps_hat; and the
   * exact single-point version exact(x, y, tau) for tests.
   */
  function makePredictor(comps, errType, lambda, errSeed) {
    const K = comps.length;
    const field = makeErrorField(errSeed == null ? 12345 : errSeed);
    const lam = errType === 'none' ? 0 : lambda || 0;
    const tmp = [0, 0];
    const logits = new Float64Array(K);

    function prepare(t) {
      const { a, b } = coeffs(t);
      const P = new Array(K);
      for (let k = 0; k < K; k++) {
        const c = comps[k];
        const v = a * a * c.s * c.s + b * b;
        P[k] = { mx: a * c.mx, my: a * c.my, iv: 1 / v, lw: Math.log(c.w) - Math.log(v) };
      }
      return { a, b, P };
    }

    function exactPrepared(pp, x, y, out) {
      const P = pp.P;
      let mx = -Infinity;
      for (let k = 0; k < K; k++) {
        const dx = x - P[k].mx;
        const dy = y - P[k].my;
        const l = P[k].lw - 0.5 * (dx * dx + dy * dy) * P[k].iv;
        logits[k] = l;
        if (l > mx) mx = l;
      }
      let Z = 0;
      let gx = 0;
      let gy = 0;
      for (let k = 0; k < K; k++) {
        const r = Math.exp(logits[k] - mx);
        Z += r;
        gx += r * (x - P[k].mx) * P[k].iv;
        gy += r * (y - P[k].my) * P[k].iv;
      }
      out[0] = (pp.b * gx) / Z;
      out[1] = (pp.b * gy) / Z;
    }

    function predictBatch(X, t, OUT) {
      const pp = prepare(t);
      const N = X.length >> 1;
      for (let i = 0; i < N; i++) {
        const x = X[2 * i];
        const y = X[2 * i + 1];
        exactPrepared(pp, x, y, tmp);
        let ex = tmp[0];
        let ey = tmp[1];
        if (lam !== 0) {
          if (errType === 'field') {
            field(x, y, t, tmp);
            ex += lam * tmp[0];
            ey += lam * tmp[1];
          } else if (errType === 'over') {
            ex *= 1 + lam;
            ey *= 1 + lam;
          } else if (errType === 'under') {
            ex *= 1 - lam;
            ey *= 1 - lam;
          }
        }
        OUT[2 * i] = ex;
        OUT[2 * i + 1] = ey;
      }
    }

    function exact(x, y, t) {
      const out = [0, 0];
      exactPrepared(prepare(t), x, y, out);
      return out;
    }

    return { predictBatch, exact, errType, lambda: lam };
  }

  /* -------------------------------------------------------------- Samplers */

  /**
   * DDIM update tau=t -> tau=s (s < t), Song et al. 2021, Eq. (12):
   *   x0_hat = (x_t - b_t eps_hat) / a_t
   *   x_s    = a_s x0_hat + sqrt(b_s^2 - sigma^2) eps_hat + sigma z
   *   sigma  = eta * sqrt( (b_s^2 / b_t^2) (1 - a_t^2 / a_s^2) )
   */
  function ddimCoeffs(t, s, eta) {
    const ct = coeffs(t);
    const cs = coeffs(s);
    // 1 - abar_t / abar_s computed stably
    const oneMinusRatio = -Math.expm1(ct.lab - cs.lab);
    const sigma = ct.b > 0 ? eta * Math.sqrt(((cs.b * cs.b) / (ct.b * ct.b)) * oneMinusRatio) : 0;
    const dir = Math.sqrt(Math.max(0, cs.b * cs.b - sigma * sigma));
    return {
      at: ct.a,
      bt: ct.b,
      as: cs.a,
      bs: cs.b,
      sigma: sigma,
      dir: dir,
      // x_s = cx * x_t + ce * eps_hat + sigma z
      cx: cs.a / ct.a,
      ce: dir - (cs.a * ct.b) / ct.a,
    };
  }

  /**
   * Classic DDPM ancestral step between adjacent grid points (Ho et al. 2020, Alg. 2):
   *   alpha_t = abar_t / abar_{t-1},  beta_t = 1 - alpha_t
   *   x_{t-1} = (x_t - beta_t / sqrt(1 - abar_t) eps_hat) / sqrt(alpha_t) + sigma_t z
   *   sigma_t^2 = (1 - abar_{t-1}) / (1 - abar_t) beta_t       (posterior variance, "beta tilde")
   * This is exactly DDIM with eta = 1 on the same pair of times (verified in tests).
   */
  function ddpmCoeffs(t, s) {
    const ct = coeffs(t);
    const cs = coeffs(s);
    const beta = -Math.expm1(ct.lab - cs.lab);
    const alpha = 1 - beta;
    const sigma2 = ct.b > 0 ? ((cs.b * cs.b) / (ct.b * ct.b)) * beta : 0;
    return {
      at: ct.a,
      bt: ct.b,
      as: cs.a,
      bs: cs.b,
      alpha: alpha,
      beta: beta,
      abar: ct.ab,
      sigma: Math.sqrt(sigma2),
      cx: 1 / Math.sqrt(alpha),
      ce: -beta / (ct.b * Math.sqrt(alpha)),
    };
  }

  /**
   * Run a sampler.
   *  opts: { predictor, taus (descending, taus[0]=1, taus[S]=0), xT (Float64Array 2N),
   *          method: 'ddim' | 'ddpm', eta, noiseSeed, record (store every state), nTrackX0 }
   *  returns { taus, nfe, final, states?, x0hats? }
   *  states[k]  : x at taus[k]           (Float32Array 2N), k = 0..S
   *  x0hats[k]  : x0_hat computed at taus[k] (Float32Array 2N), k = 0..S-1
   */
  function runSampler(opts) {
    const taus = opts.taus;
    const S = taus.length - 1;
    const X = Float64Array.from(opts.xT);
    const N = X.length >> 1;
    const E = new Float64Array(2 * N);
    const rng = new RNG(opts.noiseSeed >>> 0);
    const record = !!opts.record;
    const states = record ? [Float32Array.from(X)] : null;
    const x0hats = record ? [] : null;
    // opts.keep: step indices whose states should be kept (cheap alternative to record: true)
    const keepSet = opts.keep ? new Set(opts.keep) : null;
    const kept = {};
    if (keepSet && keepSet.has(0)) kept[0] = Float64Array.from(X);

    for (let k = 0; k < S; k++) {
      const t = taus[k];
      const s = taus[k + 1];
      opts.predictor.predictBatch(X, t, E);
      const c = opts.method === 'ddpm' ? ddpmCoeffs(t, s) : ddimCoeffs(t, s, opts.eta || 0);
      const X0 = record ? new Float32Array(2 * N) : null;
      const useNoise = c.sigma > 0;
      for (let i = 0; i < 2 * N; i++) {
        if (record) X0[i] = (X[i] - c.bt * E[i]) / c.at;
        let xn = c.cx * X[i] + c.ce * E[i];
        if (useNoise) xn += c.sigma * rng.normal();
        X[i] = xn;
      }
      if (record) {
        x0hats.push(X0);
        states.push(Float32Array.from(X));
      }
      if (keepSet && keepSet.has(k + 1)) kept[k + 1] = Float64Array.from(X);
    }
    return { taus: taus, nfe: S, final: X, states: states, x0hats: x0hats, kept: kept };
  }

  /* --------------------------------------------------------------- Metrics */

  /**
   * Sliced 2-Wasserstein distance between two equal-size 2-D point sets.
   * Uses nDir evenly spaced directions on the half circle (deterministic, low variance):
   *   SW_2(A,B)^2 = mean_theta  W_2^2( <A,theta>, <B,theta> ),
   * where the 1-D W_2 between equal-size empirical measures is computed by sorting.
   */
  function slicedW2(A, B, nDir) {
    nDir = nDir || 64;
    const N = Math.min(A.length, B.length) >> 1;
    const pa = new Float64Array(N);
    const pb = new Float64Array(N);
    let tot = 0;
    for (let j = 0; j < nDir; j++) {
      const th = (Math.PI * (j + 0.5)) / nDir;
      const cx = Math.cos(th);
      const cy = Math.sin(th);
      for (let i = 0; i < N; i++) {
        pa[i] = A[2 * i] * cx + A[2 * i + 1] * cy;
        pb[i] = B[2 * i] * cx + B[2 * i + 1] * cy;
      }
      pa.sort();
      pb.sort();
      let acc = 0;
      for (let i = 0; i < N; i++) {
        const d = pa[i] - pb[i];
        acc += d * d;
      }
      tot += acc / N;
    }
    return Math.sqrt(tot / nDir);
  }

  /**
   * Fraction of points farther than 3 standard deviations from every mixture component of p_t (default t = 0).
   * At noise level t component k is N(a mu_k, v_k I) with v_k = a² s_k² + b², so the test is
   * |x − a mu_k| > 3 √v_k for all k. Exact samples of p_t give ≈ e^(−9/2) ≈ 1.1% at every t.
   */
  function offModeFraction(X, comps, t) {
    const { a, b } = coeffs(t || 0);
    const P = comps.map((c) => ({ mx: a * c.mx, my: a * c.my, r2: 9 * (a * a * c.s * c.s + b * b) }));
    const N = X.length >> 1;
    let off = 0;
    for (let i = 0; i < N; i++) {
      let inside = false;
      for (const c of P) {
        const dx = X[2 * i] - c.mx;
        const dy = X[2 * i + 1] - c.my;
        if (dx * dx + dy * dy <= c.r2) {
          inside = true;
          break;
        }
      }
      if (!inside) off++;
    }
    return off / N;
  }

  /**
   * Posterior mass per component at noise level t (default 0):
   *   m_k = (1/N) Σ_i r_k(x_i),   r_k(x) = w_k N(x; a mu_k, v_k I) / p_t(x),   v_k = a² s_k² + b².
   * Soft assignment: each sample spreads its unit mass over the components it could have come from.
   * For exact samples x ~ p_t, E[r_k(x)] = w_k at EVERY t (the posterior averages to the prior), so
   * m_k ≈ w_k is the right target throughout sampling, not only at the end.
   * At t = 0 the components are well separated, so this is essentially the hard Bayes assignment.
   */
  function modeFractions(X, comps, t) {
    const { a, b } = coeffs(t || 0);
    const N = X.length >> 1;
    const K = comps.length;
    const out = new Float64Array(K);
    const P = comps.map((c) => {
      const v = a * a * c.s * c.s + b * b;
      return { mx: a * c.mx, my: a * c.my, iv: 1 / (2 * v), lw: Math.log(c.w) - Math.log(v) };
    });
    const lg = new Float64Array(K);
    for (let i = 0; i < N; i++) {
      let mx = -Infinity;
      for (let k = 0; k < K; k++) {
        const dx = X[2 * i] - P[k].mx;
        const dy = X[2 * i + 1] - P[k].my;
        lg[k] = P[k].lw - (dx * dx + dy * dy) * P[k].iv;
        if (lg[k] > mx) mx = lg[k];
      }
      let Z = 0;
      for (let k = 0; k < K; k++) Z += (lg[k] = Math.exp(lg[k] - mx));
      for (let k = 0; k < K; k++) out[k] += lg[k] / Z;
    }
    for (let k = 0; k < K; k++) out[k] /= N;
    return out;
  }

  /** Exact samples of p_t from exact samples of p_0 and fixed noise: x_t = a x0 + b eps. */
  function noiseTo(X0, E, t) {
    const { a, b } = coeffs(t);
    const out = new Float64Array(X0.length);
    for (let i = 0; i < X0.length; i++) out[i] = a * X0[i] + b * E[i];
    return out;
  }

  /** Total variation distance between two probability vectors: ½ Σ |p_k − q_k|. */
  function totalVariation(p, q) {
    let s = 0;
    for (let k = 0; k < p.length; k++) s += Math.abs(p[k] - q[k]);
    return s / 2;
  }

  Object.assign(DV, {
    noiseTo,
    modeFractions,
    totalVariation,
    RNG,
    hashSeed,
    SCHED,
    logAlphaBar,
    coeffs,
    logSNR,
    tauFromLogSNR,
    makeTimesteps,
    DISTRIBUTIONS,
    sampleTarget,
    sampleGaussian,
    densityAt,
    makeErrorField,
    makePredictor,
    ddimCoeffs,
    ddpmCoeffs,
    runSampler,
    slicedW2,
    offModeFraction,
  });
})(typeof window !== 'undefined' ? window : globalThis);
