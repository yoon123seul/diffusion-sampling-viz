/*
 * Numerical checks for js/core.js.
 * Run with JavaScriptCore (macOS):
 *   /System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc js/core.js tests/test_core.js
 * or with Node:
 *   node -e "require('./js/core.js'); require('./tests/test_core.js')"
 */
(function () {
  'use strict';
  const log = typeof print === 'function' ? print : console.log;
  const DV = globalThis.DV;
  let failures = 0;
  function check(name, cond, detail) {
    log((cond ? 'PASS ' : 'FAIL ') + name + (detail ? '  — ' + detail : ''));
    if (!cond) failures++;
  }
  const f = (v, d) => Number(v).toFixed(d == null ? 4 : d);

  // 1. Schedule: a^2 + b^2 = 1, endpoints, logSNR inverse
  {
    let worst = 0;
    for (let t = 0.001; t <= 1; t += 0.037) {
      const c = DV.coeffs(t);
      worst = Math.max(worst, Math.abs(c.a * c.a + c.b * c.b - 1));
    }
    check('a^2 + b^2 = 1', worst < 1e-12, 'max err ' + worst.toExponential(2));
    const c1 = DV.coeffs(1);
    check('abar(1) ~ 0', c1.ab < 1e-4, 'abar(1) = ' + c1.ab.toExponential(3));
    let rt = 0;
    for (let t = 0.002; t <= 1; t += 0.05) rt = Math.max(rt, Math.abs(DV.tauFromLogSNR(DV.logSNR(t)) - t));
    check('tauFromLogSNR inverts logSNR', rt < 1e-9, 'max err ' + rt.toExponential(2));
    const c = DV.ddpmCoeffs(1 / 1000, 0);
    const cT = DV.ddpmCoeffs(1, 999 / 1000);
    check('discrete betas match linear DDPM schedule', Math.abs(c.beta - 1e-4) < 2e-5 && Math.abs(cT.beta - 0.02) < 1e-3,
      'beta_1 = ' + c.beta.toExponential(3) + ', beta_T = ' + cT.beta.toExponential(3));
  }

  // 2. Timestep grids: monotone, endpoints
  for (const pl of ['uniform', 'quadratic', 'logsnr']) {
    let ok = true;
    for (const S of [1, 2, 5, 10, 50]) {
      const ts = DV.makeTimesteps(S, pl);
      if (ts.length !== S + 1 || ts[0] !== 1 || ts[S] !== 0) ok = false;
      for (let i = 0; i < S; i++) if (!(ts[i] > ts[i + 1])) ok = false;
    }
    check('timesteps strictly decreasing: ' + pl, ok, DV.makeTimesteps(5, pl).map((v) => f(v, 3)).join(' '));
  }

  // 3. Exact predictor equals -b * grad log p_t (finite differences)
  for (const key of Object.keys(DV.DISTRIBUTIONS)) {
    const comps = DV.DISTRIBUTIONS[key].comps;
    const pred = DV.makePredictor(comps, 'none', 0);
    let worst = 0;
    const rng = new DV.RNG(7);
    for (let n = 0; n < 40; n++) {
      const t = 0.05 + 0.9 * rng.uniform();
      const x = 3 * rng.normal();
      const y = 3 * rng.normal();
      const p = DV.densityAt(comps, t);
      const h = 1e-5;
      const gx = (Math.log(p(x + h, y)) - Math.log(p(x - h, y))) / (2 * h);
      const gy = (Math.log(p(x, y + h)) - Math.log(p(x, y - h))) / (2 * h);
      const b = DV.coeffs(t).b;
      const e = pred.exact(x, y, t);
      worst = Math.max(worst, Math.abs(e[0] + b * gx), Math.abs(e[1] + b * gy));
    }
    check('eps* = -b grad log p_t (' + key + ')', worst < 1e-5, 'max err ' + worst.toExponential(2));
  }

  // 4. eps* is the conditional mean E[eps | x_t] (Monte Carlo regression check in a small bin)
  {
    const comps = DV.DISTRIBUTIONS.unbalanced.comps;
    const t = 0.35;
    const { a, b } = DV.coeffs(t);
    const N = 400000;
    const X0 = DV.sampleTarget(comps, N, 3);
    const rng = new DV.RNG(4);
    const q = [0.3, 0.2];
    let sx = 0, sy = 0, cnt = 0;
    for (let i = 0; i < N; i++) {
      const ex = rng.normal(), ey = rng.normal();
      const xt = a * X0[2 * i] + b * ex, yt = a * X0[2 * i + 1] + b * ey;
      if (Math.abs(xt - q[0]) < 0.05 && Math.abs(yt - q[1]) < 0.05) { sx += ex; sy += ey; cnt++; }
    }
    const e = DV.makePredictor(comps, 'none', 0).exact(q[0], q[1], t);
    const err = Math.hypot(sx / cnt - e[0], sy / cnt - e[1]);
    check('eps* = E[eps | x_t] (Monte Carlo, ' + cnt + ' hits)', err < 0.08,
      'MC (' + f(sx / cnt, 3) + ', ' + f(sy / cnt, 3) + ') vs exact (' + f(e[0], 3) + ', ' + f(e[1], 3) + ')');
  }

  // 5. DDPM step == DDIM step with eta = 1 (same pair of times)
  {
    let worst = 0;
    for (let i = 1; i <= 1000; i += 37) {
      const t = i / 1000, s = (i - 1) / 1000;
      const p = DV.ddpmCoeffs(t, s), d = DV.ddimCoeffs(t, s, 1);
      worst = Math.max(worst, Math.abs(p.cx - d.cx), Math.abs(p.ce - d.ce), Math.abs(p.sigma - d.sigma));
    }
    check('DDPM ancestral step == DDIM(eta=1)', worst < 1e-9, 'max coeff diff ' + worst.toExponential(2));
  }

  // 5a. Variance lost per DDIM step on a Gaussian target N(0, c²I). Replacing x₀ by its mean x̂₀ drops Var(x₀|x_t);
  //     the η = 1 loss is (1 + σ̄_s/σ̄_t)² times the η = 0 loss, with σ̄ = b/a.
  {
    let worst = 0;
    for (const c2 of [0.05, 1.6]) {
      const ts = DV.makeTimesteps(10, 'uniform');
      for (let i = 0; i < 9; i++) {
        const loss = [0, 1].map((eta) => {
          const c = DV.ddimCoeffs(ts[i], ts[i + 1], eta);
          const vt = c.at * c.at * c2 + c.bt * c.bt, vs = c.as * c.as * c2 + c.bs * c.bs;
          const k = (c.as * c.at * c2 + c.dir * c.bt) / vt; // x_s = k x_t + σ z
          return vs - (k * k * vt + c.sigma * c.sigma);
        });
        const c = DV.ddimCoeffs(ts[i], ts[i + 1], 0);
        const pred = Math.pow(1 + (c.bs / c.as) / (c.bt / c.at), 2);
        worst = Math.max(worst, loss[0] > 0 ? Math.abs(loss[1] / loss[0] / pred - 1) : 1);
      }
    }
    check('variance loss per step: η=1 / η=0 = (1 + σ̄_s/σ̄_t)²', worst < 1e-8, 'max rel err ' + worst.toExponential(2));
  }

  // 5b. η = 0 ignores the sampling noise; η > 0 depends on it. DDIM(η=1, 1000 uniform steps) == DDPM given the same noise.
  {
    const comps = DV.DISTRIBUTIONS.ring8.comps;
    const pred = DV.makePredictor(comps, 'none', 0);
    const xT = DV.sampleGaussian(500, 3);
    const run = (S, eta, seed, method) => DV.runSampler({ predictor: pred, taus: DV.makeTimesteps(S, 'uniform'), xT, method: method || 'ddim', eta, noiseSeed: seed }).final;
    const maxDiff = (A, B) => { let m = 0; for (let i = 0; i < A.length; i++) m = Math.max(m, Math.abs(A[i] - B[i])); return m; };
    const d0 = maxDiff(run(20, 0, 1), run(20, 0, 2));
    const d1 = maxDiff(run(20, 1, 1), run(20, 1, 2));
    check('η = 0 is unaffected by the sampling-noise seed; η = 1 is not', d0 === 0 && d1 > 0.1,
      `max |Δx| η=0: ${d0}, η=1: ${f(d1, 3)}`);
    const dP = maxDiff(run(1000, 1, 7), run(1000, 0, 7, 'ddpm'));
    check('DDIM(η=1, 1000 uniform steps) reproduces DDPM with the same noise', dP < 1e-9, `max |Δx| = ${dP.toExponential(2)}`);
  }

  // 6. Single Gaussian target: exact DDIM(eta=0) keeps the Gaussian, final std -> s
  {
    const comps = [{ w: 1, mx: 0.5, my: -0.3, s: 0.4 }];
    const pred = DV.makePredictor(comps, 'none', 0);
    const N = 20000;
    const xT = DV.sampleGaussian(N, 11);
    // With few steps DDIM under-disperses (S = 1 returns the posterior mean E[x0 | x_T]);
    // the error must shrink as S grows and vanish in the limit.
    let prev = Infinity, monotone = true, msg = '';
    for (const S of [1, 10, 100, 1000]) {
      const r = DV.runSampler({ predictor: pred, taus: DV.makeTimesteps(S, 'uniform'), xT, method: 'ddim', eta: 0, noiseSeed: 1 });
      let m = 0, v = 0;
      for (let i = 0; i < N; i++) m += r.final[2 * i];
      m /= N;
      for (let i = 0; i < N; i++) v += (r.final[2 * i] - m) ** 2;
      const sd = Math.sqrt(v / N);
      const err = Math.abs(sd - 0.4);
      if (err > prev + 1e-3) monotone = false;
      prev = err;
      msg += 'S=' + S + ': sd ' + f(sd, 3) + '  ';
      if (S === 1000) check('Gaussian target, DDIM eta=0 converges (S=1000)', Math.abs(m - 0.5) < 0.02 && err < 0.01, msg);
    }
    check('Gaussian target, std error decreases with S', monotone, '(target sd 0.4)');
  }

  // 6b. Posterior mass per mode of exact samples equals the weights at EVERY noise level
  for (const key of ['unbalanced', 'ring8']) {
    const comps = DV.DISTRIBUTIONS[key].comps;
    const W = comps.map((c) => c.w);
    const X0 = DV.sampleTarget(comps, 50000, 21);
    const E = DV.sampleGaussian(50000, 22);
    let worst = 0, msg = '';
    for (const t of [0, 0.1, 0.3, 0.5, 0.8, 1]) {
      const { a, b } = DV.coeffs(t);
      const Xt = new Float64Array(X0.length);
      for (let i = 0; i < X0.length; i++) Xt[i] = a * X0[i] + b * E[i]; // exact samples of p_t
      const fr = DV.modeFractions(Xt, comps, t);
      const tv = DV.totalVariation(fr, W);
      worst = Math.max(worst, tv);
      if (key === 'unbalanced') msg += `τ=${t}: ${f(fr[0], 3)}/${f(fr[1], 3)}  `;
    }
    check('posterior mode mass of exact p_τ samples = w_k for all τ (' + key + ')', worst < 0.01,
      'max TV ' + f(worst) + (msg ? '  ' + msg : ''));
  }

  // 6c. Off-mode fraction of exact p_τ samples: e^(−4.5) ≈ 1.1% when components don't overlap (τ = 0)
  //     or coincide (τ = 1); lower in between, because a point outside its own 3σ disc is often inside a
  //     neighbour's. The page therefore shows an exact-sample reference at the same τ, not a fixed 1%.
  {
    const comps = DV.DISTRIBUTIONS.ring8.comps;
    const X0 = DV.sampleTarget(comps, 60000, 31), E = DV.sampleGaussian(60000, 32);
    const at = (t) => DV.offModeFraction(DV.noiseTo(X0, E, t), comps, t);
    const o0 = at(0), o1 = at(1), oMid = at(0.3);
    check('off-mode of exact samples: ≈1.1% at τ=0 and τ=1, lower in between (overlap)',
      Math.abs(o0 - Math.exp(-4.5)) < 0.003 && Math.abs(o1 - Math.exp(-4.5)) < 0.003 && oMid < o0,
      `τ=0: ${(100 * o0).toFixed(2)}%  τ=0.3: ${(100 * oMid).toFixed(2)}%  τ=1: ${(100 * o1).toFixed(2)}%`);
  }

  // 7. Full DDPM reaches the noise floor; summary table for the README
  {
    const N = 1000, R = 3;
    log('\nSliced W2 to target samples (N=' + N + ', mean over ' + R + ' seeds)');
    for (const key of ['ring8', 'spiral', 'unbalanced', 'grid']) {
      const comps = DV.DISTRIBUTIONS[key].comps;
      const pred = DV.makePredictor(comps, 'none', 0);
      const run = (S, eta, pl, seed, p) => {
        const xT = DV.sampleGaussian(N, seed);
        const r = DV.runSampler({ predictor: p || pred, taus: DV.makeTimesteps(S, pl), xT, method: 'ddim', eta, noiseSeed: seed + 77 });
        return DV.slicedW2(r.final, DV.sampleTarget(comps, N, 999 + seed));
      };
      const avg = (fn) => { let s = 0; for (let r = 0; r < R; r++) s += fn(r + 1); return s / R; };
      const floor = avg((sd) => DV.slicedW2(DV.sampleTarget(comps, N, 5000 + sd), DV.sampleTarget(comps, N, 999 + sd)));
      const ddpm = avg((sd) => {
        const xT = DV.sampleGaussian(N, sd);
        const r = DV.runSampler({ predictor: pred, taus: DV.makeTimesteps(1000, 'uniform'), xT, method: 'ddpm', noiseSeed: sd + 77 });
        return DV.slicedW2(r.final, DV.sampleTarget(comps, N, 999 + sd));
      });
      log('  ' + key + ': floor ' + f(floor) + ' | DDPM-1000 ' + f(ddpm));
      if (key === 'ring8') check('DDPM-1000 within 1.6x of finite-sample floor', ddpm < 1.6 * floor, f(ddpm) + ' vs ' + f(floor));
      for (const pl of ['uniform', 'quadratic', 'logsnr']) {
        let row = '    ' + pl.padEnd(9) + ' S:';
        for (const S of [2, 5, 10, 20, 50, 100]) row += '  ' + S + '→ η0 ' + f(avg((sd) => run(S, 0, pl, sd)), 3) + '/η1 ' + f(avg((sd) => run(S, 1, pl, sd)), 3);
        log(row);
      }
      for (const lam of [0.1, 0.3]) {
        const pe = DV.makePredictor(comps, 'field', lam);
        let row = '    field λ=' + lam + ' (uniform) S:';
        for (const S of [10, 50, 200, 1000]) row += '  ' + S + '→ η0 ' + f(avg((sd) => run(S, 0, 'uniform', sd, pe)), 3) + '/η1 ' + f(avg((sd) => run(S, 1, 'uniform', sd, pe)), 3);
        log(row);
      }
    }
  }

  log('\n' + (failures ? failures + ' check(s) FAILED' : 'All checks passed'));
})();
