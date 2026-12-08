/*
 * Reproduces the numbers quoted in the README "Observations" section and in the guided experiments.
 *   jsc js/core.js tests/experiments.js        (or: node -e "require('./js/core.js');require('./tests/experiments.js')")
 * Same protocol as the in-page cost–fidelity chart: N = 600 samples, 3 matched seeds, SW2 with 64 directions.
 */
(function () {
  'use strict';
  const log = typeof print === 'function' ? print : console.log;
  const DV = globalThis.DV;
  const N = 600, R = 3;
  const f = (v) => v.toFixed(3);

  function evalCfg(dist, S, eta, placement, errType, lambda) {
    const comps = DV.DISTRIBUTIONS[dist].comps;
    const pred = DV.makePredictor(comps, lambda > 0 ? errType : 'none', lambda, 12345);
    let swd = 0, off = 0, sd = 0, floor = 0;
    for (let r = 0; r < R; r++) {
      const xT = DV.sampleGaussian(N, DV.hashSeed(1, 100 + r));
      const tgt = DV.sampleTarget(comps, N, DV.hashSeed(1, 200 + r));
      floor += DV.slicedW2(DV.sampleTarget(comps, N, DV.hashSeed(1, 300 + r)), tgt) / R;
      const out = S === 'ddpm'
        ? DV.runSampler({ predictor: pred, taus: DV.makeTimesteps(1000, 'uniform'), xT, method: 'ddpm', noiseSeed: DV.hashSeed(1, 500 + r) })
        : DV.runSampler({ predictor: pred, taus: DV.makeTimesteps(S, placement), xT, method: 'ddim', eta, noiseSeed: DV.hashSeed(1, 400 + r, S) });
      swd += DV.slicedW2(out.final, tgt) / R;
      off += DV.offModeFraction(out.final, comps) / R;
      // mean distance to the nearest component mean, in units of that component's s
      let acc = 0;
      for (let i = 0; i < N; i++) {
        let best = Infinity;
        for (const c of comps) best = Math.min(best, Math.hypot(out.final[2 * i] - c.mx, out.final[2 * i + 1] - c.my) / c.s);
        acc += best;
      }
      sd += acc / N / R;
    }
    return { swd, off, spread: sd, floor };
  }
  const row = (name, r) => log(`  ${name.padEnd(28)} SW2 ${f(r.swd)}  floor ${f(r.floor)}  off-mode ${(100 * r.off).toFixed(1)}%  mean dist/s ${r.spread.toFixed(2)}`);

  log('E1 ring8, η=0, uniform:');
  for (const S of [1, 3, 10]) row('S=' + S, evalCfg('ring8', S, 0, 'uniform', 'field', 0));
  log('E2 ring8, η=0, uniform:');
  for (const S of [5, 10, 20]) row('S=' + S, evalCfg('ring8', S, 0, 'uniform', 'field', 0));
  row('DDPM 1000', evalCfg('ring8', 'ddpm', 1, 'uniform', 'field', 0));
  log('E3 spiral, S=10, uniform:');
  for (const eta of [0, 0.5, 1]) row('η=' + eta, evalCfg('spiral', 10, eta, 'uniform', 'field', 0));
  log('E4 ring8, S=5, η=0:');
  for (const pl of ['uniform', 'quadratic', 'logsnr']) row(pl, evalCfg('ring8', 5, 0, pl, 'field', 0));
  log('E5 ring8, uniform, field error:');
  for (const [S, lam, eta] of [[50, 0, 0], [50, 0.3, 0], [50, 0.3, 1], [1000, 0.3, 0], [1000, 0.3, 1]]) row(`S=${S} λ=${lam} η=${eta}`, evalCfg('ring8', S, eta, 'uniform', 'field', lam));
  row('DDPM 1000 λ=0.3', evalCfg('ring8', 'ddpm', 1, 'uniform', 'field', 0.3));
  log('E6 grid, S=50, η=0, uniform:');
  row('exact', evalCfg('grid', 50, 0, 'uniform', 'over', 0));
  row('over λ=0.3', evalCfg('grid', 50, 0, 'uniform', 'over', 0.3));
  row('under λ=0.3', evalCfg('grid', 50, 0, 'uniform', 'under', 0.3));
  row('over λ=0.3 η=1', evalCfg('grid', 50, 1, 'uniform', 'over', 0.3));
  row('under λ=0.3 η=1', evalCfg('grid', 50, 1, 'uniform', 'under', 0.3));
})();
