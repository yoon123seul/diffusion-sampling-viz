/*
 * app.js — UI, rendering and interaction for the DDPM / DDIM visualizer.
 * All math lives in core.js (window.DV).
 */
(function () {
  'use strict';
  const DV = window.DV;
  const $ = (id) => document.getElementById(id);

  /* ------------------------------------------------------------ constants */
  const VIEW = 3.5; // world window [-VIEW, VIEW]^2
  const T_REF = 1000; // DDPM reference steps
  const SWEEP_NFE = [1, 2, 3, 5, 10, 20, 50, 100, 200, 500, 1000];
  const SWEEP_N = 600;
  const SWEEP_R = 3;
  const ERR_SEED = 12345;
  const C = {
    ddpm: '#257de0', ddpmDark: '#1a5aa6',
    ddim: '#f47230', ddimDark: '#b94c17',
    eta1: '#00a383', etacur: '#6a4ce2',
    floor: '#8a8a8a', text: '#191919', text2: '#5f5f5f', text3: '#8a8a8a',
    grid: '#efede7', axis: '#d6d2c8', ring: '#9d9686',
  };

  /* ---------------------------------------------------------------- state */
  const S = {
    dist: 'ring8', N: 1000, seed: 1,
    steps: 10, eta: 0, placement: 'uniform',
    errType: 'field', lambda: 0,
    nTrack: 12, showX0: true, showHeat: true,
    chartFollow: false, // cost–fidelity chart: false = always final samples, true = follow playback
    noiseDraw: 0, // "New sampling noise": redraw the fresh noise z (both panels) while keeping x₁
    clock: 1, playing: false, speed: 1,
  };

  let predictor = null, xT = null, target = null;
  let ref = null, ddim = null;
  let hoverMode = null; // index of the mixture component hovered in the mode chart

  const comps = () => DV.DISTRIBUTIONS[S.dist].comps;
  /** Seed of a sampler's fresh-noise stream. x₁ uses a separate stream, so redrawing this keeps the start points. */
  const noiseSeedFor = (base) => (S.noiseDraw ? DV.hashSeed(S.seed, base, S.noiseDraw) : DV.hashSeed(S.seed, base));
  /** Reverse-step slider stops: log-spaced 1 … 1000 (fine control where the interesting changes happen). */
  const STEP_STOPS = [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, 30, 40, 50, 70, 100, 150, 200, 300, 500, 1000];
  const stepIndex = (v) => {
    let best = 0;
    STEP_STOPS.forEach((s, i) => { if (Math.abs(Math.log(s / v)) < Math.abs(Math.log(STEP_STOPS[best] / v))) best = i; });
    return best;
  };
  const effErrType = () => (S.lambda > 0 ? S.errType : 'none');

  /* -------------------------------------------------------------- compute */
  function buildShared() {
    predictor = DV.makePredictor(comps(), effErrType(), S.lambda, ERR_SEED);
    xT = DV.sampleGaussian(S.N, DV.hashSeed(S.seed, 1));
    target = DV.sampleTarget(comps(), S.N, DV.hashSeed(S.seed, 3));
    floorSet = DV.sampleTarget(comps(), S.N, DV.hashSeed(S.seed, 4));
    // fixed noise used to turn the two exact x0 sets into exact samples of p_τ at any τ
    targetE = DV.sampleGaussian(S.N, DV.hashSeed(S.seed, 6));
    floorE = DV.sampleGaussian(S.N, DV.hashSeed(S.seed, 7));
    hoverMode = null;
  }

  /*
   * Live statistics at the current step. A state at noise level τ should be distributed as p_τ, so it is
   * compared with exact samples of p_τ: the target set noised to τ (a·x0 + b·ε, fixed ε). Each reference
   * value (SW₂ floor, off-mode, mode-mass floor) comes from a second, independent exact set noised to the same τ.
   * At τ = 0 these are exactly the final-sample statistics.
   */
  let floorSet = null, targetE = null, floorE = null;
  const refCache = new Map();
  const statCache = new Map();
  function refAt(t) {
    const key = t.toFixed(6);
    if (!refCache.has(key)) {
      if (refCache.size > 2500) refCache.clear();
      const W = comps().map((c) => c.w);
      const tgt = t > 0 ? DV.noiseTo(target, targetE, t) : target;
      const fl = t > 0 ? DV.noiseTo(floorSet, floorE, t) : floorSet;
      refCache.set(key, {
        tgt,
        swd: DV.slicedW2(fl, tgt),
        off: DV.offModeFraction(fl, comps(), t),
        tv: DV.totalVariation(DV.modeFractions(fl, comps(), t), W),
      });
    }
    return refCache.get(key);
  }
  function statsAt(run, tag) {
    const k = stateIndex(run.taus, S.clock);
    const key = tag + k;
    if (!statCache.has(key)) {
      if (statCache.size > 3000) statCache.clear();
      const t = run.taus[k];
      const R = refAt(t);
      const X = run.states[k];
      const fr = liveModes(run, tag).fr;
      statCache.set(key, {
        k, t, R,
        swd: DV.slicedW2(X, R.tgt),
        off: DV.offModeFraction(X, comps(), t),
        tv: DV.totalVariation(fr, comps().map((c) => c.w)),
      });
    }
    return statCache.get(key);
  }
  function runRef() {
    ref = DV.runSampler({
      predictor, xT, method: 'ddpm', record: true,
      taus: DV.makeTimesteps(T_REF, 'uniform'),
      noiseSeed: noiseSeedFor(2),
    });
  }
  function runDDIM() {
    ddim = DV.runSampler({
      predictor, xT, method: 'ddim', eta: S.eta, record: true,
      taus: DV.makeTimesteps(S.steps, S.placement),
      noiseSeed: noiseSeedFor(5),
    });
  }

  /** level: 'all' (target / predictor / seed changed), 'ddim' (only DDIM settings), 'view' */
  function update(level) {
    modeCache.clear();
    statCache.clear();
    refCache.clear();
    if (level === 'all') {
      buildShared();
      runRef();
    }
    if (level === 'all' || level === 'ddim') runDDIM();
    renderText();
    drawAll();
    scheduleSweep();
  }

  /** Largest k with taus[k] >= clock (taus is decreasing). */
  function stateIndex(taus, clock) {
    let lo = 0, hi = taus.length - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >> 1;
      if (taus[mid] >= clock - 1e-12) lo = mid;
      else hi = mid - 1;
    }
    return lo;
  }

  /* -------------------------------------------------------- canvas helpers */
  function fit(cv) {
    const dpr = window.devicePixelRatio || 1;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
    }
    const ctx = cv.getContext('2d');
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    return { ctx, w, h };
  }
  function hexA(hex, a) {
    const n = parseInt(hex.slice(1), 16);
    return `rgba(${(n >> 16) & 255},${(n >> 8) & 255},${n & 255},${a})`;
  }

  /* ------------------------------------------------- density heat-map cache */
  const HEAT_G = 112;
  const heatCache = new Map();
  function heatImage(t) {
    const key = S.dist + '|' + t.toFixed(4);
    if (heatCache.has(key)) return heatCache.get(key);
    if (heatCache.size > 600) heatCache.clear();
    const p = DV.densityAt(comps(), t);
    const vals = new Float64Array(HEAT_G * HEAT_G);
    let mx = 0;
    for (let j = 0; j < HEAT_G; j++) {
      const y = VIEW - ((j + 0.5) / HEAT_G) * 2 * VIEW;
      for (let i = 0; i < HEAT_G; i++) {
        const x = -VIEW + ((i + 0.5) / HEAT_G) * 2 * VIEW;
        const v = p(x, y);
        vals[j * HEAT_G + i] = v;
        if (v > mx) mx = v;
      }
    }
    const cv = document.createElement('canvas');
    cv.width = cv.height = HEAT_G;
    const ctx = cv.getContext('2d');
    const img = ctx.createImageData(HEAT_G, HEAT_G);
    // single-hue sequential ramp: white -> warm gray (kept light so samples stay readable)
    const lo = [255, 255, 255], hi = [196, 188, 170];
    for (let n = 0; n < vals.length; n++) {
      const u = Math.sqrt(vals[n] / mx);
      img.data[4 * n] = lo[0] + (hi[0] - lo[0]) * u;
      img.data[4 * n + 1] = lo[1] + (hi[1] - lo[1]) * u;
      img.data[4 * n + 2] = lo[2] + (hi[2] - lo[2]) * u;
      img.data[4 * n + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    heatCache.set(key, cv);
    return cv;
  }

  /* --------------------------------------------------------------- panels */
  function drawPanel(cv, run, color, dark, isDDIM) {
    const { ctx, w, h } = fit(cv);
    const sx = (x) => ((x + VIEW) / (2 * VIEW)) * w;
    const sy = (y) => ((VIEW - y) / (2 * VIEW)) * h;
    const k = stateIndex(run.taus, S.clock);
    const tau = run.taus[k];

    ctx.fillStyle = '#fff';
    ctx.fillRect(0, 0, w, h);
    if (S.showHeat) {
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(heatImage(tau), 0, 0, w, h);
    }
    // recessive grid
    ctx.strokeStyle = hexA('#000000', 0.05);
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let g = -3; g <= 3; g++) {
      ctx.moveTo(sx(g), 0); ctx.lineTo(sx(g), h);
      ctx.moveTo(0, sy(g)); ctx.lineTo(w, sy(g));
    }
    ctx.stroke();
    ctx.fillStyle = C.text3;
    ctx.font = '10px system-ui, sans-serif';
    ctx.fillText('−3', sx(-3) + 3, h - 4);
    ctx.fillText('3', sx(3) + 3, h - 4);

    // all samples
    const X = run.states[k];
    const N = X.length >> 1;
    const r = N > 1200 ? 1.3 : 1.7;
    ctx.fillStyle = hexA(color, 0.55);
    ctx.beginPath();
    for (let i = 0; i < N; i++) {
      const px = sx(X[2 * i]), py = sy(X[2 * i + 1]);
      ctx.moveTo(px + r, py);
      ctx.arc(px, py, r, 0, 2 * Math.PI);
    }
    ctx.fill();

    // target modes: solid-black dashed circle at 2 s_k, drawn LAST (frontmost), so nothing hides it
    const drawRings = () => {
      ctx.setLineDash([6, 4]);
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 2.4;
      comps().forEach((c, ci) => {
        if (ci === hoverMode) return;
        ctx.beginPath();
        ctx.arc(sx(c.mx), sy(c.my), (2 * c.s / (2 * VIEW)) * w, 0, 2 * Math.PI);
        ctx.stroke();
      });
      ctx.setLineDash([]);
    };

    // trajectories of tracked particles
    const nT = Math.min(S.nTrack, N);
    if (nT > 0) {
      // DDPM paths have 1000 tiny noisy segments -> draw them lighter than DDIM's few jumps
      const fewSteps = isDDIM && run.nfe <= 100;
      ctx.strokeStyle = hexA(dark, fewSteps ? 0.7 : 0.45);
      ctx.lineWidth = fewSteps ? 1.2 : 0.8;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      for (let i = 0; i < nT; i++) {
        for (let j = 0; j <= k; j++) {
          const st = run.states[j];
          const px = sx(st[2 * i]), py = sy(st[2 * i + 1]);
          if (j === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
      }
      ctx.stroke();
      if (isDDIM && run.nfe <= 100) {
        // visible nodes at each DDIM step -> jumps are explicit (skipped for very many steps)
        ctx.fillStyle = hexA(dark, 0.8);
        ctx.beginPath();
        for (let i = 0; i < nT; i++) {
          for (let j = 0; j < k; j++) {
            const st = run.states[j];
            const px = sx(st[2 * i]), py = sy(st[2 * i + 1]);
            ctx.moveTo(px + 2, py);
            ctx.arc(px, py, 2, 0, 2 * Math.PI);
          }
        }
        ctx.fill();
      }

      // predicted clean points x0_hat (used by the next update)
      if (S.showX0 && k < run.nfe) {
        const X0 = run.x0hats[k];
        ctx.setLineDash([2, 3]);
        ctx.strokeStyle = hexA(dark, 0.75);
        ctx.lineWidth = 1;
        ctx.beginPath();
        for (let i = 0; i < nT; i++) {
          ctx.moveTo(sx(X[2 * i]), sy(X[2 * i + 1]));
          ctx.lineTo(sx(X0[2 * i]), sy(X0[2 * i + 1]));
        }
        ctx.stroke();
        ctx.setLineDash([]);
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = dark;
        ctx.fillStyle = '#fff';
        for (let i = 0; i < nT; i++) {
          ctx.beginPath();
          ctx.arc(sx(X0[2 * i]), sy(X0[2 * i + 1]), 3.6, 0, 2 * Math.PI);
          ctx.fill();
          ctx.stroke();
        }
      }

      // current positions of tracked particles
      for (let i = 0; i < nT; i++) {
        const px = sx(X[2 * i]), py = sy(X[2 * i + 1]);
        ctx.beginPath();
        ctx.arc(px, py, 3.6, 0, 2 * Math.PI);
        ctx.fillStyle = dark;
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = '#fff';
        ctx.stroke();
      }
      // probe particle (index 0) — its numbers are in the table below
      ctx.beginPath();
      ctx.arc(sx(X[0]), sy(X[1]), 7, 0, 2 * Math.PI);
      ctx.strokeStyle = C.text;
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    drawRings();
    // mode hovered in the "mass per mode" chart: solid ring at 2 s_k plus its number
    if (hoverMode !== null && hoverMode < comps().length) {
      const c = comps()[hoverMode];
      const R = Math.max(8, (2 * c.s / (2 * VIEW)) * w);
      ctx.beginPath();
      ctx.arc(sx(c.mx), sy(c.my), R, 0, 2 * Math.PI);
      ctx.strokeStyle = '#000000';
      ctx.lineWidth = 4;
      ctx.stroke();
      ctx.font = '600 12px system-ui, sans-serif';
      ctx.textAlign = 'left';
      ctx.fillStyle = C.text;
      ctx.fillText(String(hoverMode + 1), sx(c.mx) + R * 0.75 + 4, sy(c.my) - R * 0.75 - 2);
    }
    return { k, tau };
  }

  /* ------------------------------------------------------------- timeline */
  const TL = { L: 64, R: 14 };
  function tlX(t, w) {
    return TL.L + (1 - t) * (w - TL.L - TL.R);
  }
  function drawTimeline() {
    const cv = $('cvTimeline');
    const { ctx, w, h } = fit(cv);
    ctx.clearRect(0, 0, w, h);
    const x = (t) => tlX(t, w);
    const x1 = x(1), x0 = x(0);

    // elapsed region
    ctx.fillStyle = hexA('#000000', 0.035);
    ctx.fillRect(x1, 2, x(S.clock) - x1, h - 20);

    // a(τ), b(τ) curves
    const cy0 = 40, ch = 32;
    ctx.lineWidth = 1.5;
    for (const [fn, col, dash] of [[(c) => c.a, '#5f5f5f', []], [(c) => c.b, '#a9a396', [4, 3]]]) {
      ctx.strokeStyle = col;
      ctx.setLineDash(dash);
      ctx.beginPath();
      for (let i = 0; i <= 200; i++) {
        const t = 1 - i / 200;
        const v = fn(DV.coeffs(t));
        const px = x(t), py = cy0 - v * ch;
        if (i === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      }
      ctx.stroke();
    }
    ctx.setLineDash([]);
    ctx.font = '11px system-ui, sans-serif';
    ctx.fillStyle = C.text2;
    ctx.textAlign = 'right';
    ctx.fillText('signal a(τ)', TL.L - 8, cy0 - 2);
    ctx.fillStyle = C.text3;
    ctx.fillText('noise b(τ)', TL.L - 8, cy0 - ch + 6);

    // DDPM ticks (1000 -> reads as a band)
    const yP = 50, yD = 66;
    ctx.fillStyle = C.text2;
    ctx.fillText('DDPM', TL.L - 8, yP + 4);
    ctx.fillText('DDIM', TL.L - 8, yD + 4);
    // 1000 steps are denser than the pixels: draw them as a solid band
    ctx.fillStyle = hexA(C.ddpm, 0.22);
    ctx.fillRect(x1, yP - 4, x0 - x1, 8);
    ctx.fillStyle = C.ddpm;
    ctx.fillRect(x1, yP - 4, x(S.clock) - x1, 8);
    ctx.fillStyle = C.text3;
    ctx.textAlign = 'left';
    ctx.font = '10px system-ui, sans-serif';
    ctx.fillText('1000 steps', x0 - 52, yP - 6);
    ctx.font = '11px system-ui, sans-serif';
    // DDIM ticks (very many steps: a band like DDPM's)
    if (ddim && ddim.nfe > 100) {
      ctx.fillStyle = hexA(C.ddim, 0.22);
      ctx.fillRect(x1, yD - 4, x0 - x1, 8);
      ctx.fillStyle = C.ddim;
      ctx.fillRect(x1, yD - 4, x(S.clock) - x1, 8);
      ctx.fillStyle = C.text3;
      ctx.textAlign = 'left';
      ctx.font = '10px system-ui, sans-serif';
      ctx.fillText(`${ddim.nfe} steps`, x0 - 52, yD + 15);
      ctx.font = '11px system-ui, sans-serif';
    } else if (ddim) {
      ctx.strokeStyle = hexA(C.ddim, 0.5);
      ctx.beginPath();
      ctx.moveTo(x1, yD);
      ctx.lineTo(x0, yD);
      ctx.stroke();
      const kD = stateIndex(ddim.taus, S.clock);
      for (let j = 0; j < ddim.taus.length; j++) {
        ctx.beginPath();
        ctx.arc(x(ddim.taus[j]), yD, j === kD ? 5 : 3.5, 0, 2 * Math.PI);
        ctx.fillStyle = j <= kD ? C.ddim : '#fff';
        ctx.fill();
        ctx.lineWidth = 1.5;
        ctx.strokeStyle = C.ddim;
        ctx.stroke();
      }
    }
    // axis
    const yA = h - 12;
    ctx.fillStyle = C.text3;
    ctx.textAlign = 'center';
    ctx.font = '10.5px system-ui, sans-serif';
    for (let i = 0; i <= 10; i++) {
      const t = 1 - i / 10;
      ctx.fillText(t.toFixed(1), x(t), yA + 8);
    }
    ctx.textAlign = 'right';
    ctx.fillText('τ', TL.L - 16, yA + 8);

    // playhead
    const xc = x(S.clock);
    ctx.strokeStyle = C.text;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(xc, 2);
    ctx.lineTo(xc, yA - 2);
    ctx.stroke();
    ctx.fillStyle = C.text;
    ctx.beginPath();
    ctx.moveTo(xc - 5, 0);
    ctx.lineTo(xc + 5, 0);
    ctx.lineTo(xc, 7);
    ctx.closePath();
    ctx.fill();
  }

  /* ---------------------------------------------------------- text output */
  const fmt = (v, d = 3) => (Math.abs(v) < 1e-12 ? '0' : v.toFixed(d)).replace('-', '−');
  const fmtE = (v) => (v < 1e-3 && v > 0 ? v.toExponential(2).replace('-', '−') : fmt(v, 4));
  const vec = (x, y) => `(${fmt(x, 2)}, ${fmt(y, 2)})`;
  const PLACEMENT_LABEL = { uniform: 'uniform', quadratic: 'quadratic', logsnr: 'log-SNR' };

  function stat(label, value, title) {
    return `<div${title ? ` title="${title}"` : ''}><dt>${label}</dt><dd>${value}</dd></div>`;
  }
  const TIP = {
    nfe: 'Predictor evaluations used so far / in total.',
    swd: 'Sliced Wasserstein-2 distance between the samples at this step and exact samples of p_τ at the same noise level (target samples noised to τ). At τ = 0 this is the distance to the target. Floor = the same distance between two independent exact sets.',
    ratio: 'SW₂ divided by the finite-sample floor at the same τ. About 1–1.3 is indistinguishable from exact sampling; single runs fluctuate by about ±0.03 in SW₂.',
    off: 'Samples farther than 3 standard deviations from every component of p_τ (|x − a·μ_k| > 3√(a²s_k² + b²)). "exact" = the same for exact p_τ samples: ≈1.1% at τ = 0, lower in between because noisy components overlap.',
    tv: 'Mode-mass error = ½ Σ |posterior mass of mode k − w_k| (total variation) at this step. Floor = the same for an independent exact set.',
  };
  function statsHTML(M, nfeTotal) {
    const muted = (s) => ` <span class="muted">${s}</span>`;
    const R = M.R;
    return (
      stat('NFE', `${M.k}` + muted(`/ ${nfeTotal}`), TIP.nfe) +
      stat('speed-up', String(Number((T_REF / nfeTotal).toFixed(1))) + '×') +
      stat('off-mode', (100 * M.off).toFixed(1) + '%' + muted(`(exact ${(100 * R.off).toFixed(1)}%)`), TIP.off) +
      stat(M.t > 0 ? 'SW₂ to p<sub>τ</sub>' : 'SW₂ to target', M.swd.toFixed(3) + muted(`(floor ${R.swd.toFixed(3)})`), TIP.swd) +
      stat('SW₂ ÷ floor', (M.swd / R.swd).toFixed(2) + '×', TIP.ratio) +
      stat('mode-mass error', (100 * M.tv).toFixed(1) + '%' + muted(`(floor ${(100 * R.tv).toFixed(1)}%)`), TIP.tv)
    );
  }
  let lastStatsTs = 0;
  /** Stats follow the current step. While playing they refresh ~8×/s (SW₂ needs sorting). */
  function renderStats(force) {
    if (!ref || !ddim) return;
    const now = performance.now();
    if (!force && S.playing && now - lastStatsTs < 120) return;
    lastStatsTs = now;
    $('statsDDPM').innerHTML = statsHTML(statsAt(ref, 'p'), T_REF);
    $('statsDDIM').innerHTML = statsHTML(statsAt(ddim, 'd'), ddim.nfe);
  }
  function renderText() {
    $('ddimDesc').textContent = `S = ${S.steps} · η = ${S.eta.toFixed(2)} · ${PLACEMENT_LABEL[S.placement]}`;
    $('noiseInfo').textContent = `same x₁ · noise draw #${S.noiseDraw}` + (S.eta === 0 ? ' (η = 0: DDIM unaffected)' : '');
  }

  /* ------------------------------------------------------- mass per mode */
  let modeGeom = null;
  let liveR = null, liveD = null; // posterior mass per mode at each panel's current state
  const modeCache = new Map();
  /** Posterior mass per mode of a run's state at the current clock, evaluated under p_τ of that state. */
  function liveModes(run, tag) {
    const k = stateIndex(run.taus, S.clock);
    const key = tag + k;
    if (!modeCache.has(key)) {
      if (modeCache.size > 3000) modeCache.clear();
      modeCache.set(key, { fr: DV.modeFractions(run.states[k], comps(), run.taus[k]), tau: run.taus[k] });
    }
    return modeCache.get(key);
  }
  function drawModes() {
    const cv = $('cvModes');
    const { ctx, w, h } = fit(cv);
    ctx.clearRect(0, 0, w, h);
    if (!ref || !ddim) return;
    liveR = liveModes(ref, 'p');
    liveD = liveModes(ddim, 'd');
    $('modeWhen').textContent = S.clock <= 0
      ? '(final samples, τ = 0)'
      : `(DDPM at τ = ${liveR.tau.toFixed(3)} · DDIM at τ = ${liveD.tau.toFixed(3)})`;
    const cps = comps();
    const K = cps.length;
    const M = { l: 40, r: 8, t: 8, b: 20 };
    const pw = w - M.l - M.r, ph = h - M.t - M.b;
    // keep the y-axis stable during playback: ~2x the largest weight, grown only if a bar exceeds it
    let vmax = 0;
    for (let k = 0; k < K; k++) vmax = Math.max(vmax, Math.min(1, 2 * cps[k].w), liveR.fr[k], liveD.fr[k]);
    const step = vmax > 0.5 ? 0.2 : vmax > 0.2 ? 0.1 : vmax > 0.1 ? 0.05 : 0.02;
    const ymax = Math.max(step, Math.ceil((vmax * 1.08) / step) * step);
    const Y = (v) => M.t + ph * (1 - v / ymax);
    const gw = pw / K;
    const bw = Math.max(2, Math.min(16, (gw - 8) / 2));
    modeGeom = { l: M.l, gw, K, t: M.t, b: h - M.b };

    // hovered group background
    if (hoverMode !== null && hoverMode < K) {
      ctx.fillStyle = hexA('#000000', 0.05);
      ctx.fillRect(M.l + gw * hoverMode, M.t, gw, ph);
    }
    // grid + y labels (percent)
    ctx.font = '10.5px system-ui, sans-serif';
    ctx.textAlign = 'right';
    ctx.lineWidth = 1;
    for (let v = 0; v <= ymax + 1e-9; v += step) {
      const py = Math.round(Y(v)) + 0.5;
      ctx.strokeStyle = v === 0 ? C.axis : C.grid;
      ctx.beginPath();
      ctx.moveTo(M.l, py);
      ctx.lineTo(w - M.r, py);
      ctx.stroke();
      ctx.fillStyle = C.text3;
      ctx.fillText(Math.round(v * 100) + '%', M.l - 6, py + 3.5);
    }
    // bars (rounded top, anchored to the baseline) + target tick
    const bar = (x, v, col) => {
      const y = Y(v), y0 = Y(0), r = Math.min(3, bw / 2, y0 - y);
      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.moveTo(x, y0);
      ctx.lineTo(x, y + r);
      ctx.quadraticCurveTo(x, y, x + r, y);
      ctx.lineTo(x + bw - r, y);
      ctx.quadraticCurveTo(x + bw, y, x + bw, y + r);
      ctx.lineTo(x + bw, y0);
      ctx.closePath();
      ctx.fill();
    };
    ctx.textAlign = 'center';
    const labelEvery = K > 16 ? 2 : 1;
    for (let k = 0; k < K; k++) {
      const cx = M.l + gw * (k + 0.5);
      bar(cx - bw - 1, liveR.fr[k], C.ddpm);
      bar(cx + 1, liveD.fr[k], C.ddim);
      ctx.strokeStyle = C.text;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - bw - 4, Y(cps[k].w));
      ctx.lineTo(cx + bw + 4, Y(cps[k].w));
      ctx.stroke();
      if (k % labelEvery === 0 || k === hoverMode) {
        ctx.fillStyle = k === hoverMode ? C.text : C.text3;
        ctx.fillText(String(k + 1), cx, h - 6);
      }
    }
  }
  function onModesHover(ev) {
    if (!modeGeom) return;
    const rect = $('cvModes').getBoundingClientRect();
    const mx = ev.clientX - rect.left;
    const k = Math.floor((mx - modeGeom.l) / modeGeom.gw);
    const next = k >= 0 && k < modeGeom.K ? k : null;
    const tip = $('modeTip');
    if (next === null) {
      if (hoverMode !== null) { hoverMode = null; drawAll(); }
      tip.hidden = true;
      return;
    }
    if (next !== hoverMode) { hoverMode = next; drawAll(); }
    const c = comps()[k];
    const pct = (v) => (100 * v).toFixed(1) + '%';
    tip.innerHTML =
      `<b>Mode ${k + 1}</b> · center (${fmt(c.mx, 2)}, ${fmt(c.my, 2)}) · s = ${c.s}<br>` +
      `target ${pct(c.w)} · <span class="swatch" style="--c:${C.ddpm}"></span>DDPM ${pct(liveR.fr[k])} · ` +
      `<span class="swatch" style="--c:${C.ddim}"></span>DDIM ${pct(liveD.fr[k])}`;
    tip.hidden = false;
    const tw = tip.offsetWidth;
    const cx = modeGeom.l + modeGeom.gw * (k + 0.5);
    tip.style.left = Math.min(rect.width - tw - 4, Math.max(4, cx - tw / 2)) + 'px';
    tip.style.top = '-6px';
  }

  /* --------------------------------------------------------- equation tables */
  // [key, KaTeX label, short note, highlight?, hover title]
  // Both tables have 8 coefficient rows + 4 probe rows, so the two columns line up row by row.
  // notes: plain text, or "$<tex>" for math, or "$<tex>|<text>" for math followed by text
  const DDIM_ROWS = [
    ['at', 'a_t', 'signal at t'], ['bt', 'b_t', 'noise at t'],
    ['as', 'a_s', 'signal at s'], ['bs', 'b_s', 'noise at s'],
    ['sig', '\\sigma_{t,s}', 'fresh noise'],
    ['dir', '\\sqrt{b_s^2-\\sigma^2}', '$\\text{reused }\\hat\\epsilon'],
    ['cx', 'a_s/a_t', '$\\times\\, x_t'],
    ['ce', 'g_{t,s}', '$\\times\\,\\hat\\epsilon|error gain', true, 'g = √(b_s² − σ²) − a_s·b_t/a_t: an error δ in ε̂ moves x_s by g·δ'],
    ['sep', 'probe particle'],
    ['px', 'x_t'], ['pe', '\\hat\\epsilon_t'], ['p0', '\\hat x_0'], ['pn', 'x_s'],
  ];
  const DDPM_ROWS = [
    ['abar', '\\bar\\alpha_t', ''], ['at', 'a_t', '$=\\sqrt{\\bar\\alpha_t}'], ['bt', 'b_t', '$=\\sqrt{1-\\bar\\alpha_t}'],
    ['alpha', '\\alpha_t', '$=\\bar\\alpha_t/\\bar\\alpha_{t-1}'], ['beta', '\\beta_t', '$=1-\\alpha_t'],
    ['sig', '\\sigma_t', 'fresh noise'],
    ['cx', '1/\\sqrt{\\alpha_t}', '$\\times\\, x_t'],
    ['ce', 'g_t', '$\\times\\,\\hat\\epsilon|error gain', true, 'g_t = −β_t / (√(1−ᾱ_t)·√α_t)'],
    ['sep', 'probe particle'],
    ['px', 'x_t'], ['pe', '\\hat\\epsilon_t'], ['p0', '\\hat x_0'], ['pn', 'x_{t-1}'],
  ];
  function tex(s) {
    if (window.katex) return window.katex.renderToString(s, { throwOnError: false });
    return s.replace(/\\/g, '');
  }
  function noteHTML(note) {
    if (note[0] !== '$') return note;
    const [m, txt] = note.slice(1).split('|');
    return tex(m) + (txt ? ` ${txt}` : '');
  }
  function buildTable(id, title, color, rows) {
    const t = $(id);
    let html =
      `<caption><span class="cap-title"><span class="swatch" style="--c:${color}"></span>${title}</span>` +
      `<span class="cap-step" data-k="step"></span></caption>` +
      '<colgroup><col class="c-l"><col class="c-v"></colgroup>';
    for (const [key, label, note, hl, title2] of rows) {
      if (key === 'sep') {
        html += `<tr class="sep"><td colspan="2">${label} <span class="probe-ring"></span></td></tr>`;
        continue;
      }
      html +=
        `<tr${hl ? ' class="hl"' : ''}${title2 ? ` title="${title2}"` : ''}>` +
        `<td class="l">${tex(label)}${note ? `<span class="n">${noteHTML(note)}</span>` : ''}</td>` +
        `<td class="v" data-k="${key}"></td></tr>`;
    }
    t.innerHTML = html;
  }
  function setCells(id, vals) {
    for (const el of $(id).querySelectorAll('[data-k]')) el.textContent = vals[el.dataset.k] ?? '';
  }
  function probe(run, k, c) {
    const x = run.states[k], x0 = run.x0hats[k], xn = run.states[k + 1];
    const ex = c.bt > 0 ? (x[0] - c.at * x0[0]) / c.bt : 0;
    const ey = c.bt > 0 ? (x[1] - c.at * x0[1]) / c.bt : 0;
    return { px: vec(x[0], x[1]), pe: vec(ex, ey), p0: vec(x0[0], x0[1]), pn: vec(xn[0], xn[1]) };
  }
  function renderEquations() {
    if (!ddim || !ref) return;
    // DDIM: the update that leaves the current state (or the last one, when finished)
    const kD = Math.min(stateIndex(ddim.taus, S.clock), ddim.nfe - 1);
    const t = ddim.taus[kD], s = ddim.taus[kD + 1];
    const c = DV.ddimCoeffs(t, s, S.eta);
    setCells('tblDDIM', Object.assign({
      step: `step ${kD + 1}/${ddim.nfe} · τ ${t.toFixed(3)} → ${s.toFixed(3)}`,
      at: fmt(c.at, 4), bt: fmt(c.bt, 4), as: fmt(c.as, 4), bs: fmt(c.bs, 4),
      sig: fmt(c.sigma, 4), dir: fmt(c.dir, 4), cx: fmt(c.cx, 4), ce: fmt(c.ce, 4),
    }, S.nTrack > 0 ? probe(ddim, kD, c) : {}));

    const kP = Math.min(stateIndex(ref.taus, S.clock), ref.nfe - 1);
    const tP = ref.taus[kP], sP = ref.taus[kP + 1];
    const p = DV.ddpmCoeffs(tP, sP);
    const iP = Math.round(tP * T_REF);
    setCells('tblDDPM', Object.assign({
      step: `step ${T_REF - iP + 1}/${T_REF} · t ${iP} → ${iP - 1}`,
      abar: fmtE(p.abar), at: fmt(p.at, 4), bt: fmt(p.bt, 4), beta: fmtE(p.beta), alpha: fmt(p.alpha, 5),
      sig: fmtE(p.sigma), cx: fmt(p.cx, 5), ce: fmt(p.ce, 4),
    }, S.nTrack > 0 ? probe(ref, kP, { at: p.at, bt: p.bt }) : {}));

    const jump = c.bt / c.at - c.bs / c.as;
    const T = (s) => tex(s);
    $('eqNote').innerHTML =
      `This DDIM step jumps the noise-to-signal ratio ${T('b/a')} from <b>${fmt(c.bt / c.at, 2)}</b> to <b>${fmt(c.bs / c.as, 2)}</b> (Δ = ${fmt(jump, 2)}). ` +
      `An error ${T('\\delta')} in ${T('\\hat\\epsilon')} moves ${T('x_s')} by ${T('g\\,\\delta')} = <b>${fmt(c.ce, 3)}</b>${T('\\,\\delta')}, ` +
      `while a single DDPM step has ${T('|g|')} = ${fmtE(Math.abs(p.ce))}. ` +
      (S.eta > 0
        ? `Here ${T('\\sigma')} = ${fmt(c.sigma, 3)} of fresh noise is added.`
        : `With ${T('\\eta = 0')} no noise is added, so the path is deterministic.`);
  }

  /* ---------------------------------------------------------------- draw */
  function drawAll() {
    if (!ref || !ddim) return;
    const a = drawPanel($('cvDDPM'), ref, C.ddpm, C.ddpmDark, false);
    const b = drawPanel($('cvDDIM'), ddim, C.ddim, C.ddimDark, true);
    $('tauDDPM').textContent = `τ = ${a.tau.toFixed(3)} · NFE ${a.k}/${T_REF}`;
    $('tauDDIM').textContent = `τ = ${b.tau.toFixed(3)} · NFE ${b.k}/${ddim.nfe}`;
    drawTimeline();
    renderEquations();
    drawModes();
    renderStats(!S.playing);
    if (ckptIndex() !== lastChartCi) drawChart();
  }

  /* ------------------------------------------------------------ playback */
  let lastTs = null;
  function setPlaying(on) {
    S.playing = on;
    $('btnPlay').textContent = on ? '❚❚ Pause' : '▶ Play';
    if (on) {
      if (S.clock <= 0) S.clock = 1;
      lastTs = null;
      requestAnimationFrame(tick);
    }
  }
  function tick(ts) {
    if (!S.playing) return;
    if (lastTs === null) lastTs = ts;
    const dt = Math.min(0.1, (ts - lastTs) / 1000);
    lastTs = ts;
    // slow down near the data end, where the structure forms (~7 s at 1x)
    S.clock -= dt * S.speed * 0.29 * (0.15 + S.clock);
    if (S.clock <= 0) {
      S.clock = 0;
      setPlaying(false);
    }
    drawAll();
    if (S.playing) requestAnimationFrame(tick);
  }
  function stepFwd() {
    setPlaying(false);
    const k = stateIndex(ddim.taus, S.clock);
    if (k < ddim.nfe) S.clock = ddim.taus[k + 1];
    drawAll();
  }
  function stepBack() {
    setPlaying(false);
    const k = stateIndex(ddim.taus, S.clock);
    if (Math.abs(ddim.taus[k] - S.clock) < 1e-12) S.clock = ddim.taus[Math.max(0, k - 1)];
    else S.clock = ddim.taus[k];
    drawAll();
  }

  /* -------------------------------------------------- cost-fidelity sweep */
  /*
   * The chart follows playback. Every sweep run is scored at these noise-level checkpoints (denser at
   * low noise, where samples change most): at checkpoint c, a run's state is its last state with τ_k ≥ c
   * (as in the panels) and is compared with exact samples of p_{τ_k}. The chart shows the checkpoint
   * nearest to the playback position from above; at τ = 0 this is the final-sample comparison.
   */
  const CKPT = [1, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.01, 0];
  // default: always the final samples (last checkpoint, τ = 0); with "Follow playback" on, the playback position
  const ckptIndex = () => (S.chartFollow ? stateIndex(CKPT, S.clock) : CKPT.length - 1);
  let sweep = null, sweepKey = '', sweepToken = 0, sweepTimer = null, hits = [], lastChartCi = -1;
  const sweepDeps = () => [S.dist, S.seed, effErrType(), S.lambda, S.placement, S.eta].join('|');

  function scheduleSweep() {
    const key = sweepDeps();
    if (key === sweepKey) {
      drawChart();
      return;
    }
    clearTimeout(sweepTimer);
    $('sweepStatus').textContent = 'Waiting for settings to settle…';
    sweepTimer = setTimeout(() => startSweep(key), 350);
  }

  function startSweep(key) {
    sweepKey = key;
    const token = ++sweepToken;
    const cps = comps();
    const pred = DV.makePredictor(cps, effErrType(), S.lambda, ERR_SEED);
    const etas = [0];
    if (S.eta > 0 && S.eta < 1) etas.push(S.eta);
    etas.push(1);
    const nC = CKPT.length;
    const perC = () => CKPT.map(() => []);
    const data = {
      placement: S.placement,
      done: false,
      series: etas.map((eta) => ({
        eta,
        name: `DDIM η = ${eta === 0 || eta === 1 ? eta : eta.toFixed(2)}`,
        color: eta === 0 ? C.ddim : eta === 1 ? C.eta1 : C.etacur,
        // vals[ci] = SW₂ per seed at checkpoint ci; at[ci] = which state (k, τ_k) was scored there
        pts: SWEEP_NFE.map((nfe) => ({ nfe, vals: perC(), at: [] })),
      })),
      ddpm: { vals: perC(), at: [] },
      floor: perC(),
    };
    sweep = data;
    const reps = [];
    for (let r = 0; r < SWEEP_R; r++) {
      const rep = {
        xT: DV.sampleGaussian(SWEEP_N, DV.hashSeed(S.seed, 100 + r)),
        tgt: DV.sampleTarget(cps, SWEEP_N, DV.hashSeed(S.seed, 200 + r)),
        tgtE: DV.sampleGaussian(SWEEP_N, DV.hashSeed(S.seed, 210 + r)),
        fl: DV.sampleTarget(cps, SWEEP_N, DV.hashSeed(S.seed, 300 + r)),
        flE: DV.sampleGaussian(SWEEP_N, DV.hashSeed(S.seed, 310 + r)),
        noisy: new Map(), // τ → exact p_τ samples (target noised to τ)
        init: null,       // SW₂ of x_1 (identical for every run of this seed)
      };
      rep.tgtAt = (t) => {
        const key = t.toFixed(6);
        if (!rep.noisy.has(key)) rep.noisy.set(key, t > 0 ? DV.noiseTo(rep.tgt, rep.tgtE, t) : rep.tgt);
        return rep.noisy.get(key);
      };
      reps.push(rep);
      CKPT.forEach((c, ci) => {
        const fl = c > 0 ? DV.noiseTo(rep.fl, rep.flE, c) : rep.fl;
        data.floor[ci].push(DV.slicedW2(fl, rep.tgtAt(c)));
      });
    }
    /** Score one finished run at every checkpoint; states shared by several checkpoints are scored once. */
    const ksFor = (taus) => CKPT.map((c) => stateIndex(taus, c));
    function score(out, taus, ks, r, target) {
      const rep = reps[r];
      const memo = {};
      ks.forEach((k, ci) => {
        if (!(k in memo)) {
          if (k === 0) memo[k] = rep.init ?? (rep.init = DV.slicedW2(out.kept[0], rep.tgtAt(taus[0])));
          else memo[k] = DV.slicedW2(out.kept[k], rep.tgtAt(taus[k]));
        }
        target.vals[ci].push(memo[k]);
        target.at[ci] = { k, t: taus[k], S: taus.length - 1 };
      });
    }
    const tasks = [];
    for (const nfe of SWEEP_NFE) {
      for (const se of data.series) {
        const pt = se.pts.find((p) => p.nfe === nfe);
        const taus = DV.makeTimesteps(nfe, data.placement);
        const ks = ksFor(taus);
        for (let r = 0; r < SWEEP_R; r++) {
          tasks.push({ cost: nfe + 4 * new Set(ks).size, run: () => {
            const out = DV.runSampler({ predictor: pred, taus, xT: reps[r].xT, method: 'ddim', eta: se.eta, noiseSeed: DV.hashSeed(S.seed, 400 + r, nfe), keep: ks });
            score(out, taus, ks, r, pt);
          } });
        }
      }
    }
    const tausRef = DV.makeTimesteps(T_REF, 'uniform');
    const ksRef = ksFor(tausRef);
    for (let r = 0; r < SWEEP_R; r++) {
      tasks.push({ cost: T_REF + 4 * nC, run: () => {
        const out = DV.runSampler({ predictor: pred, taus: tausRef, xT: reps[r].xT, method: 'ddpm', noiseSeed: DV.hashSeed(S.seed, 500 + r), keep: ksRef });
        score(out, tausRef, ksRef, r, data.ddpm);
      } });
    }
    const totalCost = tasks.reduce((a, t) => a + t.cost, 0);
    let done = 0, i = 0;
    const t0 = performance.now();
    function work() {
      if (token !== sweepToken) return;
      const start = performance.now();
      while (i < tasks.length && performance.now() - start < 30) {
        tasks[i].run();
        done += tasks[i].cost;
        i++;
      }
      drawChart();
      if (i < tasks.length) {
        $('sweepStatus').textContent = `Computing sweep… ${Math.round((100 * done) / totalCost)}%`;
        setTimeout(work, 0);
      } else {
        data.done = true;
        drawChart(); // now with the comparison against DDPM
        $('sweepStatus').textContent = `Sweep finished in ${((performance.now() - t0) / 1000).toFixed(1)} s (${tasks.length} runs, each scored at ${nC} noise levels). Hover a point for values.`;
        renderSweepTable();
      }
    }
    $('sweepTable').innerHTML = '';
    work();
  }

  const meanSd = (a) => {
    const m = a.reduce((x, y) => x + y, 0) / a.length;
    const v = a.reduce((x, y) => x + (y - m) * (y - m), 0) / Math.max(1, a.length - 1);
    return { m, sd: Math.sqrt(v) };
  };

  /** A run "reaches the DDPM level" when its mean SW₂ is within 25% of DDPM's (or of the floor, if DDPM got below it). */
  const LEVEL_TOL = 1.25;
  const Y_CAP = 2; // SW₂ above this is clipped: one S = 1 outlier (up to ~25) would flatten everything else
  function ddpmLevel(ci) {
    if (!sweep.ddpm.vals[ci].length) return null;
    const d = meanSd(sweep.ddpm.vals[ci]);
    const floor = sweep.floor[ci].length ? meanSd(sweep.floor[ci]).m : 0;
    return { m: d.m, sd: d.sd, top: LEVEL_TOL * Math.max(d.m, floor) };
  }
  /** First tested NFE whose mean SW₂ is at the DDPM level, or null. */
  const firstAtLevel = (se, ci, top) => se.pts.find((p) => p.vals[ci].length && meanSd(p.vals[ci]).m <= top) || null;

  /** Summary above the chart. Always about the final samples, also while the chart follows playback. */
  function renderVerdict() {
    const el = $('chartVerdict'), ci = CKPT.length - 1;
    if (!sweep.done) { el.innerHTML = '<p class="hint">Comparing with DDPM once the sweep finishes…</p>'; return; }
    const lv = ddpmLevel(ci);
    el.innerHTML = sweep.series.map((se) => {
      const p = firstAtLevel(se, ci, lv.top);
      let big, txt;
      if (p) {
        const x = T_REF / p.nfe;
        big = x > 1 ? `${x.toFixed(x < 10 && x % 1 ? 1 : 0)}× fewer` : 'no saving';
        txt = `matches DDPM at ${p.nfe} NFE`;
      } else {
        const best = Math.min(...se.pts.map((q) => meanSd(q.vals[ci]).m));
        big = 'never matches';
        txt = `best SW₂ ${best.toFixed(2)} is ${(best / lv.m).toFixed(1)}× DDPM’s`;
      }
      return `<div style="--c:${se.color}"><span>${se.name}</span><b>${big}</b><span>${txt}</span></div>`;
    }).join('');
  }

  function renderLegend() {
    if (!sweep) return;
    let html = '';
    for (const se of sweep.series) html += `<span><i class="dot" style="--c:${se.color}"></i>${se.name}</span>`;
    html += `<span><i class="dot" style="--c:${C.ddpm}"></i>DDPM 1000 steps (line: its SW₂)</span>`;
    html += `<span><i class="zone"></i>DDPM level (within 25%)</span>`;
    // rings are drawn for the final samples only, not while the chart follows playback
    if (CKPT[ckptIndex()] === 0) html += `<span><i class="ring"></i>first tested NFE at DDPM level</span>`;
    html += `<span><i class="dash" style="--c:${C.floor}"></i>finite-sample floor</span>`;
    html += `<span><i class="dash" style="--c:${C.ddim}"></i>current S</span>`;
    $('legend').innerHTML = html;
  }

  function drawChart() {
    const cv = $('cvChart');
    const { ctx, w, h } = fit(cv);
    ctx.clearRect(0, 0, w, h);
    hits = [];
    if (!sweep) return;
    renderLegend();
    const ci = ckptIndex();
    lastChartCi = ci;
    const cT = CKPT[ci];
    $('chartWhen').textContent = cT > 0 ? `(states at τ ≈ ${cT}, vs p_τ)` : '(final samples)';
    const big = w >= 720; // larger type and marks when the chart has room (readable on a projector)
    const u = big ? 1.3 : 1;
    const M = big ? { l: 64, r: 20, t: 18, b: 50 } : { l: 50, r: 16, t: 14, b: 38 };
    const floor = sweep.floor[ci].length ? meanSd(sweep.floor[ci]).m : 0.1;

    // y range (log) over ALL checkpoints, so the axis stays still during playback
    let lo = Infinity, hi = 0;
    for (const fl of sweep.floor) if (fl.length) { const m = meanSd(fl).m; lo = Math.min(lo, m); hi = Math.max(hi, m); }
    for (const se of sweep.series)
      for (const p of se.pts)
        for (const v of p.vals)
          if (v.length) {
            const { m, sd } = meanSd(v);
            lo = Math.min(lo, Math.max(m - sd, m * 0.6));
            hi = Math.max(hi, m + sd);
          }
    for (const v of sweep.ddpm.vals) if (v.length) lo = Math.min(lo, meanSd(v).m);
    if (!isFinite(lo)) { lo = 0.1; hi = 1; }
    lo = Math.log10(lo * 0.85);
    hi = Math.log10(Math.max(Math.min(hi * 1.15, Y_CAP), Math.pow(10, lo) * 4));
    const X = (n) => M.l + (Math.log10(n) / 3) * (w - M.l - M.r);
    const Y = (v) => M.t + (1 - (Math.log10(v) - lo) / (hi - lo)) * (h - M.t - M.b);

    // grid + ticks
    ctx.font = `${big ? 14 : 11}px system-ui, sans-serif`;
    ctx.lineWidth = 1;
    ctx.strokeStyle = C.grid;
    ctx.fillStyle = C.text3;
    ctx.textAlign = 'center';
    for (const n of [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000]) {
      const px = Math.round(X(n)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(px, M.t);
      ctx.lineTo(px, h - M.b);
      ctx.stroke();
      ctx.fillText(String(n), px, h - M.b + 14 * u);
    }
    ctx.fillStyle = C.text2;
    ctx.fillText('NFE (predictor evaluations, log scale)', M.l + (w - M.l - M.r) / 2, h - 6);
    ctx.textAlign = 'right';
    ctx.fillStyle = C.text3;
    for (const v of [0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 1, 2, 3, 5]) {
      const lv = Math.log10(v);
      if (lv < lo || lv > hi) continue;
      const py = Math.round(Y(v)) + 0.5;
      ctx.beginPath();
      ctx.moveTo(M.l, py);
      ctx.lineTo(w - M.r, py);
      ctx.stroke();
      ctx.fillText(String(v), M.l - 6 * u, py + 4 * u);
    }
    ctx.save();
    ctx.translate(13 * u, M.t + (h - M.t - M.b) / 2);
    ctx.rotate(-Math.PI / 2);
    ctx.textAlign = 'center';
    ctx.fillStyle = C.text2;
    ctx.fillText(cT > 0 ? 'SW₂ to p_τ (log)' : 'SW₂ to target (log)', 0, 0);
    ctx.restore();

    // DDPM level: shaded zone (at least as good as DDPM, within 25%) and a line at DDPM's SW₂ across all NFE
    const lv = ddpmLevel(ci);
    if (lv) {
      ctx.fillStyle = 'rgba(37,125,224,0.10)';
      ctx.fillRect(M.l, Y(lv.top), w - M.l - M.r, h - M.b - Y(lv.top));
      ctx.strokeStyle = C.ddpm;
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(M.l, Y(lv.m));
      ctx.lineTo(w - M.r, Y(lv.m));
      ctx.stroke();
      ctx.fillStyle = C.ddpmDark;
      ctx.textAlign = 'left';
      ctx.fillText(`DDPM ${lv.m.toFixed(2)}`, M.l + 6, Y(lv.top) - 5);
    }

    // floor
    if (sweep.floor[ci].length) {
      ctx.setLineDash([5, 4]);
      ctx.strokeStyle = C.floor;
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.moveTo(M.l, Y(floor));
      ctx.lineTo(w - M.r, Y(floor));
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = C.text2;
      ctx.textAlign = 'left';
      ctx.fillText('finite-sample floor', M.l + 6, Math.max(Y(floor), lv ? Y(lv.m) : 0) + 14 * u);
    }
    // current S marker
    ctx.setLineDash([2, 3]);
    ctx.strokeStyle = C.ddim;
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(X(S.steps), M.t);
    ctx.lineTo(X(S.steps), h - M.b);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = C.text2;
    ctx.textAlign = X(S.steps) > w - 90 ? 'right' : 'left';
    ctx.fillText(`S = ${S.steps}`, X(S.steps) + (ctx.textAlign === 'right' ? -5 : 5), M.t + 10 * u);

    // series (clipped to the plot: values above Y_CAP are marked with an arrow below)
    for (const se of sweep.series) {
      ctx.save();
      ctx.beginPath();
      ctx.rect(M.l - 6, M.t, w - M.l - M.r + 12, h - M.t - M.b);
      ctx.clip();
      const pts = se.pts
        .filter((p) => p.vals[ci].length)
        .map((p) => Object.assign({ nfe: p.nfe, n: p.vals[ci].length, at: p.at[ci] }, meanSd(p.vals[ci])));
      ctx.strokeStyle = se.color;
      ctx.lineWidth = 2 * u;
      ctx.lineJoin = 'round';
      ctx.beginPath();
      pts.forEach((p, j) => (j ? ctx.lineTo(X(p.nfe), Y(p.m)) : ctx.moveTo(X(p.nfe), Y(p.m))));
      ctx.stroke();
      ctx.lineWidth = 1;
      for (const p of pts) {
        if (p.n > 1 && p.sd > 0) {
          const y1 = Y(Math.max(p.m - p.sd, Math.pow(10, lo))), y2 = Y(p.m + p.sd);
          ctx.beginPath();
          ctx.moveTo(X(p.nfe), y1);
          ctx.lineTo(X(p.nfe), y2);
          ctx.moveTo(X(p.nfe) - 3, y1); ctx.lineTo(X(p.nfe) + 3, y1);
          ctx.moveTo(X(p.nfe) - 3, y2); ctx.lineTo(X(p.nfe) + 3, y2);
          ctx.stroke();
        }
      }
      ctx.restore();
      const hit = cT === 0 && lv && sweep.done ? firstAtLevel(se, ci, lv.top) : null;
      for (const p of pts) {
        if (Math.log10(p.m) > hi) {
          const px = X(p.nfe);
          ctx.fillStyle = se.color;
          ctx.beginPath();
          ctx.moveTo(px, M.t); ctx.lineTo(px + 5, M.t + 8); ctx.lineTo(px - 5, M.t + 8);
          ctx.closePath();
          ctx.fill();
          if (se === sweep.series[0]) { // at S = 1 every η gives the same samples, so one label is enough
            ctx.fillStyle = C.text2;
            ctx.textAlign = 'left';
            ctx.fillText(p.m.toFixed(1), px + 3, M.t + 8 + 13 * u);
          }
          hits.push({ x: px, y: M.t + 4, name: se.name, color: se.color, nfe: p.nfe, m: p.m, sd: p.sd, n: p.n, at: p.at, floor });
          continue;
        }
        if (hit && hit.nfe === p.nfe) { // first point at the DDPM level
          ctx.beginPath();
          ctx.arc(X(p.nfe), Y(p.m), 8 * u, 0, 2 * Math.PI);
          ctx.strokeStyle = se.color;
          ctx.lineWidth = 2;
          ctx.stroke();
        }
        ctx.beginPath();
        ctx.arc(X(p.nfe), Y(p.m), 4 * u, 0, 2 * Math.PI);
        if (p.at && p.at.k === 0) {
          // run has not taken a step yet at this τ: still the initial noise (trivially ≈ p_1)
          ctx.fillStyle = '#fff';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = se.color;
        } else {
          ctx.fillStyle = se.color;
          ctx.fill();
          ctx.lineWidth = 1.5;
          ctx.strokeStyle = '#fff';
        }
        ctx.stroke();
        hits.push({ x: X(p.nfe), y: Y(p.m), name: se.name, color: se.color, nfe: p.nfe, m: p.m, sd: p.sd, n: p.n, at: p.at, floor });
      }
    }
    // DDPM reference (diamond)
    if (sweep.ddpm.vals[ci].length) {
      const { m, sd } = meanSd(sweep.ddpm.vals[ci]);
      const px = X(T_REF), py = Y(m);
      ctx.beginPath();
      ctx.moveTo(px, py - 6 * u); ctx.lineTo(px + 6 * u, py); ctx.lineTo(px, py + 6 * u); ctx.lineTo(px - 6 * u, py);
      ctx.closePath();
      ctx.fillStyle = C.ddpm;
      ctx.fill();
      ctx.strokeStyle = '#fff';
      ctx.lineWidth = 1.5;
      ctx.stroke();
      hits.push({ x: px, y: py, name: 'DDPM 1000 steps', color: C.ddpm, nfe: T_REF, m, sd, n: sweep.ddpm.vals[ci].length, at: sweep.ddpm.at[ci], floor });
    }
    renderVerdict();
    if (sweep.done) renderSweepTable();
  }

  let tableCi = -1, tableSweep = null;
  function renderSweepTable() {
    if (!sweep || !sweep.done) return;
    const ci = ckptIndex();
    if (ci === tableCi && sweep === tableSweep) return;
    tableCi = ci;
    tableSweep = sweep;
    const floor = meanSd(sweep.floor[ci]).m;
    const when = CKPT[ci] > 0 ? `states at τ ≈ ${CKPT[ci]} vs p_τ` : 'final samples vs target';
    let html = `<p class="hint">SW₂, mean ± sd over ${SWEEP_R} seeds · ${when}</p>`;
    html += '<table><tr><th>NFE</th>' + sweep.series.map((s) => `<th>${s.name}</th>`).join('') + '</tr>';
    for (const nfe of SWEEP_NFE) {
      html += `<tr><td>${nfe}</td>`;
      for (const se of sweep.series) {
        const p = se.pts.find((q) => q.nfe === nfe);
        const { m, sd } = meanSd(p.vals[ci]);
        html += `<td>${m.toFixed(3)} ± ${sd.toFixed(3)}</td>`;
      }
      html += '</tr>';
    }
    const d = meanSd(sweep.ddpm.vals[ci]);
    html += `<tr><td colspan="${sweep.series.length + 1}" style="text-align:left">DDPM (1000): ${d.m.toFixed(3)} ± ${d.sd.toFixed(3)} · finite-sample floor: ${floor.toFixed(3)}</td></tr></table>`;
    $('sweepTable').innerHTML = html;
  }

  function onChartHover(ev) {
    const tip = $('tooltip');
    const rect = $('cvChart').getBoundingClientRect();
    const mx = ev.clientX - rect.left, my = ev.clientY - rect.top;
    let best = null, bd = 22 * 22;
    for (const p of hits) {
      const d = (p.x - mx) ** 2 + (p.y - my) ** 2;
      if (d < bd) { bd = d; best = p; }
    }
    if (!best) { tip.hidden = true; return; }
    const at = best.at;
    const stateTxt = at
      ? at.k === at.S ? 'final state' : at.k === 0 ? 'initial noise (no step taken yet)' : `state after step ${at.k}/${at.S}, τ = ${at.t.toFixed(3)}`
      : '';
    tip.innerHTML =
      `<span class="swatch" style="--c:${best.color}"></span><b>${best.name}</b><br>` +
      `NFE ${best.nfe} · SW₂ ${best.m.toFixed(3)} ± ${best.sd.toFixed(3)}<br>` +
      (stateTxt ? `<span style="color:${C.text2}">${stateTxt}</span><br>` : '') +
      `<span style="color:${C.text3}">${(best.m / best.floor).toFixed(2)}× the floor · ${best.n} seed${best.n > 1 ? 's' : ''}</span>`;
    tip.hidden = false;
    const tw = tip.offsetWidth;
    tip.style.left = Math.min(rect.width - tw - 4, Math.max(4, best.x + 12)) + 'px';
    tip.style.top = Math.max(0, best.y - 64) + 'px';
  }

  /* ----------------------------------------------------------- experiments */
  const EXPERIMENTS = [
    {
      title: 'One evaluation is not enough',
      text: 'With S = 1, DDIM returns x̂₀ = E[x₀ | x₁] directly. That is the posterior mean given almost pure noise, so nearly every sample lands at the data mean. Add steps and the samples spread out to the modes.',
      base: { dist: 'ring8', eta: 0, placement: 'uniform', lambda: 0 },
      variants: [['S = 1', { steps: 1 }], ['S = 3', { steps: 3 }], ['S = 10', { steps: 10 }]],
    },
    {
      title: '50–100× fewer evaluations',
      text: 'With the exact predictor, deterministic DDIM gets close to the 1000-step DDPM reference with only 10–20 steps on the ring. At S = 5, many samples still sit between modes. Compare the SW₂ and off-mode % under the two panels.',
      base: { dist: 'ring8', eta: 0, placement: 'uniform', lambda: 0 },
      variants: [['S = 5', { steps: 5 }], ['S = 10', { steps: 10 }], ['S = 20', { steps: 20 }]],
    },
    {
      title: 'Where to spend the steps',
      text: 'With 5 steps on the ring, quadratic spacing puts more steps near the low-noise end and gives sharper modes than uniform spacing. Uniform log-SNR spacing wastes two of its five steps below τ = 0.04, where samples barely move. Watch the orange dots on the timeline.',
      base: { dist: 'ring8', steps: 5, eta: 0, lambda: 0 },
      variants: [['uniform', { placement: 'uniform' }], ['quadratic', { placement: 'quadratic' }], ['log-SNR', { placement: 'logsnr' }]],
    },
    {
      title: 'Fresh noise costs accuracy at small budgets',
      text: 'On the spiral with 10 steps, η = 0 beats η = 1. Every step replaces x₀ by its mean x̂₀ and loses some variance, so samples drift toward the center and the inner modes get too many. With η = 1 the loss per step is larger. On the chart the η = 1 curve sits above η = 0 at small NFE.',
      base: { dist: 'spiral', steps: 10, placement: 'uniform', lambda: 0 },
      variants: [['η = 0', { eta: 0 }], ['η = 0.5', { eta: 0.5 }], ['η = 1', { eta: 1 }]],
    },
    {
      title: 'An imperfect predictor: noise as a corrector',
      text: 'With a smooth predictor error (λ = 0.3), deterministic DDIM carries the bias all the way to the data, and more steps do not fix it: the η = 0 curve flattens far above the floor. With η = 1, the injected noise lets later steps correct earlier mistakes, so the damage is much smaller.',
      base: { dist: 'ring8', steps: 50, placement: 'uniform', errType: 'field' },
      variants: [['exact, η = 0', { lambda: 0, eta: 0 }], ['λ = 0.3, η = 0', { lambda: 0.3, eta: 0 }], ['λ = 0.3, η = 0, S = 1000', { lambda: 0.3, eta: 0, steps: 1000 }], ['λ = 0.3, η = 1', { lambda: 0.3, eta: 1 }]],
    },
    {
      title: 'Systematic over- and underestimation',
      text: 'Scaling ε̂ by (1 ± λ) is a global bias. Overestimating the noise removes too much: the whole cloud contracts toward the center and piles onto the inner modes. Underestimating leaves noise in: the cloud expands past the outer modes. With η = 1, much of the damage disappears.',
      base: { dist: 'grid', steps: 50, placement: 'uniform', eta: 0 },
      variants: [['exact', { lambda: 0 }], ['over, λ = 0.3', { errType: 'over', lambda: 0.3 }], ['over, η = 1', { errType: 'over', lambda: 0.3, eta: 1 }], ['under, λ = 0.3', { errType: 'under', lambda: 0.3 }], ['under, η = 1', { errType: 'under', lambda: 0.3, eta: 1 }]],
    },
  ];

  function buildExperiments() {
    const grid = $('expGrid');
    EXPERIMENTS.forEach((ex, n) => {
      const card = document.createElement('div');
      card.className = 'exp';
      card.innerHTML = `<h3>${n + 1} · ${ex.title}</h3><p>${ex.text}</p><div class="btns"></div>`;
      const btns = card.querySelector('.btns');
      for (const [label, set] of ex.variants) {
        const b = document.createElement('button');
        b.className = 'btn small';
        b.type = 'button';
        b.textContent = label;
        b.addEventListener('click', () => {
          document.querySelectorAll('.exp .btn.active').forEach((x) => x.classList.remove('active'));
          b.classList.add('active');
          Object.assign(S, ex.base, set);
          syncControls();
          update('all');
          S.clock = 1;
          setPlaying(true);
          document.querySelector('.stage').scrollIntoView({ behavior: 'smooth', block: 'start' });
        });
        btns.appendChild(b);
      }
      grid.appendChild(card);
    });
  }

  /* -------------------------------------------------------------- controls */
  function syncControls() {
    $('dist').value = S.dist;
    $('nsamp').value = String(S.N);
    $('seed').value = String(S.seed);
    $('steps').value = String(stepIndex(S.steps));
    $('eta').value = String(S.eta);
    $('placement').value = S.placement;
    $('errType').value = S.errType;
    $('lambda').value = String(S.lambda);
    $('ntrack').value = String(S.nTrack);
    $('showX0').checked = S.showX0;
    $('showHeat').checked = S.showHeat;
    syncOutputs();
  }
  function syncOutputs() {
    $('stepsOut').textContent = S.steps;
    $('etaOut').textContent = S.eta.toFixed(2);
    $('lamOut').textContent = S.lambda.toFixed(2);
    $('trackOut').textContent = S.nTrack;
  }

  function bindControls() {
    const sel = $('dist');
    for (const [k, d] of Object.entries(DV.DISTRIBUTIONS)) {
      const o = document.createElement('option');
      o.value = k;
      o.textContent = d.label;
      sel.appendChild(o);
    }
    let refTimer = null;
    const deferAll = () => {
      // DDPM reference is ~10x more expensive: debounce it while a slider is dragged
      clearTimeout(refTimer);
      refTimer = setTimeout(() => update('all'), 120);
    };
    sel.addEventListener('change', () => { S.dist = sel.value; update('all'); });
    $('nsamp').addEventListener('change', (e) => { S.N = +e.target.value; update('all'); });
    $('seed').addEventListener('change', (e) => { S.seed = Math.max(0, Math.floor(+e.target.value || 0)); S.noiseDraw = 0; update('all'); });
    $('reseed').addEventListener('click', () => { S.seed = (S.seed + 1) % 100000; S.noiseDraw = 0; $('seed').value = S.seed; update('all'); });
    $('renoise').addEventListener('click', () => { S.noiseDraw++; update('all'); });
    let stepsTimer = null;
    $('steps').addEventListener('input', (e) => {
      S.steps = STEP_STOPS[+e.target.value];
      syncOutputs();
      clearTimeout(stepsTimer);
      // small S: recompute while dragging; large S: wait until the slider settles
      if (S.steps <= 100) update('ddim');
      else stepsTimer = setTimeout(() => update('ddim'), 180);
    });
    $('eta').addEventListener('input', (e) => { S.eta = +e.target.value; syncOutputs(); update('ddim'); });
    $('placement').addEventListener('change', (e) => { S.placement = e.target.value; update('ddim'); });
    $('errType').addEventListener('change', (e) => { S.errType = e.target.value; update('all'); });
    $('lambda').addEventListener('input', (e) => { S.lambda = +e.target.value; syncOutputs(); deferAll(); });
    $('ntrack').addEventListener('input', (e) => { S.nTrack = +e.target.value; syncOutputs(); renderEquationsVisibility(); drawAll(); });
    $('showX0').addEventListener('change', (e) => { S.showX0 = e.target.checked; drawAll(); });
    $('showHeat').addEventListener('change', (e) => { S.showHeat = e.target.checked; drawAll(); });
    $('chartFollow').addEventListener('change', (e) => { S.chartFollow = e.target.checked; drawChart(); });
    $('speed').addEventListener('change', (e) => { S.speed = +e.target.value; });

    $('btnPlay').addEventListener('click', () => setPlaying(!S.playing));
    $('btnReset').addEventListener('click', () => { setPlaying(false); S.clock = 1; drawAll(); });
    $('btnEnd').addEventListener('click', () => { setPlaying(false); S.clock = 0; drawAll(); });
    $('btnFwd').addEventListener('click', stepFwd);
    $('btnBack').addEventListener('click', stepBack);

    // timeline scrubbing
    const tl = $('cvTimeline');
    const scrub = (ev) => {
      const rect = tl.getBoundingClientRect();
      const w = rect.width;
      const t = 1 - (ev.clientX - rect.left - TL.L) / (w - TL.L - TL.R);
      S.clock = Math.min(1, Math.max(0, t));
      drawAll();
    };
    tl.addEventListener('pointerdown', (ev) => { setPlaying(false); tl.setPointerCapture(ev.pointerId); scrub(ev); });
    tl.addEventListener('pointermove', (ev) => { if (ev.buttons) scrub(ev); });

    $('cvModes').addEventListener('pointermove', onModesHover);
    $('cvModes').addEventListener('pointerleave', () => {
      $('modeTip').hidden = true;
      if (hoverMode !== null) { hoverMode = null; drawAll(); }
    });
    $('cvChart').addEventListener('pointermove', onChartHover);
    $('cvChart').addEventListener('pointerleave', () => { $('tooltip').hidden = true; });

    document.addEventListener('keydown', (ev) => {
      const tag = (ev.target && ev.target.tagName) || '';
      if (/INPUT|SELECT|TEXTAREA|BUTTON/.test(tag)) return;
      if (ev.key === ' ') { ev.preventDefault(); setPlaying(!S.playing); }
      else if (ev.key === 'ArrowRight') stepFwd();
      else if (ev.key === 'ArrowLeft') stepBack();
    });

    const ro = new ResizeObserver(() => { drawAll(); drawChart(); });
    ro.observe($('cvDDPM'));
    ro.observe($('cvChart'));
    ro.observe($('cvTimeline'));
    ro.observe($('cvModes'));
  }
  function renderEquationsVisibility() {
    for (const id of ['tblDDIM', 'tblDDPM'])
      $(id).querySelectorAll('tr.sep, tr.sep ~ tr').forEach((tr) => (tr.style.display = S.nTrack > 0 ? '' : 'none'));
  }

  /* ------------------------------------------------------------------ init */
  function init() {
    buildExperiments();
    if (window.renderMathInElement) {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: '$$', right: '$$', display: true },
          { left: '$', right: '$', display: false },
        ],
        throwOnError: false,
      });
    }
    buildTable('tblDDIM', 'DDIM update  t → s', C.ddim, DDIM_ROWS);
    buildTable('tblDDPM', 'DDPM update at the same τ', C.ddpm, DDPM_ROWS);
    // optional URL presets, e.g. ?dist=unbalanced&steps=40&eta=1&placement=logsnr&lambda=0.3&err=field&seed=2
    const q = new URLSearchParams(location.search);
    if (q.has('dist') && DV.DISTRIBUTIONS[q.get('dist')]) S.dist = q.get('dist');
    if (['uniform', 'quadratic', 'logsnr'].includes(q.get('placement'))) S.placement = q.get('placement');
    if (['field', 'over', 'under'].includes(q.get('err'))) S.errType = q.get('err');
    const num = (k, lo, hi) => (q.has(k) && isFinite(+q.get(k)) ? Math.min(hi, Math.max(lo, +q.get(k))) : null);
    S.steps = Math.round(num('steps', 1, 1000) ?? S.steps);
    S.eta = num('eta', 0, 1) ?? S.eta;
    S.lambda = num('lambda', 0, 0.5) ?? S.lambda;
    S.seed = Math.round(num('seed', 0, 99999) ?? S.seed);
    if ([500, 1000, 2000].includes(+q.get('n'))) S.N = +q.get('n');
    bindControls();
    syncControls();
    renderEquationsVisibility();
    // ?end shows the final samples without autoplay (handy for screenshots)
    // ?t=0.4 opens paused at that noise level
    const tq = num('t', 0, 1);
    const atEnd = /[?&]end\b/.test(location.search) || tq !== null;
    S.clock = tq !== null ? tq : atEnd ? 0 : 1;
    update('all');
    if (!atEnd) setTimeout(() => setPlaying(true), 400);
  }

  if (document.readyState === 'loading') document.addEventListener('DOMContentLoaded', init);
  else init();
})();
