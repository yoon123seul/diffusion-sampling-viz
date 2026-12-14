# Visualizing the Speed–Fidelity Trade-off in Diffusion Sampling

An interactive comparison of **DDPM** and **DDIM** sampling on two-dimensional Gaussian-mixture distributions.

- **Live site:** https://yoon123seul.github.io/diffusion-sampling-viz/
- **Source code:** https://github.com/yoon123seul/diffusion-sampling-viz
- Course: Mathematical Principles of Diffusion Models (Fall 2026), project by 2024-28573 임민택

The page runs fully in the browser (plain HTML/CSS/JavaScript + Canvas; KaTeX from a CDN for equations). It needs no build step, no installation and no login.

---

## 1. Topic and mathematical background

**Question.** How do step count, sampling stochasticity η, timestep placement and predictor error affect computational cost (NFE) and distribution fidelity?

### Forward process
Continuous time τ ∈ [0, 1], variance preserving:

$$x_\tau = a_\tau x_0 + b_\tau \epsilon,\qquad a_\tau^2+b_\tau^2=1,\qquad \epsilon\sim\mathcal N(0,I)$$

with $a_\tau^2=\bar\alpha(\tau)=\exp(-\beta_{\min}\tau-\tfrac12(\beta_{\max}-\beta_{\min})\tau^2)$, β_min = 0.1, β_max = 20.
On the grid τ_i = i/1000 this gives the linear DDPM schedule β_1 ≈ 1e-4 to β_1000 ≈ 0.02.

### Exact noise predictor (no neural network)
For a target $p_0=\sum_k w_k\,\mathcal N(\mu_k, s_k^2 I)$, every noisy marginal is again a Gaussian mixture,
$p_\tau=\sum_k w_k\,\mathcal N(a_\tau\mu_k,\ v_k I)$ with $v_k=a_\tau^2 s_k^2+b_\tau^2$. The optimal (minimum-MSE) noise predictor is therefore available in closed form:

$$\epsilon^*(x,\tau)=\mathbb E[\epsilon\mid x_\tau=x]=-b_\tau\nabla_x\log p_\tau(x)=b_\tau\sum_k r_k(x)\frac{x-a_\tau\mu_k}{v_k}$$

where $r_k$ are the posterior component responsibilities. Both samplers use the same predictor $\hat\epsilon$, optionally perturbed:

| Error type | Predictor |
|---|---|
| smooth random field | $\hat\epsilon=\epsilon^*+\lambda\,e(x,\tau)$, with $e$ a fixed sum of 8 random Fourier features, $\mathbb E\lvert e\rvert^2\approx1$ |
| overestimate | $\hat\epsilon=(1+\lambda)\epsilon^*$ |
| underestimate | $\hat\epsilon=(1-\lambda)\epsilon^*$ |

### Samplers
**DDPM** (adjacent steps t → t−1, α_t = ᾱ_t/ᾱ_{t−1}, β_t = 1−α_t):

$$x_{t-1}=\frac{1}{\sqrt{\alpha_t}}\Big(x_t-\frac{\beta_t}{\sqrt{1-\bar\alpha_t}}\hat\epsilon_t\Big)+\sigma_t z,\qquad \sigma_t^2=\frac{1-\bar\alpha_{t-1}}{1-\bar\alpha_t}\beta_t$$

**DDIM** (any t → s < t):

$$\hat x_0=\frac{x_t-b_t\hat\epsilon_t}{a_t},\qquad x_s=a_s\hat x_0+\sqrt{b_s^2-\sigma_{t,s}^2}\,\hat\epsilon_t+\sigma_{t,s}z,\qquad \sigma_{t,s}=\eta\sqrt{\frac{b_s^2}{b_t^2}\Big(1-\frac{a_t^2}{a_s^2}\Big)}$$

- η = 1 on adjacent steps is exactly the DDPM update (checked numerically in `tests/test_core.js`).
- η = 0 is deterministic. It is the Euler step of the probability-flow ODE in $\bar x=x/a$, $\bar\sigma=b/a$: $\bar x_s=\bar x_t+(\bar\sigma_s-\bar\sigma_t)\hat\epsilon_t$.
- **Error propagation.** Writing $x_s=\frac{a_s}{a_t}x_t+g_{t,s}\hat\epsilon_t+\sigma_{t,s}z$ with $g_{t,s}=\sqrt{b_s^2-\sigma_{t,s}^2}-a_s b_t/a_t$ shows that an error δ in ε̂ moves $x_s$ by $g_{t,s}\delta$. For η = 0, $g_{t,s}=a_s(\bar\sigma_s-\bar\sigma_t)$, so the error is proportional to the size of the jump in noise-to-signal ratio. The page shows $g_{t,s}$ live.

### Timestep placement (S steps, τ from 1 to 0)
- **Uniform:** τ_i = 1 − i/S
- **Quadratic:** τ_i = (1 − i/S)², which puts more steps near the low-noise end (as in the DDIM paper)
- **Uniform in log-SNR:** equally spaced in log(a²/b²) between τ = 1 and τ = 1/1000, then a final step to 0

### Metrics
- **Cost:** NFE, the number of predictor evaluations (DDPM 1000, DDIM S).
- **Fidelity:** sliced 2-Wasserstein distance to a fixed set of target samples, $SW_2^2=\frac1L\sum_\ell W_2^2(\theta_\ell^\top P,\theta_\ell^\top Q)$, with L = 64 evenly spaced directions. Each 1-D W₂ is computed by sorting.
- **Finite-sample floor:** SW₂ between two independent target sample sets of the same size. Values near the floor are indistinguishable from exact sampling at this sample size.
- **SW₂ ÷ floor:** the distance relative to the floor. About 1–1.3 means indistinguishable from exact sampling at this sample size. The floor is itself a single random draw, so values below 1 also occur, especially for the unbalanced pair.
- **Off-mode %:** fraction of samples farther than 3 s_k from every component mean. At intermediate steps the test uses the noisy components instead: |x − a·μ_k| > 3√(a²s_k² + b²). For a 2-D Gaussian, P(|x − μ| > 3s) = e^(−4.5) ≈ 1.1 %, which is what exact samples give at τ = 0 (and τ = 1). In between, the noisy components overlap and exact samples give less (≈0.3 % on the ring at τ = 0.3), so the page shows the exact-sample value at the same τ next to it. Much higher means samples are stranded between or outside the modes. Much lower means samples are squeezed onto the centers.
- **Mass per mode / mode-mass error:** m_k = (1/N) Σ_i r_k(x_i), the average posterior probability of component k under p_τ at the current noise level (soft assignment). Since E_{x~p_τ}[r_k(x)] = w_k, the correct value is w_k at *every* τ. The bars can therefore be checked during sampling, not only at the end. This is verified in the tests: exact noisy samples give 0.800 / 0.200 for the unbalanced pair at all τ. At τ = 0 it is essentially the hard "most likely mode" assignment. The mode-mass error on the final samples is the total variation ½ Σ_k |m_k − w_k|. Its floor is the same quantity for an independent exact sample set. This catches wrong *proportions* even when every sample sits on some mode, such as mode collapse or a starved small mode.

---

## 2. How to use the visualization

| Area | What it does |
|---|---|
| **Target** | Distribution (ring of 8, 4×4 grid, unbalanced 80/20 pair, spiral of 24), samples per panel, seed. **New sampling noise** keeps the starting points x₁ and redraws only the fresh noise z added during sampling. With η = 0 the DDIM panel does not change (deterministic); with η > 0 it does. |
| **DDIM sampler** | Reverse steps S (= NFE, log-scale slider 1 … 1000), stochasticity η, timestep placement. With S = 1000, uniform placement and η = 1, DDIM is the DDPM sampler. The tests confirm identical output given the same noise. |
| **Predictor (shared)** | Error type and scale λ. Applies to **both** panels. |
| **Display** | Number of tracked trajectories, show x̂₀ predictions, shade the noisy density p_τ. |
| **Panels** | Left: DDPM reference (1000 steps). Right: DDIM with your settings. Both start from the **same** x₁ ~ N(0, I). Dots are samples, lines are tracked trajectories, hollow rings joined by dashed lines are the current predictions x̂₀, and the black ring marks the *probe particle*. Dashed circles mark radius 2 s_k around each target mean. Gray shading is p_τ at the panel's current noise level. |
| **Panel statistics** | NFE used so far / total, speed-up, off-mode % (with the value for exact samples), SW₂ (with floor), SW₂ ÷ floor, mode-mass error (with floor). These follow the current step. A state at noise level τ is compared with **exact samples of p_τ**, i.e. the target set noised to τ with fixed noise. Each reference value comes from a second, independently noised exact set at the same τ. At τ = 0 they are the final-sample statistics. |
| **Mass per mode** | Updates with playback. Bars show the posterior mass per component at each panel's current noise level (DDPM blue, DDIM orange). The black tick is the target weight w_k, which is the correct value at every τ. Hover a mode to highlight it in both panels. |
| **Playback** | Play/Pause (Space), previous/next DDIM step (← / →), jump to start/end, speed. Drag on the timeline to scrub. Both panels are synchronized by noise level τ, so DDPM moves smoothly while DDIM jumps between the orange dots. |
| **"What the current update computes"** | All coefficients of the current DDIM step and the DDPM step at the same τ, plus the probe particle's x_t, ε̂, x̂₀ and next state. Each update is tied to its equation. |
| **Cost vs fidelity** | SW₂ vs NFE (log–log) for DDIM η = 0, η = 1 (and your current η if it is in between), averaged over 3 matched seeds with ±1 sd error bars, plus the finite-sample floor. A horizontal line marks the SW₂ that DDPM reaches with 1000 evaluations, and the shaded zone below 1.25× that value (or 1.25× the floor, if DDPM happens to score below the floor) is the "DDPM level". The first tested NFE at which a DDIM curve enters the zone is ringed, and the summary above the chart gives the saving, e.g. 10 NFE = 100× fewer evaluations. This compares SW₂ only: at that point more samples can still sit off-mode than with DDPM. Values above 2 are clipped and marked with an arrow. Recomputed automatically when distribution, placement, η, error or seed change. By default it shows the **final samples**. **Optional "Follow playback" checkbox:** every run is also scored at 14 noise levels (τ = 1, 0.7, 0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03, 0.01, 0). At each level, the run's state there is compared with exact p_τ samples, and the chart shows the level nearest the playback position. At τ = 0 it is the final-sample chart. Hollow markers are runs that have not taken a step yet at that τ. Hover a point for values and for which state it is, or open "Show as table". |
| **Guided experiments** | Six preset comparisons (section 4 below). Each button sets the controls and replays. |

Append `?end` to the URL to open directly on the final samples without autoplay, or `?t=0.3` to open paused at a given noise level. Settings can also be preset in the URL, e.g. `?end&dist=spiral&steps=5&eta=0&placement=quadratic&err=field&lambda=0.3&seed=2&n=1000` (dist: `ring8`, `grid`, `unbalanced`, `spiral`).

---

## 3. Implementation details

```
index.html          page layout, controls, explanatory text (KaTeX)
css/style.css       styling
js/core.js          all math, UI-free: RNG, schedule, mixtures, exact predictor + error models,
                    DDPM/DDIM samplers, timestep placements, sliced W2, off-mode metric
js/app.js           state, rendering (Canvas 2D), playback, equation tables, cost–fidelity sweep, experiments
tests/test_core.js  numerical checks of the math
tests/experiments.js reproduces the numbers in the Observations section
```

- **Reproducibility / fairness.** Seeded PRNG (mulberry32 + Box–Muller). Separate seeded streams for the initial noise x₁ (shared by both samplers), the DDPM noise, the DDIM noise, and the target sample sets. The predictor error field has its own fixed seed, so it is identical for every run.
- **Continuous time.** The schedule is defined for real τ. DDIM can use any sub-sequence without rounding, and the DDPM reference is the special case of 1000 uniform steps.
- **Numerics.** The predictor uses log-sum-exp responsibilities. Coefficients such as 1 − ᾱ_t/ᾱ_s use `expm1` to stay accurate for tiny adjacent steps.
- **Recording.** For animation, every intermediate state and x̂₀ is stored (`Float32Array`). The sweep only keeps final samples.
- **Sweep.** 11 NFE values × (2–3 η curves) × 3 seeds + 3 DDPM runs, 600 samples each. It runs in time-sliced chunks on the main thread, so the page stays responsive and the chart fills in progressively. A newer settings change cancels a running sweep.
- **Rendering.** Canvas 2D at device-pixel ratio. The density shading is a 112×112 grid of p_τ with a light single-hue ramp, cached per τ.

### Verification (`tests/test_core.js`)
Run with Node (`node -e "require('./js/core.js');require('./tests/test_core.js')"`) or, on macOS without Node,
`/System/Library/Frameworks/JavaScriptCore.framework/Versions/Current/Helpers/jsc js/core.js tests/test_core.js`.

It checks that:
- a² + b² = 1, the log-SNR inverse is exact, and the discrete betas match the linear DDPM schedule
- every timestep grid is strictly decreasing from 1 to 0
- ε* equals −b ∇log p_τ (finite differences, max error ~1e-9) for every distribution
- ε* equals E[ε | x_τ] (Monte Carlo)
- DDPM step coefficients equal DDIM(η = 1) coefficients to ~1e-16
- for a single-Gaussian target, deterministic DDIM converges to the exact distribution as S grows
- on a Gaussian target, the variance lost per step with η = 1 is (1 + σ̄_s/σ̄_t)² times the loss with η = 0
- 1000-step DDPM reaches the finite-sample SW₂ floor

---

## 4. Main observations and interpretation

All numbers: N = 600 samples, mean over 3 matched seeds, exact predictor unless stated. Reproduce them with `tests/experiments.js`.
The finite-sample floor is ≈ 0.12 (ring), 0.10 (spiral, grid). Differences of about ±0.03 are within seed noise.

1. **One step collapses to the mean.** With S = 1, DDIM outputs x̂₀ = E[x₀ | x₁]. From almost pure noise this is close to the data mean for every sample (ring: SW₂ 1.41, 100 % off-mode). The final distribution only gets its spread through many conditional means at decreasing noise levels.
2. **Large speed-ups are possible with an accurate predictor.** On the ring, deterministic DDIM gives SW₂ 0.24 at S = 5 (47 % off-mode), 0.17 at S = 10 (13 %), and 0.18 at S = 20 (3 %). DDPM with 1000 steps gives 0.15 (0.4 %). So from about 10 evaluations SW₂ is within seed noise of DDPM, and 20 evaluations (50× fewer) also bring off-mode close to it. Most of the remaining error at small S is samples left *between* modes on the ring.
3. **Stochasticity costs accuracy when steps are large.** At equal NFE, η = 0 is better than or equal to η = 1 for small budgets (spiral, S = 10: 0.205 for η = 0, 0.204 for η = 0.5, 0.271 for η = 1). Each step replaces x₀ by its conditional mean x̂₀ and drops the remaining uncertainty, so the samples lose variance and drift toward the center. On the spiral the mean radius is 1.50 for η = 0 and 1.42 for η = 1, against 1.71 for the target, and the inner modes get too many samples. For a single Gaussian target, the variance lost in one step with η = 1 is (1 + σ̄_s/σ̄_t)² times the loss with η = 0, where σ̄ = b/a (checked in the tests). The loss shrinks as the steps get smaller.
4. **Timestep placement matters most at very low NFE.** Ring, S = 5: uniform 0.240, quadratic 0.186, log-SNR-uniform 0.343. Off-mode drops from 47 % to 12 % with quadratic placement. The modes form late, at low noise, so spending steps there helps. Log-SNR spacing wastes two of five steps below τ ≈ 0.03, where samples hardly move. By S ≈ 20–50 all placements converge.
5. **Predictor error, and noise as a corrector.** With the smooth error field at λ = 0.3, deterministic DDIM stays at SW₂ ≈ 0.48, even with 1000 steps (0.475). More steps cannot fix a biased vector field, because η = 0 just integrates it more accurately. With η = 1 the same predictor gives 0.25, the same as DDPM (0.25). The fresh noise lets later steps correct earlier mistakes, much like a Langevin corrector. **With an imperfect model, the stochastic sampler is more robust, while the deterministic one is faster only if the model is accurate.**
6. **Systematic bias in ε̂ changes the scale.** On the 4×4 grid (S = 50, η = 0), overestimating the noise by 30 % shrinks the cloud: mean radius 0.78 vs 1.79 for the target, samples piled on the inner modes, SW₂ 0.83. Underestimating it expands the cloud (radius 3.33, 85 % off-mode, SW₂ 1.13). With η = 1 the damage drops to 0.18 and 0.28.

**Summary.** In this toy setting, the cheapest good sampler is deterministic DDIM with steps concentrated at low noise, *provided the predictor is accurate*. As predictor error grows, the advantage shifts toward stochastic sampling, and more steps alone no longer help. These conclusions apply to 2-D mixtures with an exact or deliberately perturbed predictor. Real networks have errors that vary with the noise level and the data.

---

## 5. Deployment (GitHub Pages)

```bash
cd project
git init && git add . && git commit -m "DDPM vs DDIM visualizer"
git branch -M main
git remote add origin https://github.com/<id>/<repo>.git
git push -u origin main
```
Then on GitHub: *Settings → Pages → Build and deployment → Deploy from a branch → `main` / `(root)`*. The site appears at `https://<id>.github.io/<repo>/`.
To test locally: `python3 -m http.server` in this folder, then open http://localhost:8000. Opening `index.html` directly also works.

---

## 6. References

- J. Ho, A. Jain, P. Abbeel. *Denoising Diffusion Probabilistic Models.* NeurIPS 2020.
- J. Song, C. Meng, S. Ermon. *Denoising Diffusion Implicit Models.* ICLR 2021.
- Y. Song et al. *Score-Based Generative Modeling through Stochastic Differential Equations.* ICLR 2021.
- T. Karras, M. Aittala, T. Aila, S. Laine. *Elucidating the Design Space of Diffusion-Based Generative Models.* NeurIPS 2022.
- J. Rabin, G. Peyré, J. Delon, M. Bernot. *Wasserstein Barycenter and its Application to Texture Mixing.* SSVM 2011 (sliced Wasserstein).
- B. Efron. *Tweedie's Formula and Selection Bias.* JASA 2011.
