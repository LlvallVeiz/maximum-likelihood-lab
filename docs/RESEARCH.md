# Research notes — maximum likelihood from first principles

## The one idea

Every estimator in this repo is the same move applied to a different
model: pick the parameter that makes the observed data most probable,

```
theta_hat = argmax_theta  sum_i log p(x_i | theta)
```

Working with the log-likelihood instead of the likelihood matters
numerically (a product of thousands of probabilities underflows
float64; the sum of logs does not) and analytically (logs turn
products into sums and exponentials into quadratics). Murphy frames
this as the frequentist half of parameter estimation, alongside
empirical risk minimisation and MAP estimation with a prior [2, ch. 4];
Bishop introduces it through the Bernoulli/Binomial coin problem and
the Gaussian before contrasting it with the Bayesian treatment
[1, §1.2, §2.1–2.3]; Casella & Berger give the general theory —
likelihood principle, score function, Fisher information, asymptotic
normality of the MLE [3, ch. 6–7, 10].

## What each model teaches

- **Bernoulli / Binomial.** `l(p) = k·log p + (n−k)·log(1−p)`,
  maximised at `p_hat = k/n`. The simplest possible MLE, and already
  the full story: a sufficient statistic (`k`), an unbiased estimator,
  and a variance `p(1−p)/n` that is exactly the inverse Fisher
  information.
- **Poisson.** `lambda_hat = mean(counts)`. Because a Poisson's mean
  equals its variance, comparing `lambda_hat` with the sample
  variance is the standard overdispersion diagnostic.
- **Normal.** `mu_hat = x_bar` and `sigma2_hat = Σ(x−x_bar)²/n`.
  The variance MLE is biased low by exactly `(n−1)/n`, because the
  residuals are measured around a mean fitted to the same data;
  dividing by `n−1` (Bessel's correction) is unbiased. Bishop derives
  this explicitly and uses it to motivate Bayesian treatments that
  avoid the pathology [1, §2.3.4]. The bias vanishes as `n` grows —
  the MLE is consistent even when it is not unbiased. Our simulation
  test (`TestNormalVarianceBiasBySimulation`, 4000 seeded samples of
  `n = 8` from `N(0,1)`) reproduces `E[var_MLE] ≈ 7/8` and
  `E[var_unbiased] ≈ 1` from raw sampling, no formulas trusted.
- **Exponential.** `rate_hat = 1/x_bar`. The MLE of the mean is the
  (unbiased) sample mean, but `1/x_bar` is a biased estimator of the
  rate in small samples (Jensen's inequality): MLEs are invariant
  under reparametrisation, unbiasedness is not.
- **Linear regression.** With Gaussian noise,
  `l(w,b,sigma²) = −n/2·log(2π·sigma²) − RSS(w,b)/(2·sigma²)`, so
  maximising the likelihood over `(w,b)` is *exactly* minimising the
  residual sum of squares. Squared-error loss is not an arbitrary
  choice — it is the negative log-likelihood of a Gaussian [1, §3.1;
  2, ch. 11]. The variance MLE `RSS/n` is biased low by `(n−2)/n`
  (two fitted parameters); `RSS/(n−2)` is unbiased. We verify the
  equivalence three ways: closed form vs perturbed parameters,
  gradient = 0 at the optimum (checked against finite differences),
  and gradient ascent on the log-likelihood converging to the closed
  form monotonically.
- **Fisher information.** `I(theta) = −E[l''(theta)]` measures the
  curvature of the log-likelihood at its peak; asymptotically
  `theta_hat ~ N(theta, 1/I)`, so `SE = 1/sqrt(I)` and Wald intervals
  are `theta_hat ± 1.96·SE` [3, ch. 10]. The observed information
  `−l''(theta_hat)` from the actual sample agrees with the expected
  Fisher information in our Bernoulli/Poisson checks. Caveat, stated
  in the code too: these are asymptotic approximations — rough for
  tiny `n` or parameters near a boundary, where a Wald interval for
  `p` can spill outside `[0,1]`.
- **Profile likelihood.** For the Normal mean we profile out
  `sigma²` (replace it by its conditional MLE for each candidate
  `mu`) to get a one-dimensional curve whose peak is `mu_hat`. With
  `sigma²` known the profile is an exact parabola; profiling makes
  the tails heavier — the geometry behind the t distribution.
- **MLE vs MAP.** Adding a prior, `argmax [l(theta) + log p(theta)]`,
  is regularisation by another name (L2 penalty = Gaussian prior,
  L1 = Laplace prior) [1, §3.1.4; 2, ch. 4]. With conjugate priors
  the posterior is closed-form: Beta prior for `p` (prior =
  pseudo-counts; `Beta(2,2)` adds one pseudo-success and one
  pseudo-failure, so 1 success in 1 trial gives MAP `2/3` instead of
  the MLE's overconfident `1`), Gaussian prior for a Normal mean
  (precision-weighted average of prior mean and sample mean). As `n`
  grows the likelihood dominates and MAP → MLE, which the demo shows
  numerically from `n = 1` to `n = 1000`.

## Numerical choices

- Log factorials / binomial coefficients via `math.Lgamma`, never
  `n!` directly (overflow).
- Boundary conventions made explicit: `0·log 0 = 0`, so `k = n, p = 1`
  has log-likelihood `0` while `k < n, p = 1` is `−Inf`; a perfect
  regression fit or constant Normal sample has unbounded likelihood
  as `sigma² → 0`, reported as `+Inf` rather than a fabricated finite
  number.
- Poisson sampling by Knuth's exact algorithm, capped at
  `lambda ≤ 30` (it is `O(lambda)` per draw); exponential sampling by
  inverse CDF; every sampler takes an explicit seed so demos and
  tests are bit-for-bit reproducible.
- Standard library only, Go 1.22. No ML library is called anywhere:
  every estimator, gradient, and information quantity is derived and
  coded from the formulas above.

## References

1. Christopher M. Bishop, *Pattern Recognition and Machine
   Learning*, Springer, 2006 — https://link.springer.com/book/9780387310732
2. Kevin P. Murphy, *Probabilistic Machine Learning: An
   Introduction*, MIT Press, 2022 — https://probml.github.io/pml-book/book1.html
3. George Casella and Roger L. Berger, *Statistical Inference*,
   2nd edition, Duxbury / Cengage, 2002 — https://www.cengage.com/c/statistical-inference-2e-casella-berger/9780534243128/
