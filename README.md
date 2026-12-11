# maximum-likelihood-lab

Maximum likelihood estimation implemented from first principles in
Go 1.22 (**standard library only**, no ML library anywhere):
Bernoulli, Binomial, Poisson, Normal, and Exponential MLEs, linear
regression as Gaussian-noise MLE (= least squares, closed form *and*
gradient ascent on the log-likelihood), profile log-likelihood
curves, Fisher information / standard errors, MLE vs MAP with
conjugate Beta and Gaussian priors, and seeded sampling so every
number below is reproducible.

## Theory in one page

One move, applied to every model in this repo:

```
theta_hat = argmax_theta  sum_i log p(x_i | theta)
```

Pick the parameter under which the data you actually saw is most
probable. The log is there because a product of thousands of
probabilities underflows float64 while a sum of logs does not, and
log is monotone so the argmax is unchanged.

| Model | Log-likelihood (up to constants) | MLE |
|---|---|---|
| Bernoulli(p), k of n | `k·log p + (n−k)·log(1−p)` | `p_hat = k/n` |
| Binomial(p), grouped | same, pooled over groups | `p_hat = K/N` |
| Poisson(λ) | `(Σk)·log λ − nλ` | `λ_hat = mean(k)` |
| Normal(μ, σ²) | `−n/2·log σ² − Σ(x−μ)²/(2σ²)` | `μ_hat = x_bar`, `σ²_hat = Σ(x−x_bar)²/n` |
| Exponential(rate λ) | `n·log λ − λ·Σx` | `λ_hat = 1/x_bar` |
| Regression `y = wx + b + N(0,σ²)` | `−n/2·log σ² − RSS(w,b)/(2σ²)` | least squares: `w = Sxy/Sxx`, `b = y_bar − w·x_bar`, `σ²_hat = RSS/n` |

Four facts the demos and tests make concrete:

1. **The Normal variance MLE divides by n, not n−1 — and is biased
   low.** Residuals are measured around a mean fitted to the same
   data, so they are systematically a little too small:
   `E[σ²_MLE] = (n−1)/n · σ²`. Bessel's `1/(n−1)` removes exactly
   that factor. On `[2,4,4,4,5,5,7,9]`: mean `5`, `var_MLE = 4.0000`
   (std `2.0000`), `var_unbiased = 4.5714`. A simulation test (4000
   seeded samples, n=8, from N(0,1)) reproduces `E[var_MLE] ≈ 7/8`
   from raw sampling. Same story in regression: `σ²_MLE = RSS/n` vs
   unbiased `RSS/(n−2)` (two fitted parameters).
2. **Least squares *is* maximum likelihood.** For Gaussian noise,
   maximising the log-likelihood over `(w, b)` is exactly minimising
   RSS — squared-error loss is the negative log-likelihood of a
   Gaussian, not an arbitrary choice. Verified three ways: closed
   form beats perturbed parameters on both criteria, the
   log-likelihood gradient vanishes at the optimum (and matches
   finite differences), and gradient ascent on the log-likelihood
   converges to the closed form (`slope=1.991429`,
   `intercept=1.038095`, `logLik=3.565092` both ways).
3. **Fisher information is the curvature of the log-likelihood.**
   `SE = 1/sqrt(I)`; for Bernoulli, `I = n/(p(1−p))`. At `k=7, n=10`,
   `p_hat=0.70` has `SE=0.1449` and an approximate 95% Wald interval
   `[0.4160, 0.9840]`; at `n=1000` the same `p_hat` has `SE=0.0145`
   and `[0.6716, 0.7284]` — standard errors shrink like `1/sqrt(n)`.
   The numeric observed information `−l''(p_hat) = 47.6190` matches
   the analytic Fisher information exactly here. Variances are
   noisy: at `n=8, σ²=4`, `SE(σ²) = 2.0000`, a 50% relative error.
   These are asymptotic approximations — rough for tiny n or p near
   a boundary.
4. **MAP is MLE plus a prior, i.e. regularisation.** A Beta(2,2)
   prior adds one pseudo-success and one pseudo-failure: 1 success
   in 1 trial gives MLE `1.0000` but MAP `0.6667`; at `k=700, n=1000`
   MAP is `0.6996` vs MLE `0.7000` — the prior washes out as data
   grows. A Gaussian prior on a Normal mean gives a
   precision-weighted average: prior N(0,1), σ²=1, one observation
   at 10 → MAP `5.0000`; 100 observations at 10 → MAP `9.9010`.

## Build and run

Requires Go 1.22+. No dependencies.

```sh
make test        # go test ./...   (12 tests, hand-calculated cases)
make vet         # go vet ./...
make demo        # go run ./cmd/mle all
./scripts/run.sh # gofmt check + vet + tests + demo
go run ./cmd/mle normal   # or: bernoulli|binomial|poisson|exponential|regression|fisher|map|sample
```

## Real output

Captured from an actual run; the full transcript is in
[`examples/output.txt`](examples/output.txt). Highlights:

```
== Bernoulli: p_hat = k/n ==
data [1 1 0 1 1 1 0 1 0 1]  k=7 n=10
p_hat = 7/10 = 0.7000   logLik(p_hat) = -6.108643
profile log-likelihood l(p) = k*log(p) + (n-k)*log(1-p):
  p=0.3  l(p)=-9.497834
  p=0.5  l(p)=-6.931472
  p=0.6  l(p)=-6.324652
  p=0.7  l(p)=-6.108643  <- peak = MLE
  p=0.8  l(p)=-6.390319
  p=0.9  l(p)=-7.645279
```

```
== Normal: mean and variance, 1/n vs 1/(n-1) ==
data [2 4 4 4 5 5 7 9]  n=8
mu_hat       = 5.0000
var_MLE      = sum(x-mu)^2/n     = 4.0000  (std 2.0000)  <- biased low by (n-1)/n
var_unbiased = sum(x-mu)^2/(n-1) = 4.5714  (std 2.1381)  <- Bessel correction
logLik(mu_hat, var_MLE) = -16.896686
```

```
== MLE vs MAP on small samples ==
Bernoulli k=1 n=1, Beta(2,2) prior: MLE=1.0000 MAP=0.6667 posterior mean=0.6000
Bernoulli k=7 n=10, Beta(2,2) prior: MLE=0.7000 MAP=0.6667 posterior mean=0.6429
Bernoulli k=70 n=100, Beta(2,2) prior: MLE=0.7000 MAP=0.6961 posterior mean=0.6923
Bernoulli k=700 n=1000, Beta(2,2) prior: MLE=0.7000 MAP=0.6996 posterior mean=0.6992
```

```
== Seeded sampling: simulate, then re-estimate (seed 42) ==
Bernoulli(p=0.3),    n=10000: p_hat=0.3063      (Fisher SE ~ 0.0046)
Poisson(lambda=4),   n=10000: lambda_hat=3.9913 (Fisher SE ~ 0.0200)
Normal(mu=5, sd=2),  n=10000: mu_hat=5.0239 var_MLE=3.8786 var_unbiased=3.8790
Exponential(rate=0.5), n=10000: rate_hat=0.4965 mean=2.0143
```

## Layout

```
cmd/mle/main.go                    CLI demo (sections: bernoulli … sample)
internal/mle/bernoulli.go          Bernoulli + grouped Binomial MLE, log-likelihoods
internal/mle/poisson_exponential.go Poisson + Exponential MLE
internal/mle/normal.go             Normal MLE (1/n vs 1/(n-1)), profile likelihood for mu
internal/mle/regression.go         closed-form MLE = least squares, gradient, gradient ascent
internal/mle/fisher.go             Fisher information, SEs, Wald intervals, observed information, profiles
internal/mle/map.go                MAP with Beta / Gaussian conjugate priors
internal/mle/sample.go             seeded samplers (Knuth Poisson, inverse-CDF Exponential)
internal/mle/mle_test.go           hand-calculated tests + bias-by-simulation
internal/mle/regression_test.go    MLE = least squares, gradient vs finite differences
docs/RESEARCH.md                   derivations, design choices, references
examples/output.txt                full demo transcript from a real run
```

## Tests

12 tests, all expected values calculated by hand in the test
comments (e.g. Bernoulli 7/10 → `p_hat = 0.7`,
`logLik = 7·ln 0.7 + 3·ln 0.3`; Normal `[2,4,4,4,5,5,7,9]` → mean
`5`, `var_MLE = 4`, std `2`, `var_unbiased = 32/7`; regression
`x=[1,2,3], y=[2,4,5]` → slope `3/2`, intercept `2/3`, `RSS = 1/6`),
plus profile-peak checks, Fisher vs observed-information agreement,
gradient vs finite differences, monotone gradient ascent, seeded
sampling reproducibility, and the variance-bias simulation.

```sh
go test ./...   # ok  github.com/LlvallVeiz/maximum-likelihood-lab/internal/mle
go vet ./...    # clean
gofmt -l .      # clean (no output)
```

## References

1. Christopher M. Bishop, *Pattern Recognition and Machine
   Learning*, Springer, 2006 — https://link.springer.com/book/9780387310732
2. Kevin P. Murphy, *Probabilistic Machine Learning: An
   Introduction*, MIT Press, 2022 — https://probml.github.io/pml-book/book1.html
3. George Casella and Roger L. Berger, *Statistical Inference*,
   2nd edition, Duxbury / Cengage, 2002 — https://www.cengage.com/c/statistical-inference-2e-casella-berger/9780534243128/

Derivations and how each source maps to the code:
[`docs/RESEARCH.md`](docs/RESEARCH.md).

## License

MIT — see [`LICENSE`](LICENSE).
