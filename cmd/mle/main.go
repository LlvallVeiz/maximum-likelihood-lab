// Command mle runs the maximum-likelihood demos.
//
// Usage:
//
//	go run ./cmd/mle [all|bernoulli|binomial|poisson|normal|exponential|regression|fisher|map|sample]
package main

import (
	"fmt"
	"math"
	"os"

	"github.com/LlvallVeiz/maximum-likelihood-lab/internal/mle"
)

func main() {
	section := "all"
	if len(os.Args) > 1 {
		section = os.Args[1]
	}
	sections := map[string]func(){
		"bernoulli":   demoBernoulli,
		"binomial":    demoBinomial,
		"poisson":     demoPoisson,
		"normal":      demoNormal,
		"exponential": demoExponential,
		"regression":  demoRegression,
		"fisher":      demoFisher,
		"map":         demoMAP,
		"sample":      demoSample,
	}
	order := []string{"bernoulli", "binomial", "poisson", "normal", "exponential", "regression", "fisher", "map", "sample"}
	if section == "all" {
		for _, name := range order {
			sections[name]()
		}
		return
	}
	fn, ok := sections[section]
	if !ok {
		fmt.Fprintf(os.Stderr, "unknown section %q; want all or one of %v\n", section, order)
		os.Exit(2)
	}
	fn()
}

func must[T any](v T, err error) T {
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
	return v
}

func demoBernoulli() {
	data := []int{1, 1, 0, 1, 1, 1, 0, 1, 0, 1}
	fit := must(mle.FitBernoulli(data))
	fmt.Println("== Bernoulli: p_hat = k/n ==")
	fmt.Printf("data %v  k=%d n=%d\n", data, fit.K, fit.N)
	fmt.Printf("p_hat = %d/%d = %.4f   logLik(p_hat) = %.6f\n", fit.K, fit.N, fit.PHat, fit.LogLik)
	fmt.Println("profile log-likelihood l(p) = k*log(p) + (n-k)*log(1-p):")
	profile := must(mle.BernoulliProfile(fit.K, fit.N, []float64{0.3, 0.5, 0.6, 0.7, 0.8, 0.9}))
	for _, pt := range profile {
		marker := ""
		if pt.Theta == fit.PHat {
			marker = "  <- peak = MLE"
		}
		fmt.Printf("  p=%.1f  l(p)=%9.6f%s\n", pt.Theta, pt.LogLik, marker)
	}
	fmt.Println()
}

func demoBinomial() {
	successes := []int{3, 7, 5}
	trials := []int{10, 10, 10}
	fit := must(mle.FitBinomial(successes, trials))
	fmt.Println("== Binomial (grouped): pooled proportion ==")
	fmt.Printf("groups successes=%v trials=%v\n", successes, trials)
	fmt.Printf("p_hat = %d/%d = %.4f   logLik (incl. log C(n,k)) = %.6f\n\n",
		fit.Successes, fit.Trials, fit.PHat, fit.LogLik)
}

func demoPoisson() {
	counts := []int{2, 3, 3, 4, 8}
	fit := must(mle.FitPoisson(counts))
	_, se := must2(mle.PoissonFisher(fit.N, fit.LambdaHat))
	fmt.Println("== Poisson: lambda_hat = mean count ==")
	fmt.Printf("counts %v  sum=%d n=%d\n", counts, fit.Sum, fit.N)
	fmt.Printf("lambda_hat = %.4f   logLik = %.6f   Fisher SE = %.4f\n\n",
		fit.LambdaHat, fit.LogLik, se)
}

func demoNormal() {
	xs := []float64{2, 4, 4, 4, 5, 5, 7, 9}
	fit := must(mle.FitNormal(xs))
	fmt.Println("== Normal: mean and variance, 1/n vs 1/(n-1) ==")
	fmt.Printf("data %v  n=%d\n", xs, fit.N)
	fmt.Printf("mu_hat       = %.4f\n", fit.MuHat)
	fmt.Printf("var_MLE      = sum(x-mu)^2/n     = %.4f  (std %.4f)  <- biased low by (n-1)/n\n", fit.VarMLE, fit.StdMLE)
	fmt.Printf("var_unbiased = sum(x-mu)^2/(n-1) = %.4f  (std %.4f)  <- Bessel correction\n", fit.VarUnbiased, fit.StdUnbiased)
	fmt.Printf("logLik(mu_hat, var_MLE) = %.6f\n", fit.LogLik)
	mus := []float64{3, 4, 5, 6, 7}
	prof := must(mle.NormalMeanProfile(xs, mus))
	fmt.Println("profile log-likelihood for mu (sigma^2 profiled out):")
	for i, mu := range mus {
		marker := ""
		if mu == fit.MuHat {
			marker = "  <- peak = MLE"
		}
		fmt.Printf("  mu=%.0f  l(mu)=%9.6f%s\n", mu, prof[i], marker)
	}
	fmt.Println()
}

func demoExponential() {
	xs := []float64{0.4, 1.2, 0.8, 2.6, 0.9, 1.5, 3.1, 0.7}
	fit := must(mle.FitExponential(xs))
	_, se := must2(mle.ExponentialRateFisher(fit.N, fit.RateHat))
	fmt.Println("== Exponential: rate_hat = 1/mean ==")
	fmt.Printf("waiting times %v  n=%d\n", xs, fit.N)
	fmt.Printf("mean = %.4f   rate_hat = 1/mean = %.4f   logLik = %.6f   Fisher SE(rate) = %.4f\n\n",
		fit.Mean, fit.RateHat, fit.LogLik, se)
}

func demoRegression() {
	x := []float64{0, 1, 2, 3, 4, 5}
	y := []float64{1.1, 2.9, 5.2, 6.8, 9.1, 11.0}
	fit := must(mle.FitLinearRegression(x, y))
	fmt.Println("== Linear regression: Gaussian-noise MLE = least squares ==")
	fmt.Printf("x %v\ny %v\n", x, y)
	fmt.Printf("closed form: slope=%.6f intercept=%.6f RSS=%.6f R^2=%.6f\n",
		fit.Slope, fit.Intercept, fit.RSS, fit.RSquared)
	fmt.Printf("sigma2_MLE = RSS/n = %.6f   sigma2_unbiased = RSS/(n-2) = %.6f\n",
		fit.Sigma2MLE, fit.Sigma2Unbias)
	fmt.Printf("logLik at MLE = %.6f\n", fit.LogLik)
	res := must(mle.GradientAscentRegression(x, y, 0, 0, fit.Sigma2MLE, 2e-4, 2000))
	fmt.Printf("gradient ascent on logLik from (0,0), 2000 steps: slope=%.6f intercept=%.6f logLik=%.6f\n",
		res.Slope, res.Intercept, res.LogLik)
	fmt.Printf("logLik path: start %.4f -> step 100 %.4f -> final %.4f (monotone, checked in tests)\n\n",
		res.History[0], res.History[100], res.LogLik)
}

func demoFisher() {
	fmt.Println("== Fisher information and standard errors (plug-in at MLE) ==")
	info, se := must2(mle.BernoulliFisher(10, 0.7))
	lo, hi := mle.WaldInterval(0.7, se, 1.96)
	fmt.Printf("Bernoulli  k=7 n=10 p_hat=0.70: I=%.4f SE=%.4f  approx 95%% Wald CI [%.4f, %.4f]\n", info, se, lo, hi)
	info, se = must2(mle.BernoulliFisher(1000, 0.7))
	lo, hi = mle.WaldInterval(0.7, se, 1.96)
	fmt.Printf("Bernoulli  k=700 n=1000 p_hat=0.70: I=%.1f SE=%.4f  approx 95%% Wald CI [%.4f, %.4f]  (SE shrinks like 1/sqrt(n))\n", info, se, lo, hi)
	info, se = must2(mle.NormalMeanFisher(8, 4))
	fmt.Printf("Normal     n=8 sigma^2=4: I(mu)=%.4f SE(mu)=%.4f\n", info, se)
	info, se = must2(mle.NormalVarianceFisher(8, 4))
	fmt.Printf("Normal     n=8 sigma^2=4: I(sigma^2)=%.4f SE(sigma^2)=%.4f  (relative SE %.0f%%: variances are noisy)\n",
		info, se, 100*se/4)
	obs := must(mle.ObservedInformation(func(p float64) float64 {
		ll, _ := mle.BernoulliLogLik(7, 10, p)
		return ll
	}, 0.7, 1e-4))
	info, _ = must2(mle.BernoulliFisher(10, 0.7))
	fmt.Printf("observed information -l''(p_hat) = %.4f vs Fisher I(p_hat) = %.4f (agree, as theory says here)\n\n", obs, info)
}

func demoMAP() {
	fmt.Println("== MLE vs MAP on small samples ==")
	for _, kn := range [][2]int{{1, 1}, {7, 10}, {70, 100}, {700, 1000}} {
		fit := must(mle.FitBetaMAP(kn[0], kn[1], 2, 2))
		fmt.Printf("Bernoulli k=%d n=%d, Beta(2,2) prior: MLE=%.4f MAP=%.4f posterior mean=%.4f\n",
			kn[0], kn[1], fit.MLE, fit.MAP, fit.PosteriorMean)
	}
	fmt.Println("one success in one trial: MLE says p=1 for sure; the prior adds")
	fmt.Println("one pseudo-success and one pseudo-failure, so MAP says 2/3.")
	fmt.Println("as n grows the prior washes out and MAP -> MLE.")
	g1 := must(mle.FitGaussianMAP([]float64{10}, 1, 0, 1))
	fmt.Printf("Gaussian mean, prior N(0,1), sigma^2=1, data [10]: MLE=%.4f MAP=%.4f (prior weight %.2f)\n",
		g1.MLE, g1.MAP, g1.PriorWeight)
	xs := make([]float64, 100)
	for i := range xs {
		xs[i] = 10
	}
	g2 := must(mle.FitGaussianMAP(xs, 1, 0, 1))
	fmt.Printf("same, but 100 observations at 10:              MLE=%.4f MAP=%.4f (prior weight %.4f)\n\n",
		g2.MLE, g2.MAP, g2.PriorWeight)
}

func demoSample() {
	fmt.Println("== Seeded sampling: simulate, then re-estimate (seed 42) ==")
	data := must(mle.SampleBernoulli(10000, 0.3, 42))
	bfit := must(mle.FitBernoulli(data))
	fmt.Printf("Bernoulli(p=0.3),    n=10000: p_hat=%.4f      (Fisher SE ~ %.4f)\n",
		bfit.PHat, math.Sqrt(0.3*0.7/10000))
	counts := must(mle.SamplePoisson(10000, 4, 42))
	pfit := must(mle.FitPoisson(counts))
	fmt.Printf("Poisson(lambda=4),   n=10000: lambda_hat=%.4f (Fisher SE ~ %.4f)\n",
		pfit.LambdaHat, math.Sqrt(4.0/10000))
	xs := must(mle.SampleNormal(10000, 5, 2, 42))
	nfit := must(mle.FitNormal(xs))
	fmt.Printf("Normal(mu=5, sd=2),  n=10000: mu_hat=%.4f var_MLE=%.4f var_unbiased=%.4f\n",
		nfit.MuHat, nfit.VarMLE, nfit.VarUnbiased)
	ws := must(mle.SampleExponential(10000, 0.5, 42))
	efit := must(mle.FitExponential(ws))
	fmt.Printf("Exponential(rate=0.5), n=10000: rate_hat=%.4f mean=%.4f\n", efit.RateHat, efit.Mean)
	fmt.Println("every estimate lands within a few Fisher standard errors of the truth;")
	fmt.Println("that spread is exactly what the Fisher information predicts.")
}

// must2 unwraps the (info, se, err) triple returned by Fisher helpers.
func must2(info, se float64, err error) (float64, float64) {
	if err != nil {
		fmt.Fprintln(os.Stderr, "error:", err)
		os.Exit(1)
	}
	return info, se
}
