package mle

import (
	"math"
	"testing"
)

func approx(t *testing.T, name string, got, want, tol float64) {
	t.Helper()
	if math.IsNaN(got) || math.Abs(got-want) > tol {
		t.Errorf("%s: got %.12g, want %.12g (tol %g)", name, got, want, tol)
	}
}

// Hand calculation: 7 successes in 10 trials -> p_hat = 7/10 = 0.7,
// logLik = 7*ln(0.7) + 3*ln(0.3).
func TestBernoulliHandCalc(t *testing.T) {
	data := []int{1, 1, 0, 1, 1, 1, 0, 1, 0, 1} // seven 1s, three 0s
	fit, err := FitBernoulli(data)
	if err != nil {
		t.Fatal(err)
	}
	if fit.N != 10 || fit.K != 7 {
		t.Errorf("N,K = %d,%d, want 10,7", fit.N, fit.K)
	}
	approx(t, "p_hat", fit.PHat, 0.7, 1e-12)
	approx(t, "logLik", fit.LogLik, 7*math.Log(0.7)+3*math.Log(0.3), 1e-12)

	// The MLE must beat its neighbours on the profile curve.
	for _, p := range []float64{0.5, 0.6, 0.8, 0.9} {
		ll, err := BernoulliLogLik(7, 10, p)
		if err != nil {
			t.Fatal(err)
		}
		if ll >= fit.LogLik {
			t.Errorf("logLik(p=%v)=%v should be below logLik(p_hat)=%v", p, ll, fit.LogLik)
		}
	}
	// Boundary conventions: 0*log(0) = 0.
	ll, _ := BernoulliLogLik(10, 10, 1)
	approx(t, "logLik(k=n,p=1)", ll, 0, 1e-12)
	ll, _ = BernoulliLogLik(9, 10, 1)
	if !math.IsInf(ll, -1) {
		t.Errorf("logLik(k<n,p=1) = %v, want -Inf", ll)
	}
	if _, err := FitBernoulli([]int{1, 2}); err == nil {
		t.Error("FitBernoulli with a 2 should error")
	}
	if _, err := FitBernoulli(nil); err == nil {
		t.Error("FitBernoulli(nil) should error")
	}
}

// Hand calculation: groups (3/10, 7/10, 5/10) pool to 15/30 = 0.5.
func TestBinomialHandCalc(t *testing.T) {
	fit, err := FitBinomial([]int{3, 7, 5}, []int{10, 10, 10})
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "p_hat", fit.PHat, 0.5, 1e-12)
	// logLik = sum log C(10,k) + 30*ln(0.5); C(10,3)=120, C(10,7)=120,
	// C(10,5)=252.
	want := math.Log(120) + math.Log(120) + math.Log(252) + 30*math.Log(0.5)
	approx(t, "logLik", fit.LogLik, want, 1e-9)
	if _, err := FitBinomial([]int{11}, []int{10}); err == nil {
		t.Error("k > n should error")
	}
}

// Hand calculation: counts [2,3,3,4,8] sum to 20 over n=5, so
// lambda_hat = 4. logLik = 20*ln(4) - 5*4 - sum log(k!).
func TestPoissonHandCalc(t *testing.T) {
	counts := []int{2, 3, 3, 4, 8}
	fit, err := FitPoisson(counts)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "lambda_hat", fit.LambdaHat, 4, 1e-12)
	logFact := math.Log(2) + math.Log(6) + math.Log(6) + math.Log(24) + math.Log(40320)
	approx(t, "logLik", fit.LogLik, 20*math.Log(4)-20-logFact, 1e-9)
	for _, lam := range []float64{2, 3, 5, 6} {
		ll, _ := PoissonLogLik(counts, lam)
		if ll >= fit.LogLik {
			t.Errorf("logLik(lambda=%v)=%v should be below MLE %v", lam, ll, fit.LogLik)
		}
	}
	if _, err := FitPoisson([]int{1, -1}); err == nil {
		t.Error("negative count should error")
	}
}

// Hand calculation (the textbook dataset): [2,4,4,4,5,5,7,9] has
// mean 5, squared deviations summing to 32, so var_MLE = 32/8 = 4
// (std 2) and var_unbiased = 32/7.
func TestNormalHandCalc(t *testing.T) {
	xs := []float64{2, 4, 4, 4, 5, 5, 7, 9}
	fit, err := FitNormal(xs)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "mu_hat", fit.MuHat, 5, 1e-12)
	approx(t, "var_MLE (1/n)", fit.VarMLE, 4, 1e-12)
	approx(t, "std_MLE", fit.StdMLE, 2, 1e-12)
	approx(t, "var_unbiased (1/(n-1))", fit.VarUnbiased, 32.0/7.0, 1e-12)
	// Ratio is exactly (n-1)/n: the MLE variance is biased low.
	approx(t, "varMLE/varUnbiased", fit.VarMLE/fit.VarUnbiased, 7.0/8.0, 1e-12)
	// logLik at the MLE: -4*ln(2*pi*4) - 32/(2*4) = -4*ln(8*pi) - 4.
	approx(t, "logLik", fit.LogLik, -4*math.Log(8*math.Pi)-4, 1e-9)

	// Profile log-likelihood for mu peaks at the sample mean.
	mus := []float64{3, 4, 5, 6, 7}
	prof, err := NormalMeanProfile(xs, mus)
	if err != nil {
		t.Fatal(err)
	}
	for i, mu := range mus {
		if mu != 5 && prof[i] >= prof[2] {
			t.Errorf("profile(mu=%v)=%v should be below profile(5)=%v", mu, prof[i], prof[2])
		}
	}
	approx(t, "profile(5) == logLik", prof[2], fit.LogLik, 1e-9)
}

// Hand calculation: [1,2,3] has mean 2, so rate_hat = 1/2 and
// logLik = 3*ln(0.5) - 0.5*6.
func TestExponentialHandCalc(t *testing.T) {
	fit, err := FitExponential([]float64{1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "mean", fit.Mean, 2, 1e-12)
	approx(t, "rate_hat", fit.RateHat, 0.5, 1e-12)
	approx(t, "logLik", fit.LogLik, 3*math.Log(0.5)-3, 1e-12)
	if _, err := FitExponential([]float64{1, -0.5}); err == nil {
		t.Error("negative waiting time should error")
	}
	if _, err := FitExponential([]float64{0, 0}); err == nil {
		t.Error("all-zero data should error (rate MLE is +Inf)")
	}
}

// Hand calculations: Bernoulli n=100, p=0.5 -> I = 100/0.25 = 400,
// SE = 0.05. Poisson n=25, lambda=4 -> I = 6.25, SE = 0.4.
// Normal mean n=16, sigma^2=4 -> I = 4, SE = 0.5.
func TestFisherHandCalc(t *testing.T) {
	info, se, err := BernoulliFisher(100, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "Bernoulli I", info, 400, 1e-9)
	approx(t, "Bernoulli SE", se, 0.05, 1e-12)

	info, se, err = PoissonFisher(25, 4)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "Poisson I", info, 6.25, 1e-12)
	approx(t, "Poisson SE", se, 0.4, 1e-12)

	info, se, err = NormalMeanFisher(16, 4)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "Normal mean I", info, 4, 1e-12)
	approx(t, "Normal mean SE", se, 0.5, 1e-12)

	// Variance: I = n/(2 sigma^4) = 8/(2*16) = 0.25, SE = 2.
	info, se, err = NormalVarianceFisher(8, 4)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "Normal var I", info, 0.25, 1e-12)
	approx(t, "Normal var SE", se, 2, 1e-12)

	// Exponential rate: I = n/lambda^2 = 100/0.25 = 400, SE = 0.05.
	info, se, err = ExponentialRateFisher(100, 0.5)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "Exponential I", info, 400, 1e-9)
	approx(t, "Exponential SE", se, 0.05, 1e-12)

	lo, hi := WaldInterval(0.7, 0.05, 1.96)
	approx(t, "Wald lo", lo, 0.7-1.96*0.05, 1e-12)
	approx(t, "Wald hi", hi, 0.7+1.96*0.05, 1e-12)
}

// The observed information (numeric curvature of the actual
// log-likelihood) must match the analytic Fisher information at the
// MLE for these models, where they coincide exactly.
func TestObservedInformationMatchesFisher(t *testing.T) {
	// Bernoulli k=7, n=10, p_hat=0.7: I = 10/(0.7*0.3) = 47.619...
	obs, err := ObservedInformation(func(p float64) float64 {
		ll, _ := BernoulliLogLik(7, 10, p)
		return ll
	}, 0.7, 1e-4)
	if err != nil {
		t.Fatal(err)
	}
	info, _, _ := BernoulliFisher(10, 0.7)
	approx(t, "Bernoulli observed info", obs, info, 1e-3)

	// Poisson counts summing to 20 over n=5, lambda_hat=4: I = 5/4.
	counts := []int{2, 3, 3, 4, 8}
	obs, err = ObservedInformation(func(l float64) float64 {
		ll, _ := PoissonLogLik(counts, l)
		return ll
	}, 4, 1e-4)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "Poisson observed info", obs, 1.25, 1e-4)
}

// Hand calculations:
//   - Beta(2,2) prior, k=7, n=10: MAP = (7+1)/(10+2) = 2/3,
//     posterior mean = 9/14. MLE = 0.7. MAP is pulled toward 0.5.
//   - One success in one trial: MLE = 1, MAP with Beta(2,2) = 2/3.
//   - Beta(1,1) (uniform) recovers the MLE exactly.
//   - Gaussian prior N(0,1), sigma^2=1, single observation x=10:
//     posterior mean = (0 + 10)/2 = 5, posterior var = 1/2.
func TestMAPHandCalc(t *testing.T) {
	fit, err := FitBetaMAP(7, 10, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "MLE", fit.MLE, 0.7, 1e-12)
	approx(t, "MAP Beta(2,2)", fit.MAP, 2.0/3.0, 1e-12)
	approx(t, "posterior mean", fit.PosteriorMean, 9.0/14.0, 1e-12)
	approx(t, "alpha_post", fit.AlphaPost, 9, 1e-12)
	approx(t, "beta_post", fit.BetaPost, 5, 1e-12)

	small, err := FitBetaMAP(1, 1, 2, 2)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "small-sample MLE", small.MLE, 1, 1e-12)
	approx(t, "small-sample MAP", small.MAP, 2.0/3.0, 1e-12)

	uniform, err := FitBetaMAP(7, 10, 1, 1)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "uniform-prior MAP == MLE", uniform.MAP, uniform.MLE, 1e-12)

	g, err := FitGaussianMAP([]float64{10}, 1, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "Gaussian MLE", g.MLE, 10, 1e-12)
	approx(t, "Gaussian MAP", g.MAP, 5, 1e-12)
	approx(t, "Gaussian posterior var", g.PosteriorVar, 0.5, 1e-12)
	approx(t, "prior weight", g.PriorWeight, 0.5, 1e-12)

	// With many observations the prior washes out: n=1000 at mean 10,
	// sigma^2 = priorVar = 1 -> prior weight 1/1001, MAP ~ 9.99.
	xs := make([]float64, 1000)
	for i := range xs {
		xs[i] = 10
	}
	g, err = FitGaussianMAP(xs, 1, 0, 1)
	if err != nil {
		t.Fatal(err)
	}
	if math.Abs(g.MAP-10) > 0.02 {
		t.Errorf("large-n MAP = %v, want within 0.02 of MLE 10", g.MAP)
	}
}

// Seeded sampling must be reproducible and statistically sane: the
// re-estimated parameter from a large seeded sample lands near the
// true value (tolerances are several standard errors wide).
func TestSeededSampling(t *testing.T) {
	a, err := SampleBernoulli(10000, 0.3, 42)
	if err != nil {
		t.Fatal(err)
	}
	b, err := SampleBernoulli(10000, 0.3, 42)
	if err != nil {
		t.Fatal(err)
	}
	for i := range a {
		if a[i] != b[i] {
			t.Fatalf("same seed diverged at i=%d", i)
		}
	}
	fit, err := FitBernoulli(a)
	if err != nil {
		t.Fatal(err)
	}
	// SE = sqrt(0.3*0.7/10000) ~ 0.0046; tolerance is ~4 SE.
	approx(t, "Bernoulli p_hat from seeded sample", fit.PHat, 0.3, 0.02)

	counts, err := SamplePoisson(10000, 4, 42)
	if err != nil {
		t.Fatal(err)
	}
	pfit, err := FitPoisson(counts)
	if err != nil {
		t.Fatal(err)
	}
	// SE = sqrt(4/10000) = 0.02; tolerance is 5 SE.
	approx(t, "Poisson lambda_hat from seeded sample", pfit.LambdaHat, 4, 0.1)

	xs, err := SampleNormal(10000, 5, 2, 42)
	if err != nil {
		t.Fatal(err)
	}
	nfit, err := FitNormal(xs)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "Normal mu_hat from seeded sample", nfit.MuHat, 5, 0.1)   // SE = 0.02
	approx(t, "Normal var_MLE from seeded sample", nfit.VarMLE, 4, 0.3) // SE ~ 0.057

	ws, err := SampleExponential(10000, 0.5, 42)
	if err != nil {
		t.Fatal(err)
	}
	efit, err := FitExponential(ws)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "Exponential rate_hat from seeded sample", efit.RateHat, 0.5, 0.03) // SE = 0.005

	if _, err := SamplePoisson(10, 31, 1); err == nil {
		t.Error("Poisson lambda > 30 should error (Knuth cap)")
	}
}

// Repeated-sampling check of the Normal variance bias: over many
// seeded samples of n=8 from N(0,1), the average VarMLE should sit
// near (n-1)/n = 0.875 while the average VarUnbiased sits near 1.
func TestNormalVarianceBiasBySimulation(t *testing.T) {
	const reps, n = 4000, 8
	var sumMLE, sumUnb float64
	for r := 0; r < reps; r++ {
		xs, err := SampleNormal(n, 0, 1, int64(1000+r))
		if err != nil {
			t.Fatal(err)
		}
		fit, err := FitNormal(xs)
		if err != nil {
			t.Fatal(err)
		}
		sumMLE += fit.VarMLE
		sumUnb += fit.VarUnbiased
	}
	approx(t, "E[var_MLE] ~ (n-1)/n", sumMLE/reps, 7.0/8.0, 0.03)
	approx(t, "E[var_unbiased] ~ 1", sumUnb/reps, 1, 0.03)
}
