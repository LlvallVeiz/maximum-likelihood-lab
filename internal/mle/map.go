package mle

import (
	"fmt"
	"math"
)

// MAP (maximum a posteriori) estimation adds a prior:
//
//	theta_MAP = argmax_theta [ log p(data | theta) + log p(theta) ]
//
// The prior acts as extra pseudo-data. With lots of data the
// likelihood dominates and MAP -> MLE; with a handful of points the
// prior pulls the estimate away from extremes the MLE happily
// reports (e.g. p_hat = 1 after a single success). Regularised
// machine learning is exactly this: an L2 penalty is a Gaussian
// prior, an L1 penalty is a Laplace prior.

// BetaMAP summarises Bernoulli/Binomial estimation under a
// Beta(alpha, beta) prior, the conjugate prior for p.
type BetaMAP struct {
	MLE           float64 // k / n
	MAP           float64 // (k + alpha - 1) / (n + alpha + beta - 2), clamped to [0,1]
	PosteriorMean float64 // (k + alpha) / (n + alpha + beta)
	AlphaPost     float64 // alpha + k
	BetaPost      float64 // beta + n - k
}

// FitBetaMAP combines k successes in n trials with a Beta(alpha,
// beta) prior. The posterior is Beta(alpha+k, beta+n-k): the prior
// contributes alpha-1 pseudo-successes and beta-1 pseudo-failures to
// the MAP. Beta(1,1) is the uniform prior and recovers the MLE
// exactly; Beta(2,2) adds one pseudo-success and one pseudo-failure.
//
// Edge case: if alpha <= 1 and k = 0 (or beta <= 1 and k = n) the
// posterior mode sits on the boundary; the formula is clamped to
// [0,1] to reflect that.
func FitBetaMAP(k, n int, alpha, beta float64) (BetaMAP, error) {
	if n <= 0 || k < 0 || k > n {
		return BetaMAP{}, fmt.Errorf("mle: need 0 <= k <= n and n > 0, got k=%d n=%d", k, n)
	}
	if alpha <= 0 || beta <= 0 || math.IsNaN(alpha) || math.IsNaN(beta) {
		return BetaMAP{}, fmt.Errorf("mle: Beta prior needs alpha, beta > 0, got %v, %v", alpha, beta)
	}
	mapEst := (float64(k) + alpha - 1) / (float64(n) + alpha + beta - 2)
	mapEst = math.Max(0, math.Min(1, mapEst))
	return BetaMAP{
		MLE:           float64(k) / float64(n),
		MAP:           mapEst,
		PosteriorMean: (float64(k) + alpha) / (float64(n) + alpha + beta),
		AlphaPost:     alpha + float64(k),
		BetaPost:      beta + float64(n-k),
	}, nil
}

// GaussianMAP summarises Normal-mean estimation with known noise
// variance sigma^2 and a Gaussian prior mu ~ Normal(priorMean,
// priorVar), the conjugate prior for a Gaussian mean.
type GaussianMAP struct {
	MLE           float64 // sample mean
	MAP           float64 // posterior mean (mode = mean for a Gaussian)
	PosteriorMean float64
	PosteriorVar  float64
	PriorWeight   float64 // weight on the prior mean in the posterior mean, in [0,1]
}

// FitGaussianMAP combines data with a Gaussian prior on the mean.
//
// Posterior precision adds: 1/tau_post^2 = 1/tau^2 + n/sigma^2, and
// the posterior mean is the precision-weighted average of the prior
// mean and the sample mean. As n grows the data precision dominates
// and MAP -> MLE; for n = 1 with equal variances the estimate is
// pulled halfway to the prior mean.
func FitGaussianMAP(xs []float64, sigma2, priorMean, priorVar float64) (GaussianMAP, error) {
	if err := checkFinite(xs); err != nil {
		return GaussianMAP{}, err
	}
	if sigma2 <= 0 || priorVar <= 0 || math.IsNaN(priorMean) {
		return GaussianMAP{}, fmt.Errorf("mle: need sigma2 > 0, priorVar > 0, finite priorMean, got %v, %v, %v", sigma2, priorVar, priorMean)
	}
	n := float64(len(xs))
	dataPrec := n / sigma2
	priorPrec := 1 / priorVar
	postVar := 1 / (dataPrec + priorPrec)
	postMean := postVar * (priorPrec*priorMean + dataPrec*mean(xs))
	return GaussianMAP{
		MLE:           mean(xs),
		MAP:           postMean,
		PosteriorMean: postMean,
		PosteriorVar:  postVar,
		PriorWeight:   priorPrec / (dataPrec + priorPrec),
	}, nil
}
