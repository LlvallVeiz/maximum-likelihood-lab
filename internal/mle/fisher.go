package mle

import (
	"fmt"
	"math"
)

// Fisher information measures how sharply the log-likelihood curves
// around its peak. For a sample of size n,
//
//	I(theta) = -E[ d^2 l / d theta^2 ]
//
// and asymptotically theta_hat ~ Normal(theta, 1/I(theta)), so the
// standard error is SE = 1/sqrt(I). A sharply peaked likelihood
// (large I) means the data pin the parameter down; a flat one means
// many parameter values explain the data almost equally well. The
// plug-in versions below evaluate I at the MLE.
//
// These are asymptotic approximations: excellent for large n, only
// rough for tiny samples or parameters near a boundary (e.g. p near
// 0 or 1, where the Wald interval can spill outside [0,1]).

// BernoulliFisher returns I(p) = n / (p(1-p)) and SE = sqrt(p(1-p)/n).
func BernoulliFisher(n int, p float64) (info, se float64, err error) {
	if n <= 0 || p <= 0 || p >= 1 {
		return 0, 0, fmt.Errorf("mle: need n > 0 and 0 < p < 1, got n=%d p=%v", n, p)
	}
	info = float64(n) / (p * (1 - p))
	return info, 1 / math.Sqrt(info), nil
}

// PoissonFisher returns I(lambda) = n / lambda and SE = sqrt(lambda/n).
func PoissonFisher(n int, lambda float64) (info, se float64, err error) {
	if n <= 0 || lambda <= 0 {
		return 0, 0, fmt.Errorf("mle: need n > 0 and lambda > 0, got n=%d lambda=%v", n, lambda)
	}
	info = float64(n) / lambda
	return info, 1 / math.Sqrt(info), nil
}

// NormalMeanFisher returns I(mu) = n / sigma^2 and SE = sigma/sqrt(n),
// treating sigma^2 as known (plug in the fitted variance in practice).
func NormalMeanFisher(n int, variance float64) (info, se float64, err error) {
	if n <= 0 || variance <= 0 {
		return 0, 0, fmt.Errorf("mle: need n > 0 and variance > 0, got n=%d variance=%v", n, variance)
	}
	info = float64(n) / variance
	return info, 1 / math.Sqrt(info), nil
}

// NormalVarianceFisher returns I(sigma^2) = n / (2 sigma^4) and
// SE = sigma^2 * sqrt(2/n): the relative error of the variance MLE
// shrinks like sqrt(2/n), so n = 8 pins sigma^2 down only to about
// +-50% (one SE) — variance estimates are noisy.
func NormalVarianceFisher(n int, variance float64) (info, se float64, err error) {
	if n <= 0 || variance <= 0 {
		return 0, 0, fmt.Errorf("mle: need n > 0 and variance > 0, got n=%d variance=%v", n, variance)
	}
	info = float64(n) / (2 * variance * variance)
	return info, 1 / math.Sqrt(info), nil
}

// ExponentialRateFisher returns I(lambda) = n / lambda^2 and
// SE = lambda/sqrt(n): again a relative error of 1/sqrt(n).
func ExponentialRateFisher(n int, rate float64) (info, se float64, err error) {
	if n <= 0 || rate <= 0 {
		return 0, 0, fmt.Errorf("mle: need n > 0 and rate > 0, got n=%d rate=%v", n, rate)
	}
	info = float64(n) / (rate * rate)
	return info, 1 / math.Sqrt(info), nil
}

// ObservedInformation estimates -l”(theta) numerically by central
// differences. Unlike the expected Fisher information above, the
// observed information uses the curvature of the actual sample's
// log-likelihood. At an interior MLE the two agree asymptotically;
// comparing them is a good sanity check of the analytic formulas.
func ObservedInformation(logLik func(theta float64) float64, theta, h float64) (float64, error) {
	if h <= 0 || math.IsNaN(theta) {
		return 0, fmt.Errorf("mle: need h > 0 and finite theta, got theta=%v h=%v", theta, h)
	}
	d2 := (logLik(theta+h) - 2*logLik(theta) + logLik(theta-h)) / (h * h)
	return -d2, nil
}

// WaldInterval returns estimate +- z*SE, the asymptotic
// Fisher-information confidence interval (z = 1.96 for ~95%).
func WaldInterval(estimate, se, z float64) (lo, hi float64) {
	return estimate - z*se, estimate + z*se
}

// ProfilePoint is one point of a profile log-likelihood curve.
type ProfilePoint struct {
	Theta  float64
	LogLik float64
}

// BernoulliProfile evaluates the Bernoulli log-likelihood on a grid
// of p values: the curve whose peak is p_hat and whose curvature at
// the peak is the observed information.
func BernoulliProfile(k, n int, ps []float64) ([]ProfilePoint, error) {
	out := make([]ProfilePoint, len(ps))
	for i, p := range ps {
		ll, err := BernoulliLogLik(k, n, p)
		if err != nil {
			return nil, err
		}
		out[i] = ProfilePoint{Theta: p, LogLik: ll}
	}
	return out, nil
}
