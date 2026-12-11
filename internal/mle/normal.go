package mle

import (
	"fmt"
	"math"
)

// NormalFit summarises an MLE fit for Normal(mu, sigma^2), and places
// the biased MLE variance next to the unbiased sample variance so the
// 1/n vs 1/(n-1) distinction is impossible to miss.
type NormalFit struct {
	N           int
	MuHat       float64 // MLE of mu: sample mean (also unbiased)
	VarMLE      float64 // MLE of sigma^2: sum (x-mu_hat)^2 / n   (biased low)
	StdMLE      float64 // sqrt(VarMLE)
	VarUnbiased float64 // sum (x-mu_hat)^2 / (n-1)  (Bessel correction); NaN if n = 1
	StdUnbiased float64
	LogLik      float64 // log-likelihood at (MuHat, VarMLE)
}

// FitNormal returns the joint MLE for Normal(mu, sigma^2).
//
//	l(mu, sigma^2) = -n/2*log(2*pi*sigma^2) - sum(x_i-mu)^2/(2*sigma^2)
//
// Maximising over mu gives the sample mean for any sigma^2. Plugging
// mu_hat in and maximising over sigma^2 gives the average squared
// deviation with divisor n, not n-1. Because mu_hat was itself fitted
// to the same data, the residuals are systematically a little too
// small: E[VarMLE] = (n-1)/n * sigma^2. Dividing by n-1 (Bessel's
// correction) removes exactly that factor and is unbiased. The MLE
// is still consistent: the bias factor (n-1)/n tends to 1.
func FitNormal(xs []float64) (NormalFit, error) {
	if err := checkFinite(xs); err != nil {
		return NormalFit{}, err
	}
	mu := mean(xs)
	ss := 0.0
	for _, x := range xs {
		d := x - mu
		ss += d * d
	}
	n := len(xs)
	varMLE := ss / float64(n)
	fit := NormalFit{
		N:           n,
		MuHat:       mu,
		VarMLE:      varMLE,
		StdMLE:      math.Sqrt(varMLE),
		VarUnbiased: math.NaN(),
		StdUnbiased: math.NaN(),
	}
	if n > 1 {
		fit.VarUnbiased = ss / float64(n-1)
		fit.StdUnbiased = math.Sqrt(fit.VarUnbiased)
	}
	if varMLE > 0 {
		ll, err := NormalLogLik(xs, mu, varMLE)
		if err != nil {
			return NormalFit{}, err
		}
		fit.LogLik = ll
	} else {
		// All observations identical: the likelihood is unbounded as
		// sigma^2 -> 0 around mu_hat. Report +Inf rather than a
		// fabricated finite number.
		fit.LogLik = math.Inf(1)
	}
	return fit, nil
}

// NormalLogLik evaluates the Normal(mu, variance) log-likelihood.
func NormalLogLik(xs []float64, mu, variance float64) (float64, error) {
	if err := checkFinite(xs); err != nil {
		return 0, err
	}
	if variance <= 0 || math.IsNaN(variance) || math.IsNaN(mu) {
		return 0, fmt.Errorf("mle: need variance > 0 and finite mu, got mu=%v variance=%v", mu, variance)
	}
	ss := 0.0
	for _, x := range xs {
		d := x - mu
		ss += d * d
	}
	n := float64(len(xs))
	return -0.5*n*math.Log(2*math.Pi*variance) - ss/(2*variance), nil
}

// NormalMeanProfile returns the profile log-likelihood for mu: for
// each candidate mu, sigma^2 is replaced by its conditional MLE
// sum(x_i-mu)^2/n. Profiling eliminates the nuisance parameter and
// shows how sharply the data pin down mu; the curve peaks at the
// sample mean. (With sigma^2 known instead, the profile is an exact
// parabola; profiling sigma^2 makes the tails heavier, which is the
// geometry behind the t distribution.)
func NormalMeanProfile(xs []float64, mus []float64) ([]float64, error) {
	if err := checkFinite(xs); err != nil {
		return nil, err
	}
	out := make([]float64, len(mus))
	for i, mu := range mus {
		ss := 0.0
		for _, x := range xs {
			d := x - mu
			ss += d * d
		}
		variance := ss / float64(len(xs))
		if variance == 0 {
			out[i] = math.Inf(1)
			continue
		}
		ll, err := NormalLogLik(xs, mu, variance)
		if err != nil {
			return nil, err
		}
		out[i] = ll
	}
	return out, nil
}
