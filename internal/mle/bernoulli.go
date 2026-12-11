// Package mle implements maximum likelihood estimation from first
// principles for a handful of classic one- and two-parameter models.
//
// The single idea behind every estimator in this package is
//
//	theta_hat = argmax_theta  sum_i log p(x_i | theta)
//
// Maximising the log-likelihood instead of the likelihood itself is not
// cosmetic: a product of many probabilities underflows to zero in
// float64, while the sum of their logs stays in a comfortable range,
// and log is monotone so the argmax is unchanged.
package mle

import (
	"errors"
	"fmt"
	"math"
)

// ErrEmptyData is returned when an estimator receives no observations.
var ErrEmptyData = errors.New("mle: empty data")

func checkFinite(xs []float64) error {
	if len(xs) == 0 {
		return ErrEmptyData
	}
	for i, x := range xs {
		if math.IsNaN(x) || math.IsInf(x, 0) {
			return fmt.Errorf("mle: data[%d] is not finite: %v", i, x)
		}
	}
	return nil
}

func mean(xs []float64) float64 {
	s := 0.0
	for _, x := range xs {
		s += x
	}
	return s / float64(len(xs))
}

// BernoulliFit summarises an MLE fit for Bernoulli(p) data.
type BernoulliFit struct {
	N      int     // number of trials
	K      int     // number of successes (ones)
	PHat   float64 // MLE: K / N
	LogLik float64 // log-likelihood at PHat
}

// FitBernoulli returns the MLE for Bernoulli(p) from 0/1 data.
//
// Derivation: with k successes in n trials the log-likelihood is
//
//	l(p) = k*log(p) + (n-k)*log(1-p)
//
// Setting l'(p) = k/p - (n-k)/(1-p) = 0 gives p_hat = k/n, the sample
// proportion. The estimator is unbiased (E[k/n] = p) and its variance
// p(1-p)/n is the inverse Fisher information (see fisher.go).
func FitBernoulli(data []int) (BernoulliFit, error) {
	if len(data) == 0 {
		return BernoulliFit{}, ErrEmptyData
	}
	k := 0
	for i, x := range data {
		if x != 0 && x != 1 {
			return BernoulliFit{}, fmt.Errorf("mle: Bernoulli data[%d] = %d, want 0 or 1", i, x)
		}
		k += x
	}
	p := float64(k) / float64(len(data))
	ll, err := BernoulliLogLik(k, len(data), p)
	if err != nil {
		return BernoulliFit{}, err
	}
	return BernoulliFit{N: len(data), K: k, PHat: p, LogLik: ll}, nil
}

// BernoulliLogLik evaluates k*log(p) + (n-k)*log(1-p).
//
// Boundary cases are handled by the convention 0*log(0) = 0, so
// k = n, p = 1 gives log-likelihood 0 (the data are certain under the
// model), while k < n, p = 1 gives -Inf (an observed failure has
// probability zero).
func BernoulliLogLik(k, n int, p float64) (float64, error) {
	if n <= 0 || k < 0 || k > n {
		return 0, fmt.Errorf("mle: need 0 <= k <= n and n > 0, got k=%d n=%d", k, n)
	}
	if p < 0 || p > 1 || math.IsNaN(p) {
		return 0, fmt.Errorf("mle: p must be in [0,1], got %v", p)
	}
	ll := 0.0
	if k > 0 {
		if p == 0 {
			return math.Inf(-1), nil
		}
		ll += float64(k) * math.Log(p)
	}
	if n-k > 0 {
		if p == 1 {
			return math.Inf(-1), nil
		}
		ll += float64(n-k) * math.Log(1-p)
	}
	return ll, nil
}

// BinomialFit summarises an MLE fit for grouped Binomial data:
// several groups, group i having Trials[i] trials and
// Successes[i] successes, all sharing one p.
type BinomialFit struct {
	Groups    int
	Trials    int     // total trials across groups
	Successes int     // total successes across groups
	PHat      float64 // MLE: total successes / total trials
	LogLik    float64 // full log-likelihood, binomial coefficients included
}

// FitBinomial returns the MLE for a shared Binomial p.
//
// The log-likelihood is sum_i [ log C(n_i, k_i) + k_i*log(p) +
// (n_i-k_i)*log(1-p) ]. The binomial coefficients do not depend on p,
// so the maximiser is again the pooled proportion K/N; they are kept
// in LogLik so the value is a true log probability of the counts.
func FitBinomial(successes, trials []int) (BinomialFit, error) {
	if len(successes) == 0 || len(successes) != len(trials) {
		return BinomialFit{}, fmt.Errorf("mle: successes and trials must be non-empty and equal length, got %d and %d", len(successes), len(trials))
	}
	K, N := 0, 0
	for i := range successes {
		if trials[i] <= 0 || successes[i] < 0 || successes[i] > trials[i] {
			return BinomialFit{}, fmt.Errorf("mle: group %d needs 0 <= k <= n, n > 0, got k=%d n=%d", i, successes[i], trials[i])
		}
		K += successes[i]
		N += trials[i]
	}
	p := float64(K) / float64(N)
	ll, err := BinomialLogLik(successes, trials, p)
	if err != nil {
		return BinomialFit{}, err
	}
	return BinomialFit{Groups: len(successes), Trials: N, Successes: K, PHat: p, LogLik: ll}, nil
}

// BinomialLogLik evaluates the full grouped-binomial log-likelihood
// at p, including log C(n_i, k_i) via math.Lgamma (log factorials),
// which stays finite where n! itself would overflow.
func BinomialLogLik(successes, trials []int, p float64) (float64, error) {
	if len(successes) == 0 || len(successes) != len(trials) {
		return 0, fmt.Errorf("mle: successes and trials must be non-empty and equal length")
	}
	ll := 0.0
	for i := range successes {
		n, k := trials[i], successes[i]
		lgN, _ := math.Lgamma(float64(n + 1))
		lgK, _ := math.Lgamma(float64(k + 1))
		lgNK, _ := math.Lgamma(float64(n - k + 1))
		ll += lgN - lgK - lgNK
		part, err := BernoulliLogLik(k, n, p)
		if err != nil {
			return 0, err
		}
		ll += part
	}
	return ll, nil
}
