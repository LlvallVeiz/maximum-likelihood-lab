package mle

import (
	"fmt"
	"math"
)

// PoissonFit summarises an MLE fit for Poisson(lambda) count data.
type PoissonFit struct {
	N         int
	Sum       int
	LambdaHat float64 // MLE: sample mean of the counts
	LogLik    float64
}

// FitPoisson returns the MLE for Poisson(lambda).
//
//	l(lambda) = (sum k_i)*log(lambda) - n*lambda - sum log(k_i!)
//	l'(lambda) = (sum k_i)/lambda - n = 0   =>   lambda_hat = mean(k)
//
// The mean is also the variance of a Poisson, so the fitted model
// predicts Var = lambda_hat; comparing it with the sample variance is
// the classic overdispersion check.
func FitPoisson(counts []int) (PoissonFit, error) {
	if len(counts) == 0 {
		return PoissonFit{}, ErrEmptyData
	}
	sum := 0
	for i, k := range counts {
		if k < 0 {
			return PoissonFit{}, fmt.Errorf("mle: Poisson count[%d] = %d, want >= 0", i, k)
		}
		sum += k
	}
	lambda := float64(sum) / float64(len(counts))
	ll, err := PoissonLogLik(counts, lambda)
	if err != nil {
		return PoissonFit{}, err
	}
	return PoissonFit{N: len(counts), Sum: sum, LambdaHat: lambda, LogLik: ll}, nil
}

// PoissonLogLik evaluates sum_i [ k_i*log(lambda) - lambda - log(k_i!) ].
// lambda = 0 is the degenerate limit: log-likelihood 0 if every count
// is 0, -Inf otherwise.
func PoissonLogLik(counts []int, lambda float64) (float64, error) {
	if len(counts) == 0 {
		return 0, ErrEmptyData
	}
	if lambda < 0 || math.IsNaN(lambda) {
		return 0, fmt.Errorf("mle: lambda must be >= 0, got %v", lambda)
	}
	ll := 0.0
	for _, k := range counts {
		if k < 0 {
			return 0, fmt.Errorf("mle: Poisson count = %d, want >= 0", k)
		}
		lg, _ := math.Lgamma(float64(k + 1))
		if k > 0 {
			if lambda == 0 {
				return math.Inf(-1), nil
			}
			ll += float64(k) * math.Log(lambda)
		}
		ll -= lambda + lg
	}
	return ll, nil
}

// ExponentialFit summarises an MLE fit for Exponential(rate) waiting
// times. Both parametrisations are reported: rate lambda (events per
// unit time) and mean theta = 1/lambda (mean waiting time).
type ExponentialFit struct {
	N       int
	Mean    float64 // sample mean = MLE of theta
	RateHat float64 // MLE of lambda: 1 / mean
	LogLik  float64
}

// FitExponential returns the MLE for Exponential(rate).
//
//	l(lambda) = n*log(lambda) - lambda * sum(x_i)
//	l'(lambda) = n/lambda - sum(x_i) = 0   =>   lambda_hat = 1/mean(x)
//
// Note the MLE of the mean is the sample mean (unbiased), but
// 1/mean is a biased estimator of the rate in small samples: by
// Jensen's inequality E[1/x_bar] > 1/E[x_bar]. MLEs are invariant
// under reparametrisation, not unbiasedness.
func FitExponential(xs []float64) (ExponentialFit, error) {
	if err := checkFinite(xs); err != nil {
		return ExponentialFit{}, err
	}
	for i, x := range xs {
		if x < 0 {
			return ExponentialFit{}, fmt.Errorf("mle: Exponential data[%d] = %v, want >= 0", i, x)
		}
	}
	m := mean(xs)
	if m == 0 {
		return ExponentialFit{}, fmt.Errorf("mle: all observations are zero; rate MLE is +Inf")
	}
	rate := 1 / m
	ll, err := ExponentialLogLik(xs, rate)
	if err != nil {
		return ExponentialFit{}, err
	}
	return ExponentialFit{N: len(xs), Mean: m, RateHat: rate, LogLik: ll}, nil
}

// ExponentialLogLik evaluates n*log(rate) - rate*sum(x_i).
func ExponentialLogLik(xs []float64, rate float64) (float64, error) {
	if err := checkFinite(xs); err != nil {
		return 0, err
	}
	if rate <= 0 || math.IsNaN(rate) {
		return 0, fmt.Errorf("mle: rate must be > 0, got %v", rate)
	}
	sum := 0.0
	for _, x := range xs {
		if x < 0 {
			return 0, fmt.Errorf("mle: Exponential data = %v, want >= 0", x)
		}
		sum += x
	}
	return float64(len(xs))*math.Log(rate) - rate*sum, nil
}
