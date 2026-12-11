package mle

import (
	"fmt"
	"math"
	"math/rand"
)

// Seeded sampling: every sampler takes an explicit seed and builds
// its own math/rand source, so demos and tests are bit-for-bit
// reproducible. Sampling from the fitted model and re-estimating is
// the quickest way to see estimator behaviour (bias, spread) with
// your own eyes instead of trusting asymptotics.

// SampleBernoulli draws n Bernoulli(p) values (0/1) with the given seed.
func SampleBernoulli(n int, p float64, seed int64) ([]int, error) {
	if n < 0 || p < 0 || p > 1 || math.IsNaN(p) {
		return nil, fmt.Errorf("mle: need n >= 0 and 0 <= p <= 1, got n=%d p=%v", n, p)
	}
	rng := rand.New(rand.NewSource(seed))
	out := make([]int, n)
	for i := range out {
		if rng.Float64() < p {
			out[i] = 1
		}
	}
	return out, nil
}

// SamplePoisson draws n Poisson(lambda) counts with Knuth's
// algorithm: count how many uniform(0,1) factors can be multiplied
// before the product drops below exp(-lambda). It is exact but
// O(lambda) per draw, so lambda is capped at 30 here — plenty for a
// teaching lab; large lambda would switch to a transformed-rejection
// or normal-approximation method.
func SamplePoisson(n int, lambda float64, seed int64) ([]int, error) {
	if n < 0 || lambda <= 0 || lambda > 30 || math.IsNaN(lambda) {
		return nil, fmt.Errorf("mle: need n >= 0 and 0 < lambda <= 30, got n=%d lambda=%v", n, lambda)
	}
	rng := rand.New(rand.NewSource(seed))
	limit := math.Exp(-lambda)
	out := make([]int, n)
	for i := range out {
		k := 0
		prod := 1.0
		for {
			prod *= rng.Float64()
			if prod <= limit {
				break
			}
			k++
		}
		out[i] = k
	}
	return out, nil
}

// SampleNormal draws n Normal(mu, sigma^2) values. math/rand's
// NormFloat64 uses the Ziggurat algorithm; we only rescale it.
func SampleNormal(n int, mu, sigma float64, seed int64) ([]float64, error) {
	if n < 0 || sigma < 0 || math.IsNaN(mu) || math.IsNaN(sigma) {
		return nil, fmt.Errorf("mle: need n >= 0, sigma >= 0, finite mu, got n=%d mu=%v sigma=%v", n, mu, sigma)
	}
	rng := rand.New(rand.NewSource(seed))
	out := make([]float64, n)
	for i := range out {
		out[i] = mu + sigma*rng.NormFloat64()
	}
	return out, nil
}

// SampleExponential draws n Exponential(rate) waiting times by
// inverse-CDF sampling: if U ~ Uniform(0,1) then -log(1-U)/rate is
// Exponential(rate). 1-U is used instead of U so the log argument is
// in (0,1] and never exactly 0.
func SampleExponential(n int, rate float64, seed int64) ([]float64, error) {
	if n < 0 || rate <= 0 || math.IsNaN(rate) {
		return nil, fmt.Errorf("mle: need n >= 0 and rate > 0, got n=%d rate=%v", n, rate)
	}
	rng := rand.New(rand.NewSource(seed))
	out := make([]float64, n)
	for i := range out {
		out[i] = -math.Log(1-rng.Float64()) / rate
	}
	return out, nil
}
