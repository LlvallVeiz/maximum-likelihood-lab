package mle

import (
	"fmt"
	"math"
)

// RegressionFit summarises the MLE for simple linear regression
//
//	y_i = Slope*x_i + Intercept + eps_i,   eps_i ~ Normal(0, sigma^2)
type RegressionFit struct {
	N            int
	Slope        float64
	Intercept    float64
	RSS          float64 // residual sum of squares at the fit
	Sigma2MLE    float64 // RSS / n     (biased low, like the Normal variance MLE)
	Sigma2Unbias float64 // RSS / (n-2) (two fitted parameters); NaN if n <= 2
	RSquared     float64
	LogLik       float64 // at (Slope, Intercept, Sigma2MLE)
}

func checkXY(x, y []float64) error {
	if len(x) == 0 || len(x) != len(y) {
		return fmt.Errorf("mle: x and y must be non-empty and equal length, got %d and %d", len(x), len(y))
	}
	if err := checkFinite(x); err != nil {
		return err
	}
	return checkFinite(y)
}

// FitLinearRegression returns the closed-form MLE for 1D linear
// regression with Gaussian noise.
//
// The log-likelihood is
//
//	l(w, b, sigma^2) = -n/2*log(2*pi*sigma^2) - RSS(w,b)/(2*sigma^2)
//
// For any sigma^2, maximising l over (w, b) is exactly minimising the
// residual sum of squares: Gaussian-noise MLE *is* least squares.
// That is why the squared-error loss used all over machine learning
// is not arbitrary — it is the negative log-likelihood of a Gaussian.
// The closed form is w = Sxy/Sxx, b = y_bar - w*x_bar, and the
// variance MLE is RSS/n (biased low by the factor (n-2)/n, because
// two parameters were fitted; RSS/(n-2) is unbiased).
func FitLinearRegression(x, y []float64) (RegressionFit, error) {
	if err := checkXY(x, y); err != nil {
		return RegressionFit{}, err
	}
	n := len(x)
	xBar, yBar := mean(x), mean(y)
	var sxx, sxy, syy float64
	for i := range x {
		dx, dy := x[i]-xBar, y[i]-yBar
		sxx += dx * dx
		sxy += dx * dy
		syy += dy * dy
	}
	if sxx == 0 {
		return RegressionFit{}, fmt.Errorf("mle: all x values are identical; slope is not identifiable")
	}
	w := sxy / sxx
	b := yBar - w*xBar
	rss := RSS(x, y, w, b)
	fit := RegressionFit{
		N:            n,
		Slope:        w,
		Intercept:    b,
		RSS:          rss,
		Sigma2MLE:    rss / float64(n),
		Sigma2Unbias: math.NaN(),
	}
	if n > 2 {
		fit.Sigma2Unbias = rss / float64(n-2)
	}
	if syy > 0 {
		fit.RSquared = 1 - rss/syy
	}
	if fit.Sigma2MLE > 0 {
		ll, err := RegressionLogLik(x, y, w, b, fit.Sigma2MLE)
		if err != nil {
			return RegressionFit{}, err
		}
		fit.LogLik = ll
	} else {
		fit.LogLik = math.Inf(1) // perfect fit: likelihood unbounded as sigma^2 -> 0
	}
	return fit, nil
}

// RSS returns sum_i (y_i - (w*x_i + b))^2.
func RSS(x, y []float64, w, b float64) float64 {
	s := 0.0
	for i := range x {
		r := y[i] - (w*x[i] + b)
		s += r * r
	}
	return s
}

// RegressionLogLik evaluates the Gaussian regression log-likelihood.
func RegressionLogLik(x, y []float64, w, b, sigma2 float64) (float64, error) {
	if err := checkXY(x, y); err != nil {
		return 0, err
	}
	if sigma2 <= 0 || math.IsNaN(sigma2) {
		return 0, fmt.Errorf("mle: sigma2 must be > 0, got %v", sigma2)
	}
	n := float64(len(x))
	return -0.5*n*math.Log(2*math.Pi*sigma2) - RSS(x, y, w, b)/(2*sigma2), nil
}

// RegressionGradient returns d(logLik)/d(w, b) at fixed sigma2:
//
//	dl/dw = sum_i r_i*x_i / sigma2,   dl/db = sum_i r_i / sigma2
//
// with residuals r_i = y_i - (w*x_i + b). Note it is exactly the
// negative gradient of RSS/(2*sigma2): gradient ascent on the
// log-likelihood and gradient descent on squared error are the same
// walk, rescaled.
func RegressionGradient(x, y []float64, w, b, sigma2 float64) (dw, db float64, err error) {
	if err := checkXY(x, y); err != nil {
		return 0, 0, err
	}
	if sigma2 <= 0 || math.IsNaN(sigma2) {
		return 0, 0, fmt.Errorf("mle: sigma2 must be > 0, got %v", sigma2)
	}
	for i := range x {
		r := y[i] - (w*x[i] + b)
		dw += r * x[i]
		db += r
	}
	return dw / sigma2, db / sigma2, nil
}

// GradientAscentResult records a gradient-ascent run on the
// regression log-likelihood.
type GradientAscentResult struct {
	Slope     float64
	Intercept float64
	LogLik    float64   // final log-likelihood
	History   []float64 // log-likelihood before step 1 and after each step
}

// GradientAscentRegression maximises the log-likelihood over (w, b)
// at fixed sigma2 by plain gradient ascent from (w0, b0), as a
// numerical cross-check of the closed form. The caller picks the
// step size; too large a step diverges, which is itself instructive —
// the curvature (Hessian) is -(1/sigma2) * [[sum x^2, sum x],
// [sum x, n]], so stability needs lr < 2*sigma2/lambda_max of that
// matrix. History is returned so callers can verify monotonicity.
func GradientAscentRegression(x, y []float64, w0, b0, sigma2, lr float64, steps int) (GradientAscentResult, error) {
	if err := checkXY(x, y); err != nil {
		return GradientAscentResult{}, err
	}
	if sigma2 <= 0 || lr <= 0 || steps < 0 {
		return GradientAscentResult{}, fmt.Errorf("mle: need sigma2 > 0, lr > 0, steps >= 0, got sigma2=%v lr=%v steps=%d", sigma2, lr, steps)
	}
	w, b := w0, b0
	history := make([]float64, 0, steps+1)
	ll, err := RegressionLogLik(x, y, w, b, sigma2)
	if err != nil {
		return GradientAscentResult{}, err
	}
	history = append(history, ll)
	for s := 0; s < steps; s++ {
		dw, db, err := RegressionGradient(x, y, w, b, sigma2)
		if err != nil {
			return GradientAscentResult{}, err
		}
		w += lr * dw
		b += lr * db
		ll, err = RegressionLogLik(x, y, w, b, sigma2)
		if err != nil {
			return GradientAscentResult{}, err
		}
		history = append(history, ll)
	}
	return GradientAscentResult{Slope: w, Intercept: b, LogLik: ll, History: history}, nil
}
