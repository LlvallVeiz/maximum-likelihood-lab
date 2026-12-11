package mle

import (
	"math"
	"testing"
)

// Hand calculation: x = [1,2,3], y = [2,4,5].
// x_bar = 2, y_bar = 11/3. Sxy = (-1)(-5/3) + 0 + (1)(4/3) = 3,
// Sxx = 2, so slope = 3/2 and intercept = 11/3 - 3 = 2/3.
// Predictions: 13/6, 11/3, 31/6; residuals: -1/6, 1/3, -1/6;
// RSS = 1/36 + 1/9 + 1/36 = 1/6. sigma2_MLE = RSS/3 = 1/18,
// sigma2_unbiased = RSS/(3-2) = 1/6.
func TestRegressionHandCalc(t *testing.T) {
	x := []float64{1, 2, 3}
	y := []float64{2, 4, 5}
	fit, err := FitLinearRegression(x, y)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "slope", fit.Slope, 1.5, 1e-12)
	approx(t, "intercept", fit.Intercept, 2.0/3.0, 1e-12)
	approx(t, "RSS", fit.RSS, 1.0/6.0, 1e-12)
	approx(t, "sigma2_MLE (RSS/n)", fit.Sigma2MLE, 1.0/18.0, 1e-12)
	approx(t, "sigma2_unbiased (RSS/(n-2))", fit.Sigma2Unbias, 1.0/6.0, 1e-12)
	// Syy = 25/9 + 1/9 + 16/9 = 42/9 = 14/3; R^2 = 1 - (1/6)/(14/3)
	// = 1 - 1/28 = 27/28.
	approx(t, "R^2", fit.RSquared, 27.0/28.0, 1e-12)

	// Perfect line y = 2x + 1: RSS = 0, slope/intercept exact.
	fit, err = FitLinearRegression([]float64{0, 1, 2, 3}, []float64{1, 3, 5, 7})
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "perfect slope", fit.Slope, 2, 1e-12)
	approx(t, "perfect intercept", fit.Intercept, 1, 1e-12)
	approx(t, "perfect RSS", fit.RSS, 0, 1e-12)
	approx(t, "perfect R^2", fit.RSquared, 1, 1e-12)

	if _, err := FitLinearRegression([]float64{1, 1}, []float64{2, 3}); err == nil {
		t.Error("constant x should error (slope not identifiable)")
	}
}

// MLE = least squares: at fixed sigma2, maximising the log-likelihood
// over (w, b) must give the same answer as minimising RSS. Checked
// three ways: the closed form beats perturbed parameters on both
// criteria, the gradient vanishes there, and gradient ascent on the
// log-likelihood converges to the closed form.
func TestRegressionMLEEqualsLeastSquares(t *testing.T) {
	x := []float64{0, 1, 2, 3, 4, 5}
	y := []float64{1.1, 2.9, 5.2, 6.8, 9.1, 11.0}
	fit, err := FitLinearRegression(x, y)
	if err != nil {
		t.Fatal(err)
	}
	sigma2 := fit.Sigma2MLE
	for _, d := range [][2]float64{{0.1, 0}, {-0.1, 0}, {0, 0.1}, {0, -0.1}, {0.05, -0.05}} {
		w, b := fit.Slope+d[0], fit.Intercept+d[1]
		if RSS(x, y, w, b) <= fit.RSS {
			t.Errorf("RSS at perturbed (%v,%v) should exceed RSS at MLE", w, b)
		}
		ll, err := RegressionLogLik(x, y, w, b, sigma2)
		if err != nil {
			t.Fatal(err)
		}
		llMLE, err := RegressionLogLik(x, y, fit.Slope, fit.Intercept, sigma2)
		if err != nil {
			t.Fatal(err)
		}
		if ll >= llMLE {
			t.Errorf("logLik at perturbed (%v,%v) should be below logLik at MLE", w, b)
		}
	}

	// Gradient of the log-likelihood vanishes at the MLE (normal
	// equations), and matches central finite differences elsewhere.
	dw, db, err := RegressionGradient(x, y, fit.Slope, fit.Intercept, sigma2)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "dl/dw at MLE", dw, 0, 1e-9)
	approx(t, "dl/db at MLE", db, 0, 1e-9)

	w0, b0, h := 0.5, -1.0, 1e-6
	dw, db, err = RegressionGradient(x, y, w0, b0, sigma2)
	if err != nil {
		t.Fatal(err)
	}
	ll := func(w, b float64) float64 {
		v, _ := RegressionLogLik(x, y, w, b, sigma2)
		return v
	}
	approx(t, "dl/dw vs finite diff", dw, (ll(w0+h, b0)-ll(w0-h, b0))/(2*h), 1e-4)
	approx(t, "dl/db vs finite diff", db, (ll(w0, b0+h)-ll(w0, b0-h))/(2*h), 1e-4)

	// Gradient ascent on the log-likelihood from (0,0) converges to
	// the closed form, monotonically. Curvature scale: X^T X has
	// lambda_max ~ 71 for this x, sigma2 ~ 0.03, so stability needs
	// lr < 2*sigma2/71 ~ 8.5e-4; lr = 2e-4 is safely inside. The
	// slow direction (lambda_min ~ 2.9) contracts by roughly
	// 1 - lr*lambda_min/sigma2 ~ 0.98 per step, so 2000 steps is
	// far more than enough.
	res, err := GradientAscentRegression(x, y, 0, 0, sigma2, 2e-4, 2000)
	if err != nil {
		t.Fatal(err)
	}
	approx(t, "gradient-ascent slope", res.Slope, fit.Slope, 1e-3)
	approx(t, "gradient-ascent intercept", res.Intercept, fit.Intercept, 1e-3)
	for i := 1; i < len(res.History); i++ {
		if res.History[i] < res.History[i-1]-1e-9 {
			t.Fatalf("log-likelihood decreased at step %d: %v -> %v", i, res.History[i-1], res.History[i])
		}
	}
	if math.Abs(res.LogLik-fit.LogLik) > 1e-3 {
		t.Errorf("gradient-ascent logLik %v, want ~ closed-form %v", res.LogLik, fit.LogLik)
	}
}
