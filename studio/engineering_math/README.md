# Engineering Mathematics Track

Independent undergraduate track built over deterministic `studio/mathcore/` engines and verified against independent `studio/mathcore/reference/` oracles before any scene compiles. Does not alter the K–12 registry in `studio/education/`.

## Modules (88 Capabilities, 143 / 144 Curriculum Topics)

| Module | Category | Capabilities | Scope Notes |
|---|---|---:|---|
| `linear_algebra.py` | `linear_algebra` | 16 | Vectors, dot/projection, span/basis, transforms/determinant, elimination, eigenvalues, QR/LU/SVD, quadratic forms, condition number |
| `calculus.py` | `multivariable_calculus` | 11 | Partials, directional derivatives/gradients, tangent planes, Jacobian, chain rule, critical points, Lagrange multipliers, multiple integrals, 2D Taylor |
| `vector_calculus.py` | `vector_calculus` | 9 | Scalar/vector fields, divergence, curl, conservative potentials, line/surface/flux integrals, Green's, Divergence, and Stokes' theorems |
| `differential_equations.py` | `differential_equations` | 9 | First-order separable/linear ODEs, growth models, 2nd-order forced ODEs, SHM/damped oscillators, resonance, linear/nonlinear phase portraits, heat/wave/Laplace PDEs |
| `transforms.py` | `transforms_signals` | 13 | Fourier series & Gibbs phenomenon, CFT, DFT, FFT butterflies, convolution, correlation, sampling/aliasing, FIR filtering, Laplace, poles/zeros, Z-transform, STFT |
| `complex_analysis.py` | `complex_analysis` | 7 | Polar multiplication, Euler's formula, roots of unity, Cauchy–Riemann, conformal maps, contour integrals, singularities & residue theorem |
| `numerical_methods.py` | `numerical_methods` | 13 | Bisection, Newton–Raphson, secant, fixed point, Lagrange/Newton interpolation, differentiation, trapezoid, Simpson's rule, Taylor series, Euler, RK4, stability (`Numerical linear systems` left uncovered) |
| `probability.py` | `probability_statistics` | 10 | PMF/PDF/CDF, expectation/variance, covariance/correlation, Binomial/Poisson, Normal/Exponential, Bayes' theorem, LLN/CLT, confidence intervals/t-tests, Monte Carlo, Markov chains & random walks |

See [`docs/curriculum-coverage.md`](../../docs/curriculum-coverage.md) and `python -m studio.advanced list --domain engineering_math`.

## Must Not Do
- Never implement numerical/symbolic algorithms inside capability modules; call `studio/mathcore/` and verify against `studio/mathcore/reference/`.
