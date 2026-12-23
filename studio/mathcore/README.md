# `studio/mathcore/` — Verified Mathematics & Scientific Compute Engines

Pure deterministic numerical and symbolic computation kernels backing all **176 capabilities** (88 Engineering Mathematics in `studio/engineering_math/` and 88 AI & Machine Learning in `studio/ai_ml/`), using `NumPy` and `SymPy` only.

## Public Entry Points
- `linalg.py`: matrix transforms, determinants, Gauss elimination, LU/QR/SVD, eigenvectors, pseudoinverse, quadratic forms, condition numbers
- `calculus/`: partial derivatives, gradients, Jacobians, Hessians, critical points, Lagrange multipliers, Gauss–Legendre multiple integrals, multi-variable Taylor, and vector calculus (`core.py`, `differential.py`, `integration.py`, `vector.py`)
- `optimize.py`: unconstrained/constrained optimization, gradient descent, momentum, Adam, Newton's method, simplex/LP helpers
- `ode/`: exact linear constant-coefficient systems, phase portraits, Euler/RK4/Cash–Karp RK45 trajectories, equilibria, heat/wave PDE solvers (`solvers.py`, `systems.py`, `pdes.py`)
- `signals.py`: Fourier series, Gibbs overshoot, DFT/FFT spectrum, circular/linear convolution, Laplace & Z-transform helpers
- `complex_analysis.py`: Cauchy–Riemann checks, conformal maps, harmonic conjugates, contour integrals, Laurent series, residue theorem
- `roots_interp.py`: fixed-point, Newton/secant/bisection roots, Lagrange/Newton interpolation
- `probability/`: discrete/continuous distributions, Bayes updates, Markov chains, Monte Carlo, LLN/CLT, intervals, hypothesis tests, stochastic processes (`distributions.py`, `inference.py`, `processes.py`)
- `ml/`: supervised, unsupervised, neural, attention/transformer, vision, text, and generative AI kernels — see [ml/README.md](ml/README.md)
- `reference/`: independent differential oracles (`SymPy`, `mpmath`, exact `Fraction`, brute force, finite differences) — see [reference/README.md](reference/README.md)

## Must Not Do
- Never import `studio/advanced/`, `studio/education/`, LLM providers, or renderer code; never make network/LLM calls or emit UI copy.
