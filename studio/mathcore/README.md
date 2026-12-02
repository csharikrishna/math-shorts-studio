# `studio/mathcore/` — Verified Mathematics & Scientific Compute Engines

Pure deterministic numerical and symbolic computation kernels backing all 88 Engineering Mathematics capabilities (`NumPy` and `SymPy` only).

## Public Entry Points
- `linalg.py`: matrix transforms, determinants, Gauss elimination, LU/QR/SVD, eigenvectors, pseudoinverse, quadratic forms, condition numbers
- `calculus.py`: partial derivatives, gradients, Jacobians, Hessians, critical points, Lagrange multipliers, Gauss–Legendre multiple integrals, multi-variable Taylor
- `vector_calculus.py`: scalar/vector fields, divergence, curl, conservative potentials, Green/Stokes/Gauss flux & circulation integrals
- `ode.py`: exact linear constant-coefficient systems, phase portraits, Euler/RK4/Cash–Karp RK45 trajectories, equilibria, heat/wave PDE solvers
- `signals.py`: Fourier series, Gibbs overshoot, DFT/FFT spectrum, circular/linear convolution, Laplace & Z-transform helpers
- `complex_analysis.py`: Cauchy–Riemann checks, conformal maps, harmonic conjugates, contour integrals, Laurent series, residue theorem
- `numerical.py`: fixed-point, Newton/secant/bisection roots, finite-difference error bounds, quadrature errors, step-size stability
- `probability.py`: discrete/continuous distributions, Bayes updates, Markov chains, Monte Carlo, LLN/CLT, MLE/MAP, ANOVA/chi-square

## Must Not Do
- Never import `studio/advanced/`, `studio/education/`, LLM providers, or renderer code; never make network/LLM calls or emit UI copy.
