# `studio/mathcore/reference/` — Independent Differential Oracles

Alternative mathematical solvers and exact invariants used exclusively to verify `studio/mathcore/` outputs from first principles.

## Public Entry Points
- `linalg_ref.py`: rational `Fraction` row reduction, SymPy exact eigenvalues/SVD, determinant & Gram–Schmidt invariants
- `analysis_ref.py`: `mpmath` 30–50-digit derivatives/quadrature, SymPy exact critical points, Lagrange equations, and multivariable Taylor certificates
- `ode_ref.py`, `signal_ref.py`, `complex_ref.py`, `numerical_ref.py`, `probability_ref.py`: independent `dsolve`/ODE invariants, SymPy Fourier/Laplace/Z integrals, residue theorem, high-precision FD checks, and combinatorial/exact PMF checks
- `ml_ref.py`, `ml_seq_ref.py`: closed-form normal equations, KKT/brute-force tree splits, finite-difference MLP backprop checks, scalar `box_iou` & raster `mask_iou`, explicit loop attention, and SymPy `exact_softmax`

## Must Not Do
- **Never import `studio/mathcore/`** (except pure type-independent math invariants); oracle checks must derive results via an independent method.
