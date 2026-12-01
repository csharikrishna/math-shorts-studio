# Advanced Education — V6 foundation (experimental)

The existing K–12 workspace is unchanged. Two independent educational domains now share the existing typed VideoPlanV3 and renderer.

- `studio/engineering_math/`: numerical methods, Newton square roots, forward Euler for a first-order linear ODE, exponential Maclaurin series, square-wave Fourier synthesis and symmetric 2x2 eigenvectors.
- `studio/ai_ml/`: gradient descent, ordinary least squares, one-query softmax attention and a binary logistic neuron with stable loss and finite-difference gradient verification.

These are bounded, parameterized mathematical lessons, not claims of comprehensive undergraduate or AI/ML coverage. Numerical inputs are checked, evidence is included in plan provenance, and scene claims are evaluated. No new dependencies or external APIs are required. Plan validation is not visual or publication acceptance.

## Usage (source checkout)

    uv run --frozen python -m studio.advanced list
    uv run --frozen python -m studio.advanced plan engineering_math newton_root --inputs examples/advanced/newton.json --output build/advanced/newton.json
    uv run --frozen python -m studio.advanced verify build/advanced/newton.json
    uv run --frozen python -m studio.pipeline --plan build/advanced/newton.json --backend hyperframes --format widescreen_hd

For the AI/ML example, use `ai_ml softmax_attention --inputs examples/advanced/attention.json` with a different output path. Use unique build/output names and the same format/theme in the planner and renderer. Duration is a target, not a measured final length. The advanced CLI currently generates plans only; the school workspace and its grade-specific publication workflow do not yet expose these tracks. Human review of mathematical narration, rendered frames, caption timing and audio is required.

## Next curriculum milestones

Engineering mathematics: general matrix factorization, multivariable calculus, vector calculus, nonlinear and higher-order differential equations, general Fourier and Laplace transforms, complex analysis, probability and numerical linear algebra.

AI/ML: classification and metrics, regularization and generalization, multivariable logistic regression, PCA/SVD, clustering, neural networks/backpropagation, embeddings, transformer Q/K/V and multihead attention, sequence models, evaluation and responsible deployment.

Add each capability with a bounded input schema, independent mathematical oracle, explicit assumptions, visual contracts, tamper/failure tests and representative decoded media review. Existing construction operations in `studio/ai/world_model.py` should be reused where mathematically applicable. Do not label future topics as supported before implementation.
