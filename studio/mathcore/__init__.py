"""mathcore: the single home of numerical and symbolic algorithms for advanced lessons.

Engines (``linalg``, ``calculus``, ``optimize``, ``ode``, ``probability``, ``signals``,
``complex_analysis`` and ``ml/*``) implement each algorithm once. Capability modules in
``studio.engineering_math`` and ``studio.ai_ml`` are thin layers that validate inputs, call
an engine, and describe the teaching. ``studio.mathcore.reference`` holds independent
oracles (exact SymPy, closed forms, brute force) used only for verification.
"""
