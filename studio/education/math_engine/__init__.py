"""Seeded, grade- and difficulty-aware deterministic K-12 mathematics engine (no eval())."""

from __future__ import annotations

from studio.education.math_engine.models import (
    PracticeQuestion,
    WorkedExample,
    _canonical_choice_key,
    _distinct_randomized_choices,
    safe_numeric_from_sympy_str,
)
from studio.education.math_engine.solvers import (
    array_multiplication_facts,
    calculus_secant_to_tangent,
    exact_area_perimeter,
    exact_coordinate_slope,
    exact_decimal_add,
    exact_definite_integral,
    exact_division_sharing,
    exact_exponents_powers,
    exact_factors_multiples,
    exact_fraction_add,
    exact_fraction_equivalent,
    exact_statistics_mean_median,
    exact_whole_addition,
    exact_whole_subtraction,
    integer_number_line_op,
    place_value_decompose,
    ratio_and_percentage_steps,
    right_triangle_trig,
    solve_linear_equation_steps,
    solve_quadratic_steps,
)
from studio.education.math_engine.examples import (
    generate_worked_example,
    sample_capability_params,
)
from studio.education.math_engine.practice import generate_practice_question

__all__ = [
    "PracticeQuestion",
    "WorkedExample",
    "_canonical_choice_key",
    "_distinct_randomized_choices",
    "array_multiplication_facts",
    "calculus_secant_to_tangent",
    "exact_area_perimeter",
    "exact_coordinate_slope",
    "exact_decimal_add",
    "exact_definite_integral",
    "exact_division_sharing",
    "exact_exponents_powers",
    "exact_factors_multiples",
    "exact_fraction_add",
    "exact_fraction_equivalent",
    "exact_statistics_mean_median",
    "exact_whole_addition",
    "exact_whole_subtraction",
    "generate_practice_question",
    "generate_worked_example",
    "integer_number_line_op",
    "place_value_decompose",
    "ratio_and_percentage_steps",
    "right_triangle_trig",
    "safe_numeric_from_sympy_str",
    "sample_capability_params",
    "solve_linear_equation_steps",
    "solve_quadratic_steps",
]
