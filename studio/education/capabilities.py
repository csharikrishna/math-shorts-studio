"""Discoverable typed mathematical capability registry for K-12 instructional planning."""

from __future__ import annotations

import re
from typing import Any, Literal
from pydantic import BaseModel, Field

from studio.education.profiles import GradeBand, grade_to_band


class MathCapability(BaseModel):
    """Typed specification of a supported deterministic mathematical teaching capability."""

    capability_id: str
    title: str
    subject: str = "Mathematics"
    supported_grade_bands: list[GradeBand]
    required_inputs: list[str]
    output_fields: list[str]
    valid_input_ranges: str
    assumptions: list[str] = Field(default_factory=list)
    learning_objectives: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)
    compatible_visuals: list[str] = Field(default_factory=list)
    topic_keywords: list[str] = Field(default_factory=list)
    anti_keywords: list[str] = Field(default_factory=list)


class CapabilityResolution(BaseModel):
    """Explicit result of resolving a user topic against supported capabilities (never silently substitutes)."""

    supported: bool
    requested_topic: str
    requested_grade: int
    capability: MathCapability | None = None
    reason: str = ""
    grade_fit_warning: str = ""
    available_capability_ids: list[str] = Field(default_factory=list)


MATH_CAPABILITIES: dict[str, MathCapability] = {
    "addition_concrete": MathCapability(
        capability_id="addition_concrete",
        title="Concrete Whole-Number Addition",
        supported_grade_bands=["1-2", "3-5"],
        required_inputs=["a (int >= 0)", "b (int >= 0)"],
        output_fields=["sum", "steps", "group_counts"],
        valid_input_ranges="Integers 0 <= a, b <= 20 (concrete counting objects)",
        assumptions=["Non-negative whole numbers representing physical items"],
        learning_objectives=["Combine two disjoint sets of concrete objects and count the total", "Write addition equations with + and ="],
        prerequisites=["Counting objects 1 to 10"],
        compatible_visuals=["counting_group", "number_line", "concept_card"],
        topic_keywords=["addition", "adding objects", "sum", "plus", "combine", "counting on"],
        anti_keywords=["fraction", "integer", "negative", "polynomial", "vector", "matrix"],
    ),
    "place_value": MathCapability(
        capability_id="place_value",
        title="Place Value Decomposition (Tens & Ones / Hundreds)",
        supported_grade_bands=["1-2", "3-5"],
        required_inputs=["n (int 10..999)"],
        output_fields=["hundreds", "tens", "ones", "expanded"],
        valid_input_ranges="Whole numbers 10 <= n <= 999",
        assumptions=["Base-10 positional notation"],
        learning_objectives=["Group items into bundles of tens and leftover ones", "Express numbers in expanded form"],
        prerequisites=["Counting by ones and tens"],
        compatible_visuals=["array_grid", "counting_group", "concept_card"],
        topic_keywords=["place value", "tens and ones", "expanded form", "hundreds", "base ten", "digit value"],
        anti_keywords=["fraction", "decimal", "trigonometry", "derivative"],
    ),
    "multiplication_array": MathCapability(
        capability_id="multiplication_array",
        title="Multiplication Using Rectangular Arrays",
        supported_grade_bands=["1-2", "3-5", "6-8"],
        required_inputs=["rows (int 1..10)", "cols (int 1..10)"],
        output_fields=["product", "repeated_addition", "commutative_form"],
        valid_input_ranges="Positive integers 1 <= rows, cols <= 10",
        assumptions=["Equal-sized rows and columns form a rectangular array"],
        learning_objectives=["Model multiplication as equal rows of objects", "Connect arrays to repeated addition and commutativity"],
        prerequisites=["Skip counting and whole-number addition"],
        compatible_visuals=["array_grid", "counting_group", "concept_card"],
        topic_keywords=["multiplication", "multiply", "array", "times", "equal groups", "product"],
        anti_keywords=["matrix", "dot product", "fraction", "trigonometry"],
    ),
    "equivalent_fractions": MathCapability(
        capability_id="equivalent_fractions",
        title="Equivalent Fractions via Equal Partitioning",
        supported_grade_bands=["3-5", "6-8"],
        required_inputs=["num (int >= 1)", "den (int >= 2)", "scale_factor (int >= 2)"],
        output_fields=["base", "equivalent", "factor", "steps"],
        valid_input_ranges="Proper fractions 1 <= num < den <= 12, integer scale 2 <= k <= 6",
        assumptions=["Splitting each part into k equal sub-parts leaves the total shaded portion unchanged"],
        learning_objectives=["Recognize why splitting equal parts creates equivalent fractions", "Multiply numerator and denominator by the same factor"],
        prerequisites=["Equal parts of a whole and unit fractions"],
        compatible_visuals=["fraction_bar", "fraction_circle", "number_line", "concept_card"],
        topic_keywords=["equivalent fraction", "equivalent", "simplifying fraction", "reduce fraction", "halves and quarters"],
        anti_keywords=["different denominator", "add fraction", "subtract fraction", "trigonometry", "derivative"],
    ),
    "fraction_addition": MathCapability(
        capability_id="fraction_addition",
        title="Adding Fractions with Unlike Denominators",
        supported_grade_bands=["3-5", "6-8"],
        required_inputs=["a_num", "a_den", "b_num", "b_den"],
        output_fields=["lcd", "eq_a", "eq_b", "sum_simplified", "steps"],
        valid_input_ranges="Positive proper fractions with denominators 2..12",
        assumptions=["Pieces can only be added directly after partitioning to a common unit size (LCD)"],
        learning_objectives=["Rewrite unlike fractions with a common denominator", "Add equal-sized parts accurately using exact rational arithmetic"],
        prerequisites=["Numerator, denominator, and equivalent fractions"],
        compatible_visuals=["fraction_bar", "fraction_circle", "concept_card"],
        topic_keywords=["adding fractions", "unlike denominators", "different denominators", "common denominator", "fraction sum", "add fractions"],
        anti_keywords=["decimal", "percentage", "derivative", "trigonometry"],
    ),
    "integer_number_line": MathCapability(
        capability_id="integer_number_line",
        title="Integers & Directed Motion on a Number Line",
        supported_grade_bands=["6-8", "9-10"],
        required_inputs=["start (int)", "delta (int)"],
        output_fields=["start", "delta", "result", "direction", "steps"],
        valid_input_ranges="Integers -15 <= start, delta <= 15",
        assumptions=["Positive delta moves right; negative delta moves left on an oriented number line"],
        learning_objectives=["Locate positive and negative integers on a number line", "Compute directed integer addition and subtraction"],
        prerequisites=["Whole numbers and ordering on a ray"],
        compatible_visuals=["number_line", "concept_card"],
        topic_keywords=["integer", "negative number", "number line", "signed number", "directed number"],
        anti_keywords=["fraction", "addition using objects", "trigonometry", "derivative"],
    ),
    "ratios_percentages": MathCapability(
        capability_id="ratios_percentages",
        title="Ratios, Proportions & Percentages",
        supported_grade_bands=["3-5", "6-8", "9-10"],
        required_inputs=["part (int >= 1)", "whole (int >= part)"],
        output_fields=["ratio", "fraction", "decimal", "percent"],
        valid_input_ranges="Positive integers 1 <= part <= whole <= 200",
        assumptions=["Percent expresses a part-to-whole ratio scaled to 100 equal parts"],
        learning_objectives=["Convert a part-to-whole ratio into an equivalent percentage", "Compare quantities using parts per hundred"],
        prerequisites=["Division and equivalent fractions"],
        compatible_visuals=["fraction_bar", "array_grid", "bar_chart", "concept_card"],
        topic_keywords=["ratio", "percent", "percentage", "proportion", "comparing quantities", "per hundred"],
        anti_keywords=["trigonometry", "derivative", "quadratic"],
    ),
    "linear_equation": MathCapability(
        capability_id="linear_equation",
        title="Solving One-Variable Linear Equations by Balance",
        supported_grade_bands=["6-8", "9-10"],
        required_inputs=["a", "b", "c", "d (for ax + b = cx + d)"],
        output_fields=["equation", "solution", "steps"],
        valid_input_ranges="Integers with a != c so a unique rational solution exists",
        assumptions=["Applying the same valid operation to both sides preserves equality"],
        learning_objectives=["Maintain balance on both sides of an equation", "Isolate the variable x and check by substitution"],
        prerequisites=["Variables, like terms, and inverse arithmetic operations"],
        compatible_visuals=["equation_balance", "axes", "function_plot", "concept_card"],
        topic_keywords=["linear equation", "solve for x", "balance scale", "equation balance", "one variable"],
        anti_keywords=["quadratic", "differential", "system of", "trigonometry"],
    ),
    "quadratic_equation": MathCapability(
        capability_id="quadratic_equation",
        title="Quadratic Equations, Parabolas & Roots",
        supported_grade_bands=["9-10", "11-12"],
        required_inputs=["a", "b", "c (for ax^2 + bx + c = 0)"],
        output_fields=["equation", "discriminant", "roots", "vertex"],
        valid_input_ranges="Integer coefficients with a != 0 and real discriminant b^2 - 4ac >= 0",
        assumptions=["Real roots correspond to x-intercepts of the parabola y = ax^2 + bx + c"],
        learning_objectives=["Connect roots of ax^2 + bx + c = 0 to x-intercepts and vertex symmetry", "Compute exact roots using discriminant and factoring"],
        prerequisites=["Linear equations and factoring polynomials"],
        compatible_visuals=["axes", "function_plot", "point", "equation", "concept_card"],
        topic_keywords=["quadratic", "parabola", "discriminant", "roots of", "completing the square"],
        anti_keywords=["trigonometry", "derivative", "integral", "fraction"],
    ),
    "right_triangle_trig": MathCapability(
        capability_id="right_triangle_trig",
        title="Right-Triangle Trigonometric Ratios (sin, cos, tan)",
        supported_grade_bands=["9-10", "11-12"],
        required_inputs=["opposite (> 0)", "adjacent (> 0)"],
        output_fields=["opposite", "adjacent", "hypotenuse", "sin", "cos", "tan"],
        valid_input_ranges="Positive right-triangle legs 1 <= opp, adj <= 30",
        assumptions=["All right triangles sharing an acute angle theta are similar, fixing side ratios"],
        learning_objectives=["Identify opposite, adjacent, and hypotenuse relative to angle theta", "Compute sin, cos, and tan ratios accurately"],
        prerequisites=["Right triangles, Pythagoras theorem, triangle similarity"],
        compatible_visuals=["axes", "polygon", "line", "angle_arc", "equation", "concept_card"],
        topic_keywords=["trigonometr", "sine", "cosine", "tangent ratio", "sohcahtoa", "right triangle"],
        anti_keywords=["secant line", "derivative", "calculus", "fraction"],
    ),
    "secant_to_tangent": MathCapability(
        capability_id="secant_to_tangent",
        title="Derivatives as Secant-to-Tangent Limits",
        supported_grade_bands=["11-12"],
        required_inputs=["expr (polynomial in x)", "x0 (float)"],
        output_fields=["derivative_expr", "exact_slope", "secants", "secant_summary"],
        valid_input_ranges="Smooth polynomial expression and finite evaluation point x0",
        assumptions=["Instantaneous rate of change equals the limiting slope of secants as h -> 0"],
        learning_objectives=["Distinguish average secant slope from instantaneous tangent slope", "Evaluate the derivative f'(x0) symbolically and visually"],
        prerequisites=["Function graphs, slope of a line, and limits"],
        compatible_visuals=["axes", "function_plot", "line", "point", "equation", "concept_card"],
        topic_keywords=["derivative", "differentiation", "secant", "tangent line", "instantaneous rate", "slope of curve"],
        anti_keywords=["trigonometr", "right triangle", "adding fraction", "place value"],
    ),
}


def resolve_topic_capability(topic: str, grade: int) -> CapabilityResolution:
    """Resolve a requested topic to a genuine matching MathCapability, NEVER silently substituting by grade."""
    t_clean = re.sub(r"\s+", " ", (topic or "").strip().lower())
    all_ids = sorted(MATH_CAPABILITIES.keys())
    if not t_clean:
        return CapabilityResolution(
            supported=False,
            requested_topic=topic,
            requested_grade=grade,
            reason="Topic cannot be empty.",
            available_capability_ids=all_ids,
        )

    best_cap: MathCapability | None = None
    best_score = 0
    for cap in MATH_CAPABILITIES.values():
        if any(ak in t_clean for ak in cap.anti_keywords):
            # Only block if another capability doesn't explicitly own it; allow exact title phrase match
            if not any(kw in t_clean for kw in cap.topic_keywords):
                continue
        if any(ak in t_clean for ak in cap.anti_keywords):
            continue
        score = 0
        for kw in cap.topic_keywords:
            if kw in t_clean:
                score += max(2, len(kw.split()) * 2 + len(kw) // 6)
        if score > best_score:
            best_score = score
            best_cap = cap

    if best_cap is None or best_score <= 0:
        return CapabilityResolution(
            supported=False,
            requested_topic=topic,
            requested_grade=grade,
            reason=(
                f"Requested topic {topic!r} does not match any verified computational capability yet "
                f"(refusing silent substitution). Supported capabilities: {', '.join(all_ids)}."
            ),
            available_capability_ids=all_ids,
        )

    band = grade_to_band(grade)
    warn = ""
    if band not in best_cap.supported_grade_bands:
        warn = (
            f"Note: '{best_cap.title}' is typically taught in grade bands {best_cap.supported_grade_bands}, "
            f"whereas Class {grade} is in band {band}."
        )
    return CapabilityResolution(
        supported=True,
        requested_topic=topic,
        requested_grade=grade,
        capability=best_cap,
        grade_fit_warning=warn,
        available_capability_ids=all_ids,
    )
