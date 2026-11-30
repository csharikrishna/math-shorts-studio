"""Executable typed mathematical capability registry supporting single & compound K-12 lessons."""

from __future__ import annotations

import re
from typing import Any, Callable
from pydantic import BaseModel, Field

from studio.education.profiles import GradeBand, grade_to_band


class MathCapability(BaseModel):
    """Executable contract for one reusable school-mathematics computational capability."""

    capability_id: str
    title: str
    subject: str = "Mathematics"
    supported_grade_bands: list[GradeBand]
    required_inputs: list[str]
    input_schema: dict[str, str] = Field(default_factory=dict)
    output_fields: list[str]
    valid_input_ranges: str
    assumptions: list[str] = Field(default_factory=list)
    learning_objectives: list[str] = Field(default_factory=list)
    prerequisites: list[str] = Field(default_factory=list)
    compatible_visuals: list[str] = Field(default_factory=list)
    supported_animations: list[str] = Field(default_factory=list)
    composable_with: list[str] = Field(default_factory=list)
    topic_keywords: list[str] = Field(default_factory=list)
    anti_keywords: list[str] = Field(default_factory=list)


class CapabilityResolution(BaseModel):
    """Explicit result of resolving single or compound capabilities for a topic & grade."""

    supported: bool
    requested_topic: str
    requested_grade: int
    capability: MathCapability | None = None
    secondary_capabilities: list[MathCapability] = Field(default_factory=list)
    reason: str = ""
    grade_fit_warning: str = ""
    grade_appropriate: bool = True
    available_capability_ids: list[str] = Field(default_factory=list)


MATH_CAPABILITIES: dict[str, MathCapability] = {
    "addition_concrete": MathCapability(
        capability_id="addition_concrete",
        title="Concrete Whole-Number Addition",
        supported_grade_bands=["1-2", "3-5"],
        required_inputs=["a", "b"],
        input_schema={"a": "int >= 0", "b": "int >= 0"},
        output_fields=["sum", "steps"],
        valid_input_ranges="0 <= a, b <= 20",
        assumptions=["Non-negative whole numbers representing concrete objects"],
        learning_objectives=["Combine two disjoint object groups and count the total", "Write addition sentences with + and ="],
        prerequisites=["Counting objects 1 to 10"],
        compatible_visuals=["counting_group", "number_line"],
        supported_animations=["progressive_count", "combine_groups", "number_line_hop"],
        composable_with=["subtraction_concrete", "place_value"],
        topic_keywords=["addition", "adding objects", "plus", "combine", "counting on", "sum of"],
        anti_keywords=["fraction", "integer", "negative", "polynomial", "vector", "matrix", "decimal"],
    ),
    "subtraction_concrete": MathCapability(
        capability_id="subtraction_concrete",
        title="Concrete Take-Away & Difference Subtraction",
        supported_grade_bands=["1-2", "3-5"],
        required_inputs=["total", "take_away"],
        input_schema={"total": "int >= 1", "take_away": "int (0 <= take_away <= total)"},
        output_fields=["remaining", "steps"],
        valid_input_ranges="1 <= total <= 20, 0 <= take_away <= total",
        assumptions=["Taking away objects from a larger whole leaves a non-negative remainder"],
        learning_objectives=["Model subtraction as taking away from a group or stepping backward on a number line"],
        prerequisites=["Counting backward and whole-number addition"],
        compatible_visuals=["counting_group", "number_line"],
        supported_animations=["separate_group", "number_line_hop"],
        composable_with=["addition_concrete"],
        topic_keywords=["subtraction", "subtract", "take away", "minus", "difference", "how many left"],
        anti_keywords=["fraction", "negative integer", "derivative", "algebra"],
    ),
    "place_value": MathCapability(
        capability_id="place_value",
        title="Place Value Decomposition (Hundreds, Tens & Ones)",
        supported_grade_bands=["1-2", "3-5"],
        required_inputs=["n"],
        input_schema={"n": "int (10..999)"},
        output_fields=["hundreds", "tens", "ones", "expanded", "steps"],
        valid_input_ranges="10 <= n <= 999",
        assumptions=["Each place left represents 10 times the value of the place to its right"],
        learning_objectives=["Group quantities into tens bundles and ones", "Write expanded form"],
        prerequisites=["Counting up to 100 in groups of 10"],
        compatible_visuals=["array_grid", "counting_group"],
        supported_animations=["bundle_tens", "progressive_count"],
        composable_with=["addition_concrete"],
        topic_keywords=["place value", "tens and ones", "expanded form", "hundreds", "base ten", "digit value"],
        anti_keywords=["fraction", "decimal", "trigonometry", "derivative"],
    ),
    "multiplication_array": MathCapability(
        capability_id="multiplication_array",
        title="Multiplication Using Rectangular Arrays",
        supported_grade_bands=["1-2", "3-5", "6-8"],
        required_inputs=["rows", "cols"],
        input_schema={"rows": "int (1..12)", "cols": "int (1..12)"},
        output_fields=["product", "repeated_addition", "commutative_form", "steps"],
        valid_input_ranges="1 <= rows, cols <= 12",
        assumptions=["Equal rows and columns represent repeated addition cleanly"],
        learning_objectives=["Construct rows x cols arrays to multiply", "Connect multiplication with repeated addition"],
        prerequisites=["Skip counting and whole-number addition"],
        compatible_visuals=["array_grid", "counting_group"],
        supported_animations=["build_rows", "highlight_row"],
        composable_with=["division_sharing", "area_perimeter"],
        topic_keywords=["multiplication", "multiply", "array", "times", "equal groups", "product"],
        anti_keywords=["matrix", "dot product", "fraction", "trigonometry"],
    ),
    "division_sharing": MathCapability(
        capability_id="division_sharing",
        title="Fair Sharing & Equal-Groups Division",
        supported_grade_bands=["3-5", "6-8"],
        required_inputs=["total", "groups"],
        input_schema={"total": "int >= 1", "groups": "int >= 1"},
        output_fields=["per_group", "remainder", "steps"],
        valid_input_ranges="2 <= total <= 60, 2 <= groups <= 10",
        assumptions=["Equal sharing distributes total objects fairly among equal groups"],
        learning_objectives=["Partition a collection into equal groups to find quotient and remainder"],
        prerequisites=["Multiplication facts and equal grouping"],
        compatible_visuals=["array_grid", "counting_group"],
        supported_animations=["partition_groups"],
        composable_with=["multiplication_array", "factors_multiples"],
        topic_keywords=["division", "divide", "equal sharing", "quotient", "remainder", "split equally"],
        anti_keywords=["polynomial division", "synthetic division", "fraction"],
    ),
    "factors_multiples": MathCapability(
        capability_id="factors_multiples",
        title="Factors, Multiples & Rectangles",
        supported_grade_bands=["3-5", "6-8"],
        required_inputs=["n"],
        input_schema={"n": "int (4..60)"},
        output_fields=["factors", "pairs", "steps"],
        valid_input_ranges="4 <= n <= 60",
        assumptions=["Factors of n correspond to whole-number rectangles of area n"],
        learning_objectives=["Find factor pairs by building distinct rectangular arrays of area n"],
        prerequisites=["Multiplication and division facts"],
        compatible_visuals=["array_grid"],
        supported_animations=["build_rows"],
        composable_with=["multiplication_array", "equivalent_fractions"],
        topic_keywords=["factor", "multiple", "divisible", "prime", "composite", "hcf", "lcm"],
        anti_keywords=["polynomial factor", "quadratic"],
    ),
    "equivalent_fractions": MathCapability(
        capability_id="equivalent_fractions",
        title="Equivalent Fractions via Equal Partitioning",
        supported_grade_bands=["3-5", "6-8"],
        required_inputs=["num", "den", "factor"],
        input_schema={"num": "int >= 1", "den": "int >= 2", "factor": "int >= 2"},
        output_fields=["base", "equivalent", "factor", "steps"],
        valid_input_ranges="1 <= num < den <= 12, 2 <= factor <= 5",
        assumptions=["Subdividing each equal piece into factor sub-pieces preserves total shaded area"],
        learning_objectives=["Recognize visually why equivalent fractions cover identical areas", "Scale numerator and denominator by the same nonzero factor"],
        prerequisites=["Meaning of equal parts in a whole"],
        compatible_visuals=["fraction_bar", "fraction_circle"],
        supported_animations=["subdivide_fraction", "compare_fractions"],
        composable_with=["fraction_addition", "ratios_percentages"],
        topic_keywords=["equivalent fraction", "equivalent", "simplifying fraction", "reduce fraction", "halves and quarters"],
        anti_keywords=["different denominator", "add fraction", "subtract fraction", "trigonometry", "derivative"],
    ),
    "fraction_addition": MathCapability(
        capability_id="fraction_addition",
        title="Adding Fractions with Unlike Denominators",
        supported_grade_bands=["3-5", "6-8"],
        required_inputs=["a_num", "a_den", "b_num", "b_den"],
        input_schema={"a_num": "int >= 1", "a_den": "int >= 2", "b_num": "int >= 1", "b_den": "int >= 2"},
        output_fields=["lcd", "eq_a", "eq_b", "sum_simplified", "steps"],
        valid_input_ranges="1 <= num < den <= 12",
        assumptions=["Fractions require equal-sized units (LCD) before numerators can be combined"],
        learning_objectives=["Subdivide unlike fractions into common-denominator units", "Combine shaded pieces to find the exact sum"],
        prerequisites=["Numerator, denominator, and equivalent fractions"],
        compatible_visuals=["fraction_bar", "fraction_circle"],
        supported_animations=["subdivide_fraction", "combine_fractions"],
        composable_with=["equivalent_fractions"],
        topic_keywords=["adding fractions", "unlike denominators", "different denominators", "common denominator", "fraction sum", "add fractions"],
        anti_keywords=["decimal", "percentage", "derivative", "trigonometry"],
    ),
    "decimal_arithmetic": MathCapability(
        capability_id="decimal_arithmetic",
        title="Decimals on Tenths & Hundredths Grids",
        supported_grade_bands=["3-5", "6-8"],
        required_inputs=["a_hundredths", "b_hundredths"],
        input_schema={"a_hundredths": "int (1..90)", "b_hundredths": "int (1..90)"},
        output_fields=["a_dec", "b_dec", "sum_dec", "steps"],
        valid_input_ranges="0.01 <= a, b <= 0.90",
        assumptions=["A 10x10 grid represents 1 whole divided into 100 equal hundredths"],
        learning_objectives=["Represent decimals as shaded hundredths on a 10x10 grid", "Add aligned tenths and hundredths accurately"],
        prerequisites=["Place value and tenths/hundredths fractions"],
        compatible_visuals=["array_grid", "fraction_bar"],
        supported_animations=["build_rows", "combine_groups"],
        composable_with=["ratios_percentages", "equivalent_fractions"],
        topic_keywords=["decimal", "tenths", "hundredths", "place value decimal", "add decimals"],
        anti_keywords=["trigonometry", "derivative"],
    ),
    "integer_number_line": MathCapability(
        capability_id="integer_number_line",
        title="Integers & Directed Motion on a Number Line",
        supported_grade_bands=["6-8", "9-10"],
        required_inputs=["start", "delta"],
        input_schema={"start": "int (-10..10)", "delta": "int (-10..10)"},
        output_fields=["start", "delta", "result", "direction", "steps"],
        valid_input_ranges="-10 <= start, delta <= 10",
        assumptions=["Adding a positive moves right; adding a negative moves left on the number line"],
        learning_objectives=["Locate signed integers relative to zero", "Animate directed addition and subtraction jumps"],
        prerequisites=["Whole numbers and number line ordering"],
        compatible_visuals=["number_line"],
        supported_animations=["number_line_hop"],
        composable_with=["linear_equation"],
        topic_keywords=["integer", "negative number", "number line", "signed number", "directed number"],
        anti_keywords=["fraction", "addition using objects", "trigonometry", "derivative"],
    ),
    "ratios_percentages": MathCapability(
        capability_id="ratios_percentages",
        title="Ratios, Proportions & Percentages",
        supported_grade_bands=["3-5", "6-8", "9-10"],
        required_inputs=["part", "whole"],
        input_schema={"part": "int >= 1", "whole": "int >= part"},
        output_fields=["ratio", "fraction", "decimal", "percent", "steps"],
        valid_input_ranges="1 <= part <= whole <= 200",
        assumptions=["Scaling part/whole proportionally to denominator 100 yields percentage"],
        learning_objectives=["Translate ratios into equivalent fractions, decimals, and percentages out of 100", "Compare quantities fairly on a common 0-100% scale"],
        prerequisites=["Division, decimals, and equivalent fractions"],
        compatible_visuals=["fraction_bar", "array_grid", "bar_chart"],
        supported_animations=["subdivide_fraction", "bar_scale"],
        composable_with=["equivalent_fractions", "decimal_arithmetic"],
        topic_keywords=["ratio", "percent", "percentage", "proportion", "comparing quantities", "per hundred"],
        anti_keywords=["trigonometry", "derivative", "quadratic"],
    ),
    "area_perimeter": MathCapability(
        capability_id="area_perimeter",
        title="Area & Perimeter of Rectangles",
        supported_grade_bands=["3-5", "6-8", "9-10"],
        required_inputs=["width", "height"],
        input_schema={"width": "int (2..15)", "height": "int (2..15)"},
        output_fields=["area", "perimeter", "steps"],
        valid_input_ranges="2 <= width, height <= 15",
        assumptions=["Perimeter sums outer boundary edges; area counts unit squares inside"],
        learning_objectives=["Distinguish boundary length (perimeter) from interior unit-square coverage (area)"],
        prerequisites=["Addition and rectangular array multiplication"],
        compatible_visuals=["array_grid", "polygon", "axes"],
        supported_animations=["build_rows", "trace_boundary"],
        composable_with=["multiplication_array", "coordinate_points"],
        topic_keywords=["area", "perimeter", "rectangle", "square units", "boundary length"],
        anti_keywords=["integral", "trigonometry", "surface area sphere"],
    ),
    "exponents_powers": MathCapability(
        capability_id="exponents_powers",
        title="Exponents & Repeated Multiplication",
        supported_grade_bands=["6-8", "9-10"],
        required_inputs=["base", "exp"],
        input_schema={"base": "int (2..6)", "exp": "int (2..5)"},
        output_fields=["value", "expanded_product", "steps"],
        valid_input_ranges="2 <= base <= 6, 2 <= exp <= 5",
        assumptions=["Whole-number exponent n multiplies base by itself n times"],
        learning_objectives=["Contrast repeated multiplication b^n against simple multiplication b*n", "Compare linear vs exponential growth"],
        prerequisites=["Multiplication facts"],
        compatible_visuals=["axes", "bar_chart"],
        supported_animations=["bar_growth", "trace_curve"],
        composable_with=["multiplication_array"],
        topic_keywords=["exponent", "power", "squared", "cubed", "exponential growth", "indices"],
        anti_keywords=["derivative", "logarithm calculus"],
    ),
    "linear_equation": MathCapability(
        capability_id="linear_equation",
        title="Solving One-Variable Linear Equations by Balance",
        supported_grade_bands=["6-8", "9-10"],
        required_inputs=["a", "b", "c", "d"],
        input_schema={"a": "int", "b": "int", "c": "int", "d": "int (a != c)"},
        output_fields=["equation", "mid_lhs", "mid_rhs", "solution", "steps"],
        valid_input_ranges="-12..12 with a != c",
        assumptions=["Equivalent operations applied equally to both sides preserve balance"],
        learning_objectives=["Maintain equation balance when removing like terms from both sides", "Solve ax + b = cx + d and verify by substitution"],
        prerequisites=["Algebraic expressions and inverse operations"],
        compatible_visuals=["equation_balance", "axes", "function_plot"],
        supported_animations=["balance_transform"],
        composable_with=["integer_number_line", "coordinate_points"],
        topic_keywords=["linear equation", "solve for x", "balance scale", "equation balance", "one variable", "algebraic equation"],
        anti_keywords=["quadratic", "differential", "system of", "trigonometry"],
    ),
    "coordinate_points": MathCapability(
        capability_id="coordinate_points",
        title="Cartesian Coordinate Plane & Slope Between Points",
        supported_grade_bands=["6-8", "9-10"],
        required_inputs=["x1", "y1", "x2", "y2"],
        input_schema={"x1": "int", "y1": "int", "x2": "int != x1", "y2": "int"},
        output_fields=["slope", "dx", "dy", "steps"],
        valid_input_ranges="-8 <= x, y <= 8, x1 != x2",
        assumptions=["Ordered pairs (x, y) locate horizontal then vertical position; slope = rise / run"],
        learning_objectives=["Plot ordered pairs and compute rise-over-run slope"],
        prerequisites=["Integers and perpendicular axes"],
        compatible_visuals=["axes", "point", "line"],
        supported_animations=["plot_points", "draw_line"],
        composable_with=["linear_equation"],
        topic_keywords=["coordinate", "cartesian", "ordered pair", "slope of a line", "rise over run"],
        anti_keywords=["derivative", "polar coordinate"],
    ),
    "statistics_mean_median": MathCapability(
        capability_id="statistics_mean_median",
        title="Data Center: Mean, Median & Range",
        supported_grade_bands=["6-8", "9-10"],
        required_inputs=["values"],
        input_schema={"values": "list[int] length 5..7"},
        output_fields=["mean", "median", "range", "steps"],
        valid_input_ranges="5..7 positive integers",
        assumptions=["Mean levels all data evenly; median locates the sorted middle value"],
        learning_objectives=["Compute and contrast mean (balance point) and median (middle rank)"],
        prerequisites=["Addition, division, and ordering numbers"],
        compatible_visuals=["bar_chart", "number_line"],
        supported_animations=["bar_scale"],
        composable_with=["division_sharing"],
        topic_keywords=["mean", "median", "average", "statistics", "central tendency", "range of data", "data range"],
        anti_keywords=["normal distribution", "standard deviation calculus"],
    ),
    "quadratic_equation": MathCapability(
        capability_id="quadratic_equation",
        title="Quadratic Equations, Parabolas & Roots",
        supported_grade_bands=["9-10", "11-12"],
        required_inputs=["a", "b", "c"],
        input_schema={"a": "int != 0", "b": "int", "c": "int"},
        output_fields=["equation", "discriminant", "roots", "vertex", "steps"],
        valid_input_ranges="Integer coefficients with real discriminant b^2 - 4ac >= 0",
        assumptions=["Real roots are x-intercepts where parabola height y equals zero"],
        learning_objectives=["Relate roots of ax^2 + bx + c = 0 to parabola x-intercepts and vertex symmetry"],
        prerequisites=["Linear equations and polynomial factoring"],
        compatible_visuals=["axes", "function_plot", "point"],
        supported_animations=["trace_curve", "highlight_roots"],
        composable_with=["coordinate_points"],
        topic_keywords=["quadratic", "parabola", "discriminant", "roots of", "completing the square"],
        anti_keywords=["trigonometry", "derivative", "integral", "fraction"],
    ),
    "right_triangle_trig": MathCapability(
        capability_id="right_triangle_trig",
        title="Right-Triangle Trigonometric Ratios & Similarity",
        supported_grade_bands=["9-10", "11-12"],
        required_inputs=["opp", "adj"],
        input_schema={"opp": "float > 0", "adj": "float > 0"},
        output_fields=["opposite", "adjacent", "hypotenuse", "sin", "cos", "tan", "steps"],
        valid_input_ranges="1 <= opp, adj <= 30",
        assumptions=["Similar right triangles sharing acute angle theta keep constant side ratios"],
        learning_objectives=["Identify opposite, adjacent, and hypotenuse relative to angle theta", "See why trig ratios stay constant under triangle scaling"],
        prerequisites=["Right triangles, Pythagoras theorem, triangle similarity"],
        compatible_visuals=["axes", "polygon", "line", "angle_arc"],
        supported_animations=["construct_triangle", "scale_similar"],
        composable_with=["area_perimeter"],
        topic_keywords=["trigonometr", "sine", "cosine", "tangent ratio", "sohcahtoa", "right triangle"],
        anti_keywords=["secant line", "derivative", "calculus", "fraction"],
    ),
    "secant_to_tangent": MathCapability(
        capability_id="secant_to_tangent",
        title="Derivatives as Secant-to-Tangent Convergence",
        supported_grade_bands=["11-12"],
        required_inputs=["expr", "x0"],
        input_schema={"expr": "smooth polynomial in x", "x0": "float"},
        output_fields=["derivative_expr", "exact_slope", "secants", "secant_summary", "steps"],
        valid_input_ranges="Smooth polynomial expression and finite x0",
        assumptions=["Instantaneous rate of change equals the limit of average secant slopes as h -> 0"],
        learning_objectives=["Animate secant chords rotating into the tangent line as step h shrinks", "Evaluate exact f'(x0)"],
        prerequisites=["Slope of a line, functions, and limits"],
        compatible_visuals=["axes", "function_plot", "line", "point"],
        supported_animations=["secant_convergence", "trace_curve"],
        composable_with=["coordinate_points", "quadratic_equation"],
        topic_keywords=["derivative", "differentiation", "secant", "tangent line", "instantaneous rate", "slope of curve"],
        anti_keywords=["trigonometr", "right triangle", "adding fraction", "place value"],
    ),
    "definite_integral_area": MathCapability(
        capability_id="definite_integral_area",
        title="Definite Integrals & Riemann Rectangle Sums",
        supported_grade_bands=["11-12"],
        required_inputs=["expr", "a", "b"],
        input_schema={"expr": "non-negative polynomial in x", "a": "float", "b": "float > a"},
        output_fields=["area_exact", "riemann_n4", "riemann_n8", "steps"],
        valid_input_ranges="a < b with finite non-negative curve",
        assumptions=["Refining midpoint rectangles can improve approximation; linear functions are already exact under the midpoint rule"],
        learning_objectives=["Approximate area under y = f(x) using rectangles and connect to definite integration"],
        prerequisites=["Functions, area of rectangles, and limits"],
        compatible_visuals=["axes", "function_plot", "rectangle_set"],
        supported_animations=["riemann_refine"],
        composable_with=["area_perimeter", "secant_to_tangent"],
        topic_keywords=["integral", "integration", "riemann sum", "area under curve", "antiderivative"],
        anti_keywords=["trigonometr", "adding fraction", "place value"],
    ),
}


_OUT_OF_SCOPE_ADVANCED = (
    "fourier", "optics", "diffraction", "quantum", "manifold", "topology",
    "navier", "stokes", "hilbert", "banach", "relativity", "tensor", "laplace",
)


def resolve_topic_capability(
    topic: str,
    grade: int,
    *,
    allow_out_of_band: bool = False,
) -> CapabilityResolution:
    """Resolve a requested topic into primary (+ compatible secondary) MathCapabilities, enforcing grade fit."""
    t_clean = re.sub(r"\s+", " ", (topic or "").strip().lower())
    all_ids = sorted(MATH_CAPABILITIES.keys())
    if not t_clean:
        return CapabilityResolution(
            supported=False,
            requested_topic=topic,
            requested_grade=grade,
            reason="Topic cannot be empty.",
            grade_appropriate=False,
            available_capability_ids=all_ids,
        )
    if any(adv in t_clean for adv in _OUT_OF_SCOPE_ADVANCED):
        return CapabilityResolution(
            supported=False,
            requested_topic=topic,
            requested_grade=grade,
            reason=f"Requested topic {topic!r} lies outside supported K-12 mathematics capabilities.",
            grade_appropriate=False,
            available_capability_ids=all_ids,
        )

    # This capability computes rectangles, not arbitrary geometric shapes.
    if re.search(r"\b(?:area|perimeter|circumference)\b", t_clean) and re.search(
        r"\b(?:triangles?|circles?|trapez\w*|parallelograms?|rhomb\w*|spheres?|cylinders?)\b", t_clean
    ):
        return CapabilityResolution(
            supported=False,
            requested_topic=topic,
            requested_grade=grade,
            reason="This geometry capability currently supports rectangle area and perimeter only.",
            grade_appropriate=False,
            available_capability_ids=all_ids,
        )

    # Reject common operations that share keywords with a capability but are not
    # implemented by its actual example generator. These are scope guards, not
    # a general natural-language mathematics parser.
    unsupported_scopes = (
        (r"\bfractions?\b", r"\b(?:subtract\w*|multipli\w*|multiply\w*|divid\w*|division)\b", "Fraction addition and equivalence are supported; other fraction operations are not."),
        (r"\bdecimals?\b", r"\b(?:subtract\w*|multipli\w*|multiply\w*|divid\w*|division)\b", "Decimal addition is supported; other decimal operations are not."),
        (r"\b(?:hcf|lcm|gcd|prime factorization|prime factorisation|highest common factor|least common multiple)\b", r".", "Factor listing is supported; a dedicated HCF, LCM or prime factorization lesson is not."),
        (r"\b(?:discounts?|profits?|losses|interests?|tax(?:es)?|markups?)\b", r".", "The percentage capability currently computes part/whole percentages, not commercial arithmetic."),
        (r"\b(?:coordinate|cartesian|ordered pair)\w*\b", r"\b(?:distances?|midpoints?|section formulas?)\b", "Coordinate plotting and slope are supported, not distance or section formulas."),
        (r"\b(?:trigonometr\w*|trig|sine|cosine|tangent)\b", r"\b(?:identit\w*|equations?|inverse|radians?)\b", "Right-triangle ratios are supported, not trigonometric identities or equations."),
        (r"\b(?:integers?|negative numbers?)\b", r"\b(?:multipli\w*|multiply\w*|divid\w*|division)\b", "Integer number-line addition is supported, not integer multiplication or division."),
        (r"\b(?:exponents?|powers?|indices)\b", r"\b(?:negative|fractional|rational|laws)\b", "Repeated multiplication with positive integer powers is supported."),
        (r"\b(?:addition|adding|subtraction|subtracting)\s+and\s+(?:addition|adding|subtraction|subtracting)\b|\b(?:multiplication|multiplying|division|dividing)\s+and\s+(?:multiplication|multiplying|division|dividing)\b", r".", "Choose separate learning objectives for distinct arithmetic operations."),
    )
    for domain_pattern, operation_pattern, reason in unsupported_scopes:
        if re.search(domain_pattern, t_clean) and re.search(operation_pattern, t_clean):
            return CapabilityResolution(
                supported=False,
                requested_topic=topic,
                requested_grade=grade,
                reason=reason,
                grade_appropriate=False,
                available_capability_ids=all_ids,
            )

    # Canonical capability IDs bypass fuzzy natural-language scoring, not grade checks.
    explicit = MATH_CAPABILITIES.get(t_clean)
    scored: list[tuple[int, MathCapability]] = [(1000, explicit)] if explicit else []
    for cap in (() if explicit else MATH_CAPABILITIES.values()):
        if any(ak in t_clean for ak in cap.anti_keywords):
            continue
        score = 0
        for kw in cap.topic_keywords:
            if kw in t_clean:
                score += max(2, len(kw.split()) * 2 + len(kw) // 6)
        if score > 0:
            scored.append((score, cap))

    if not scored:
        return CapabilityResolution(
            supported=False,
            requested_topic=topic,
            requested_grade=grade,
            reason=(
                f"Requested topic {topic!r} does not match any verified computational capability "
                f"(refusing silent substitution). Supported capabilities: {', '.join(all_ids)}."
            ),
            grade_appropriate=False,
            available_capability_ids=all_ids,
        )

    scored.sort(key=lambda item: item[0], reverse=True)
    primary = scored[0][1]
    secondaries = [c for _, c in scored[1:3] if c.capability_id in primary.composable_with]

    band = grade_to_band(grade)
    in_band = band in primary.supported_grade_bands
    # Strictly block severe grade mismatch (e.g., calculus for Classes 1-8) unless explicitly requested
    min_supported_grade = min(int(b.split("-")[0]) for b in primary.supported_grade_bands)
    severe_mismatch = (grade < min_supported_grade - 2) and not allow_out_of_band
    warn = ""
    if not in_band:
        warn = (
            f"Note: '{primary.title}' targets grade bands {primary.supported_grade_bands} "
            f"(requested Class {grade}, band {band})."
        )
    if severe_mismatch:
        return CapabilityResolution(
            supported=False,
            requested_topic=topic,
            requested_grade=grade,
            capability=primary,
            reason=(
                f"'{primary.title}' requires prerequisites {primary.prerequisites} and is designed for "
                f"grade bands {primary.supported_grade_bands}, not Class {grade}. Choose an age-appropriate topic or enable advanced override."
            ),
            grade_fit_warning=warn,
            grade_appropriate=False,
            available_capability_ids=all_ids,
        )

    return CapabilityResolution(
        supported=True,
        requested_topic=topic,
        requested_grade=grade,
        capability=primary,
        secondary_capabilities=secondaries,
        grade_fit_warning=warn,
        grade_appropriate=in_band,
        available_capability_ids=all_ids,
    )
