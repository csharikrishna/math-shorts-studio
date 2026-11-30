"""Bounded teacher-authored worked examples for the verified K12 compiler.

This registry is intentionally narrower than the raw arithmetic engine: values
must be representable by the current visual primitives. It never coerces
strings to numbers, fills missing inputs, or interprets arbitrary code.
"""
from __future__ import annotations

import math
from typing import Any


# (field, kind, minimum, maximum). Expressions are deliberately allowlisted
# until arbitrary polynomial domain and exact derivative rendering are verified.
FIELDS = {
    "addition_concrete": [("a","int",1,12),("b","int",1,12)],
    "subtraction_concrete": [("total","int",2,20),("take_away","int",1,19)],
    "place_value": [("n","int",11,99)],
    "multiplication_array": [("rows","int",2,10),("cols","int",2,10)],
    "division_sharing": [("total","int",2,60),("groups","int",2,10)],
    "factors_multiples": [("n","int",4,36)],
    "equivalent_fractions": [("num","int",1,7),("den","int",2,8),("factor","int",2,4)],
    "fraction_addition": [("a_num","int",1,7),("a_den","int",2,8),("b_num","int",1,7),("b_den","int",2,8)],
    "decimal_arithmetic": [("a_hundredths","int",1,90),("b_hundredths","int",1,90)],
    "integer_number_line": [("start","int",-10,10),("delta","int",-10,10)],
    "ratios_percentages": [("part","int",1,50),("whole","int",2,50)],
    "area_perimeter": [("width","int",2,12),("height","int",2,12)],
    "exponents_powers": [("base","int",2,5),("exp","int",2,4)],
    "linear_equation": [("a","int",-12,12),("b","int",-30,30),("c","int",-12,12),("d","int",-30,30)],
    "coordinate_points": [("x1","int",-8,8),("y1","int",-8,8),("x2","int",-8,8),("y2","int",-8,8)],
    "statistics_mean_median": [("values","int_list",0,30)],
    "quadratic_equation": [("a","int",1,1),("b","int",-12,-3),("c","int",2,36)],
    "right_triangle_trig": [("opp","int",1,30),("adj","int",1,30)],
    "secant_to_tangent": [("expr","choice",None,None),("x0","int",1,3)],
    "definite_integral_area": [("expr","choice",None,None),("a","number",0,3),("b","number",0.5,4)],
}
EXPRESSION_OPTIONS = {
    "secant_to_tangent": ("x^2", "x^2 + 2*x", "0.5*x^2"),
    "definite_integral_area": ("x", "x^2", "x + 1"),
}
EXAMPLES = {
    "addition_concrete":{"a":4,"b":7},
    "subtraction_concrete":{"total":12,"take_away":5},
    "place_value":{"n":47},
    "multiplication_array":{"rows":3,"cols":4},
    "division_sharing":{"total":14,"groups":4},
    "factors_multiples":{"n":24},
    "equivalent_fractions":{"num":2,"den":3,"factor":3},
    "fraction_addition":{"a_num":1,"a_den":2,"b_num":1,"b_den":3},
    "decimal_arithmetic":{"a_hundredths":25,"b_hundredths":35},
    "integer_number_line":{"start":-3,"delta":5},
    "ratios_percentages":{"part":1,"whole":8},
    "area_perimeter":{"width":5,"height":3},
    "exponents_powers":{"base":3,"exp":4},
    "linear_equation":{"a":3,"b":2,"c":1,"d":10},
    "coordinate_points":{"x1":3,"y1":2,"x2":-1,"y2":-3},
    "statistics_mean_median":{"values":[7,2,5,3,8,2]},
    "quadratic_equation":{"a":1,"b":-5,"c":6},
    "right_triangle_trig":{"opp":3,"adj":4},
    "secant_to_tangent":{"expr":"x^2","x0":2},
    "definite_integral_area":{"expr":"x^2","a":0.5,"b":1.5},
}
RESTRICTIONS = {
    "subtraction_concrete":"Take-away must be less than total.",
    "place_value":"Two-digit number with nonzero ones digit.",
    "division_sharing":"Groups cannot exceed total.",
    "equivalent_fractions":"Numerator must be less than denominator.",
    "fraction_addition":"Proper fractions; common denominator at most 24.",
    "decimal_arithmetic":"Sum at most 100 hundredths.",
    "integer_number_line":"Nonzero movement; result between -10 and 10.",
    "ratios_percentages":"Part strictly less than whole.",
    "linear_equation":"Distinct x coefficients; solution magnitude at most 12.",
    "coordinate_points":"Distinct x coordinates; horizontal lines supported.",
    "statistics_mean_median":"5–7 nonnegative integer values, at least one positive.",
    "quadratic_equation":"Two distinct integer roots between 1 and 6.",
    "right_triangle_trig":"Integer hypotenuse at most 35.",
    "definite_integral_area":"Increasing interval; bounds in half-unit increments.",
}


def input_contract(capability_id: str) -> dict[str, Any]:
    fields = []
    for name, kind, lo, hi in FIELDS.get(capability_id, []):
        field = {"name":name,"type":kind,"min":lo,"max":hi}
        if kind == "choice":
            field["options"] = list(EXPRESSION_OPTIONS[capability_id])
        fields.append(field)
    return {"fields":fields,"example":EXAMPLES.get(capability_id),
            "restriction":RESTRICTIONS.get(capability_id,"")}


def validate_worked_inputs(capability_id: str, raw: dict[str, Any]) -> dict[str, Any]:
    """Return canonical exact inputs or fail before planning or provider calls."""
    fields = FIELDS.get(capability_id)
    if fields is None or not isinstance(raw, dict):
        raise ValueError("Choose a supported capability and an input object.")
    names = {f[0] for f in fields}
    if raw.keys() != names:
        raise ValueError(f"Expected exactly these inputs for {capability_id}: {', '.join(sorted(names))}")
    out = {}
    for name, kind, lo, hi in fields:
        value = raw[name]
        if kind == "choice":
            if not isinstance(value,str) or value not in EXPRESSION_OPTIONS[capability_id]:
                raise ValueError(f"{name}: choose a supported expression.")
        elif kind == "int_list":
            if not isinstance(value,list) or not 5 <= len(value) <= 7 or any(type(v) is not int or not lo <= v <= hi for v in value):
                raise ValueError(f"{name}: supply 5–7 integers between {lo} and {hi}.")
            value = list(value)
        elif kind == "int":
            if type(value) is not int or not lo <= value <= hi:
                raise ValueError(f"{name}: integer between {lo} and {hi} required.")
        else:
            if type(value) not in (int,float) or not lo <= value <= hi or not math.isfinite(value):
                raise ValueError(f"{name}: finite number between {lo} and {hi} required.")
            value = float(value)
        out[name] = value
    p = out
    valid = True
    if capability_id == "subtraction_concrete":
        valid = p["take_away"] < p["total"]
    elif capability_id == "place_value":
        valid = p["n"] % 10 != 0
    elif capability_id == "division_sharing":
        valid = p["groups"] <= p["total"]
    elif capability_id == "equivalent_fractions":
        valid = p["num"] < p["den"]
    elif capability_id == "fraction_addition":
        valid = p["a_num"] < p["a_den"] and p["b_num"] < p["b_den"] and math.lcm(p["a_den"],p["b_den"]) <= 24
    elif capability_id == "decimal_arithmetic":
        valid = p["a_hundredths"] + p["b_hundredths"] <= 100
    elif capability_id == "integer_number_line":
        valid = p["delta"] != 0 and abs(p["start"]+p["delta"]) <= 10
    elif capability_id == "ratios_percentages":
        valid = p["part"] < p["whole"]
    elif capability_id == "linear_equation":
        valid = p["a"] != p["c"] and abs(p["d"]-p["b"]) <= 12*abs(p["a"]-p["c"])
    elif capability_id == "coordinate_points":
        valid = p["x1"] != p["x2"]
    elif capability_id == "statistics_mean_median":
        valid = any(p["values"])
    elif capability_id == "quadratic_equation":
        valid = any(p["b"] == -(a+b) and p["c"] == a*b for a in range(1,7) for b in range(a+1,7))
    elif capability_id == "right_triangle_trig":
        squared = p["opp"]**2+p["adj"]**2
        valid = math.isqrt(squared)**2 == squared and squared <= 35**2
    elif capability_id == "definite_integral_area":
        valid = p["a"] < p["b"] and (2*p["a"]).is_integer() and (2*p["b"]).is_integer()
    if not valid:
        raise ValueError(RESTRICTIONS[capability_id])
    return out
