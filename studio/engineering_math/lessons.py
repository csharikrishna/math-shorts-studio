"""Numerical methods: bounded input, computed examples, explicit limitations."""
from __future__ import annotations

import math

from studio.advanced.contracts import Lesson, card, count, display, graph, literal, number, padded
from studio.ai.scene_schema import StructuredClaim


def newton_root(*, radicand: float, initial: float, iterations: int = 4) -> Lesson:
    """Newton's method for the positive square root; not an arbitrary expression solver."""
    a = number(radicand, "radicand", .25, 64)
    x = number(initial, "initial", .25, 16)
    n = count(iterations, "iterations", 2, 6)
    xs = [x]
    for _ in range(n):
        x = (x + a / x) / 2
        xs.append(x)
    points = [[v, v*v-a] for v in xs]
    residual = abs(xs[-1]**2-a)
    expr = f"x**2-({literal(a)})"
    xr = padded([0.0, *xs, math.sqrt(a)])
    # Include the reference curve throughout the positive portion of the axes.
    yr = padded([0.0, -a, *(p[1] for p in points), xr[1]**2-a])
    visual = graph(title="Newton's method", expression=expr, x_range=xr, y_range=yr,
                   points=points, x_label="x", y_label="f(x)", curve_label="x squared minus a",
                   claim=StructuredClaim(kind="point_on_function",
                                         object_ids=["graph_curve", *[f"sample_{i}" for i in range(len(xs))]],
                                         expr=expr, tolerance=1e-8),
                   narration=(f"We seek the positive square root of {display(a)}. "
                              "Each dot is a computed estimate on the function. " +
                              " ".join(f"<bookmark mark='sample_{i}'/> Estimate {i}: {display(v)}."
                                       for i,v in enumerate(xs)) +
                              f" The final absolute residual is {display(residual)}."))
    derivation = card("method", "Newton update", ["f(x) = x² − a", "f′(x) = 2x",
                      "x_next = (x + a/x) / 2"],
                      "At a positive estimate, divide the function value by its slope and subtract. "
                      "For this quadratic, algebra gives the average of x and a divided by x. "
                      "A zero slope would make the general Newton update undefined.")
    summary = card("check", "Check the residual", [f"x ≈ {display(xs[-1])}",
                   f"|x² − a| ≈ {display(residual)}", "Small residual is a check, not a general convergence proof."],
                   "The residual checks how closely the estimate solves the original equation. "
                   "A finite number of steps gives an approximation, not an exact symbolic answer. "
                   "Other functions and starting points can behave differently.")
    return Lesson("Newton's method: square roots", ("Derive Newton's update", "Check residual error"),
                  ("Positive radicand and initial estimate", "Scalar quadratic only"),
                  {"radicand":a,"initial":xs[0],"iterations":n},
                  {"iterates":xs,"residual":residual,"reference":math.sqrt(a)}, (derivation,visual,summary))


def euler_decay(*, rate: float, initial: float, step: float, iterations: int = 5) -> Lesson:
    """Forward Euler for y'=-k y, with a nonnegative, monotone numerical regime."""
    k = number(rate,"rate",.1,3)
    y0 = number(initial,"initial",.5,10)
    h = number(step,"step",.05,1)
    n = count(iterations,"iterations",2,8)
    if not 0 < k*h < 1:
        raise ValueError("This lesson requires 0 < rate * step < 1 (monotone positive regime)")
    points = [[i*h, y0*(1-k*h)**i] for i in range(n+1)]
    reference = y0*math.exp(-k*n*h)
    err = abs(points[-1][1]-reference)
    expr = f"({literal(y0)})*exp(-({literal(k)})*x)"
    visual = graph(title="Exact solution versus Euler estimates", expression=expr,
                   x_range=[0,n*h*1.06], y_range=[0,y0*1.15], points=points,
                   x_label="time", y_label="y", curve_label="Exact exponential",
                   claim=StructuredClaim(kind="point_on_function",
                                         object_ids=["graph_curve","sample_0"],expr=expr),
                   narration=("The smooth curve is the exact exponential solution. "
                              "The dots are forward Euler estimates using the current slope. " +
                              " ".join(f"<bookmark mark='sample_{i}'/> At step {i}, y is {display(p[1])}."
                                       for i,p in enumerate(points)) +
                              " Compare the last numerical value with the smooth reference."))
    method = card("method","Forward Euler",["dy/dt = −ky","y_next = y − hk y",
                  f"h = {display(h)}"],"An initial value and a differential equation determine a solution. "
                  "Forward Euler uses a local tangent slope over a short time interval. "
                  "Here each update multiplies the current value by one minus h times k.")
    summary = card("check","Numerical error",[f"Euler ≈ {display(points[-1][1])}",
                   f"Exact ≈ {display(reference)}",f"Absolute error ≈ {display(err)}"],
                   "These values refer to the same final time. The difference is discretization error. "
                   "Smaller steps typically improve accuracy at a fixed final time for this smooth equation. "
                   "This example deliberately stays in the monotone positive regime.")
    return Lesson("Forward Euler: first-order ODE",("Apply a numerical ODE update","Compare with an exact solution"),
                  ("Constant positive rate", "0 < rate times step < 1"),
                  {"rate":k,"initial":y0,"step":h,"iterations":n},
                  {"points":points,"exact_final":reference,"absolute_error":err},(method,visual,summary))
