"""AI/ML explanations driven by deterministic mathematical examples."""
from __future__ import annotations

import math

from studio.advanced.contracts import Lesson, card, count, display, graph, literal, number, numbers, padded
from studio.ai.scene_schema import AnimationEvent, SceneObject, SceneV3, StructuredClaim


def gradient_descent(*, initial: float, optimum: float, learning_rate: float,
                     iterations: int = 5) -> Lesson:
    """Gradient descent on a one-parameter convex quadratic, not arbitrary model training."""
    x0 = number(initial,"initial",-8,8)
    c = number(optimum,"optimum",-5,5)
    eta = number(learning_rate,"learning_rate",.01,.49)
    n = count(iterations,"iterations",2,8)
    if abs(x0-c)<.1:
        raise ValueError("Choose a starting value away from the optimum")
    xs = [x0]
    for _ in range(n):
        xs.append(xs[-1]-2*eta*(xs[-1]-c))
    points = [[x,(x-c)**2] for x in xs]
    expr = f"(x-({literal(c)}))**2"
    xr = padded([*xs,c])
    yr = [0,max((v-c)**2 for v in xr)*1.1]
    method = card("method","Gradient descent",["L(w) = (w − c)²","∇L = 2(w − c)",
                  "w_next = w − η∇L"],"A loss function measures how far our parameter is from the optimum. "
                  "The gradient gives the local slope. Subtract a positive multiple of that slope to update the parameter.")
    visual = graph(title="Computed loss at each update",expression=expr,x_range=xr,y_range=yr,
                   points=points,x_label="parameter w",y_label="loss",curve_label="Quadratic loss",
                   claim=StructuredClaim(kind="point_on_function",expr=expr,
                                         object_ids=["graph_curve",*[f"sample_{i}" for i in range(len(xs))]],
                                         tolerance=1e-8),
                   narration=(f"The learning rate is {display(eta)}. Watch the sequence of computed dots. " +
                              " ".join(f"<bookmark mark='sample_{i}'/> Update {i}: loss {display(p[1])}."
                                       for i,p in enumerate(points)) +
                              " The minimum lies at the bottom of this particular convex loss."))
    summary = card("check","What the example proves",
                   [f"Initial loss ≈ {display(points[0][1])}",f"Final loss ≈ {display(points[-1][1])}",
                    "This guarantee is specific to the quadratic and learning rate."],
                   "Each update reduces the loss in this example. This does not establish that arbitrary neural network "
                   "training reaches a global minimum. Learning rate, curvature and initialization matter.")
    return Lesson("Gradient descent on a quadratic",("Explain gradient updates","Interpret a loss curve"),
                  ("One scalar parameter","Convex quadratic","0 < learning rate < 0.5"),
                  {"initial":x0,"optimum":c,"learning_rate":eta,"iterations":n},
                  {"parameters":xs,"losses":[p[1] for p in points]},(method,visual,summary))


def linear_regression(*, x: list[float], y: list[float]) -> Lesson:
    """Ordinary least squares with an intercept and finite bounded paired observations."""
    xs = numbers(x,"x",-20,20)
    ys = numbers(y,"y",-30,30)
    if len(xs)!=len(ys):
        raise ValueError("x and y must have the same length")
    mx,my = math.fsum(xs)/len(xs),math.fsum(ys)/len(ys)
    sxx = math.fsum((v-mx)**2 for v in xs)
    if sxx < 1e-6:
        raise ValueError("OLS slope requires nonconstant x with non-negligible variance")
    slope = math.fsum((a-mx)*(b-my) for a,b in zip(xs,ys))/sxx
    intercept = my-slope*mx
    if abs(slope)>100:
        raise ValueError("Slope exceeds the current bounded visual domain")
    pred = [slope*v+intercept for v in xs]
    residuals = [b-p for b,p in zip(ys,pred)]
    mse = math.fsum(r*r for r in residuals)/len(xs)
    xr = padded(xs)
    yr = padded([*ys,*pred,*(slope*v+intercept for v in xr)])
    expr = f"({literal(slope)})*x+({literal(intercept)})"
    # The fitted mean is an actual point on the fitted line. Observations generally are not.
    points = [[a,b] for a,b in zip(xs,ys)]+[[mx,my]]
    visual = graph(title="Least-squares fit and residuals",expression=expr,
                   x_range=xr,y_range=yr,points=points,residuals=[*residuals,0],
                   x_label="feature x",y_label="target y",curve_label="Fitted line",
                   claim=StructuredClaim(kind="point_on_function",
                                         expr=expr,object_ids=["graph_curve",f"sample_{len(xs)}"],
                                         tolerance=1e-8),
                   narration=("The line is fitted by minimizing squared vertical errors. " +
                              " ".join(f"<bookmark mark='sample_{i}'/> Observation {i+1}: x {display(a)}, y {display(b)}."
                                       for i,(a,b) in enumerate(zip(xs,ys))) +
                              f" <bookmark mark='sample_{len(xs)}'/> The fitted line passes through the sample mean."))
    method = card("method","Ordinary least squares",["ŷ = b + wx","w = Σ((x−x̄)(y−ȳ)) / Σ(x−x̄)²",
                  "b = ȳ − wx̄"],"For paired observations with nonconstant input values, ordinary least squares "
                  "finds a slope and intercept that minimize the sum of squared residuals. "
                  "Center the feature and target to calculate the slope, then recover the intercept.")
    summary = card("check","Fit diagnostics",[f"Slope ≈ {display(slope)}",f"Intercept ≈ {display(intercept)}",
                   f"Training MSE ≈ {display(mse)}"],"The dashed vertical segments represent observed values minus fitted values. "
                   "Mean squared error averages their squares. Training error alone cannot establish predictive performance.")
    return Lesson("Ordinary least-squares regression",("Compute slope and intercept","Interpret residuals and training MSE"),
                  ("Single feature with intercept","Nonconstant feature","Training data only"),
                  {"x":xs,"y":ys},{"slope":slope,"intercept":intercept,"predictions":pred,"residuals":residuals,
                                  "mse":mse,"normal_equations":[math.fsum(residuals),
                                  math.fsum(a*r for a,r in zip(xs,residuals))]},(method,visual,summary))


def softmax_attention(*, logits: list[float], values: list[float]) -> Lesson:
    """One query, one head, scalar values, supplied post-scaling attention logits."""
    ls = numbers(logits,"logits",-40,40,2,6)
    vs = numbers(values,"values",-20,20,2,6)
    if len(ls)!=len(vs):
        raise ValueError("Each attention score must have exactly one corresponding value")
    peak=max(ls)
    weights=[math.exp(v-peak) for v in ls]
    z=math.fsum(weights)
    probs=[w/z for w in weights]
    result=math.fsum(p*v for p,v in zip(probs,vs))
    method=card("method","From scores to weights",["pᵢ = exp(sᵢ − max(s)) / Σ exp(sⱼ − max(s))",
                "output = Σ pᵢ vᵢ"],"Attention uses relative scores to assign weights to values. "
                "Subtracting the largest score before exponentiation avoids needless numerical overflow. "
                "This is one query with scalar values and scores that have already been computed.")
    obj=SceneObject(id="attention_weights",kind="bar_chart",persist=False,values=probs,
                    bar_labels=[f"V{i+1}" for i in range(len(probs))],label="Normalized attention weights")
    visual=SceneV3(scene_id="computed_visual",purpose="Normalized attention weights",
                   narration=("Each bar is the computed weight for its corresponding value. "
                              + " ".join(f"Value {i+1}: weight {display(p)}." for i,p in enumerate(probs))
                              + " The probabilities sum to one."),
                   composition="data_visualization",objects=[obj],
                   events=[AnimationEvent(op="draw",target_id=obj.id)],
                   claims=[StructuredClaim(kind="probability_normalization",object_ids=[obj.id],tolerance=1e-8)])
    summary=card("check","Weighted output",[f"Σ weights ≈ {display(math.fsum(probs))}",
                 f"Weighted value ≈ {display(result)}","One query, one head, scalar values"],
                 "Multiply each weight by its corresponding value and add the products. "
                 f"The result is approximately {display(result)}. "
                 "This demonstrates softmax and aggregation, not the complete transformer architecture or learned attention.")
    return Lesson("Softmax attention: one query",("Compute stable softmax","Explain weighted aggregation"),
                  ("Precomputed logits","Scalar values","No masking or multihead projection"),
                  {"logits":ls,"values":vs},{"weights":probs,"weighted_value":result},(method,visual,summary))
