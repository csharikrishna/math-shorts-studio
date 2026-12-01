"""A transparent binary logistic neuron, with loss and independently checkable gradient."""
from __future__ import annotations

import math
from studio.advanced.contracts import Lesson, card, display, number
from studio.ai.scene_schema import AnimationEvent, SceneObject, SceneV3, StructuredClaim


def logistic_loss(*, feature: float, weight: float, bias: float, target: int) -> Lesson:
    """One example, one scalar input, binary cross entropy with a stable logit formula."""
    x=number(feature,"feature",-5,5)
    w=number(weight,"weight",-5,5)
    b=number(bias,"bias",-5,5)
    if type(target) is not int or target not in (0,1):
        raise ValueError("target must be integer 0 or 1")
    z=w*x+b
    p=1/(1+math.exp(-z))
    loss=max(z,0)-target*z+math.log1p(math.exp(-abs(z)))
    dz=p-target
    dw=dz*x
    # Independent finite-difference check of the derivative of the scalar loss.
    def loss_at(w0: float) -> float:
        z0=w0*x+b
        return max(z0,0)-target*z0+math.log1p(math.exp(-abs(z0)))
    eps=1e-5
    numeric=(loss_at(w+eps)-loss_at(w-eps))/(2*eps)
    if not math.isclose(dw,numeric,rel_tol=1e-5,abs_tol=1e-7):
        raise ValueError("Analytic and numerical gradient disagree")
    method=card("logistic_method","Binary logistic neuron",["z = wx + b","p = 1/(1 + exp(−z))",
                 "L = −[y log(p) + (1−y) log(1−p)]"],
                 "A binary logistic neuron maps a real logit to a class one probability. "
                 "Binary cross entropy penalizes assigning low probability to the observed label. "
                 "The implementation computes the equivalent stable logit expression.")
    obj=SceneObject(id="logistic_probabilities",kind="bar_chart",persist=False,values=[1-p,p],
                    bar_labels=["Class 0","Class 1"],label="Predicted probabilities")
    visual=SceneV3(scene_id="logistic_visual",purpose="Model output probabilities",
                   narration=(f"The logit is {display(z)}. The predicted probability of class one is "
                              f"{display(p)}. The observed class is {target}. "
                              "The two probabilities sum to one; these are model outputs, not evidence of calibration."),
                   composition="data_visualization",objects=[obj],
                   events=[AnimationEvent(op="draw",target_id=obj.id)],
                   claims=[StructuredClaim(kind="probability_normalization",object_ids=[obj.id],tolerance=1e-8)])
    check=card("logistic_check","Loss and gradient",[f"Loss ≈ {display(loss)}",
               f"∂L/∂z = p−y ≈ {display(dz)}",f"∂L/∂w = (p−y)x ≈ {display(dw)}"],
               "Apply the chain rule to binary cross entropy and the sigmoid. "
               "The logit gradient simplifies to predicted probability minus the observed label. "
               "Multiply by the feature for the weight gradient. A numerical finite difference independently checks the derivative in this example.")
    return Lesson("Logistic regression: loss and gradient",("Compute binary cross entropy","Apply the chain rule"),
                  ("One observation","One scalar feature","Binary target","No regularization"),
                  {"feature":x,"weight":w,"bias":b,"target":target},{"logit":z,"probability":p,"loss":loss,
                   "weight_gradient":dw,"bias_gradient":dz,"finite_difference_weight_gradient":numeric},
                  (method,visual,check))
