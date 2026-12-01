"""Advanced capability calculations and integration with the real scene schema."""
from __future__ import annotations

import math
import unittest

from studio.advanced.planner import build_plan, verify_reproducible
from studio.ai_ml.lessons import gradient_descent, linear_regression, softmax_attention
from studio.engineering_math.lessons import euler_decay,newton_root


CASES=[
    ("engineering_math","newton_root",{"radicand":7,"initial":3,"iterations":4}),
    ("engineering_math","euler_decay",{"rate":.8,"initial":5,"step":.2,"iterations":5}),
    ("ai_ml","gradient_descent",{"initial":-3,"optimum":2,"learning_rate":.15,"iterations":5}),
    ("ai_ml","linear_regression",{"x":[-2,0,1,3],"y":[-1,2,4,7]}),
    ("ai_ml","softmax_attention",{"logits":[2,1,-1],"values":[4,-2,6]}),
]


class TestAdvancedMath(unittest.TestCase):
    def test_newton_recursion_and_residual(self):
        for a in (.5,2,7,32):
            r=newton_root(radicand=a,initial=3,iterations=6).evidence
            for x,y in zip(r["iterates"],r["iterates"][1:]):
                self.assertAlmostEqual(y,(x+a/x)/2)
            self.assertAlmostEqual(r["iterates"][-1],math.sqrt(a),places=6)
            self.assertAlmostEqual(r["residual"],abs(r["iterates"][-1]**2-a))

    def test_euler_discretization(self):
        r=euler_decay(rate=1,initial=4,step=.25,iterations=4).evidence
        self.assertAlmostEqual(r["points"][-1][1],4*.75**4)
        self.assertAlmostEqual(r["exact_final"],4/math.e)
        self.assertGreater(r["absolute_error"],0)
        with self.assertRaises(ValueError):
            euler_decay(rate=2,initial=4,step=.8)

    def test_gradient_updates(self):
        for eta in (.01,.15,.49):
            r=gradient_descent(initial=-3,optimum=2,learning_rate=eta).evidence
            self.assertTrue(all(a>b for a,b in zip(r["losses"],r["losses"][1:])))
            for a,b in zip(r["parameters"],r["parameters"][1:]):
                self.assertAlmostEqual(b,a-2*eta*(a-2))

    def test_ols_normal_equations(self):
        r=linear_regression(x=[1,2,3],y=[3,5,7]).evidence
        self.assertAlmostEqual(r["slope"],2)
        self.assertAlmostEqual(r["intercept"],1)
        self.assertAlmostEqual(r["mse"],0)
        r=linear_regression(x=[-2,0,1,3],y=[-1,2,4,7]).evidence
        for v in r["normal_equations"]:
            self.assertAlmostEqual(v,0)
        with self.assertRaises(ValueError):
            linear_regression(x=[2,2,2],y=[1,2,3])

    def test_softmax_stability_and_shift_invariance(self):
        a=softmax_attention(logits=[30,31,32],values=[-2,1,5]).evidence
        b=softmax_attention(logits=[-2,-1,0],values=[-2,1,5]).evidence
        self.assertAlmostEqual(sum(a["weights"]),1)
        for p,q in zip(a["weights"],b["weights"]):
            self.assertAlmostEqual(p,q)
        self.assertAlmostEqual(a["weighted_value"],sum(p*v for p,v in zip(a["weights"],[-2,1,5])))

    def test_invalid_inputs(self):
        for bad in (True,float("nan"),float("inf"),"2"):
            with self.assertRaises(ValueError):
                newton_root(radicand=bad,initial=3)
        with self.assertRaises(ValueError):
            softmax_attention(logits=[1,2],values=[1,2,3])
        with self.assertRaises(ValueError):
            build_plan("engineering_math","unimplemented",{})
        with self.assertRaises(ValueError):
            build_plan("ai_ml","gradient_descent",{"initial":1,"optimum":0,"learning_rate":.5})


class TestAdvancedPlans(unittest.TestCase):
    def test_all_capabilities_both_formats(self):
        for track,topic,inputs in CASES:
            for fmt in ("shorts_hd","widescreen_hd"):
                with self.subTest(topic=topic,format=fmt):
                    plan=build_plan(track,topic,inputs,format_name=fmt)
                    verify_reproducible(plan)
                    self.assertEqual(plan.audience,"undergraduate")
                    self.assertEqual(len(plan.scenes),3)
                    self.assertTrue(any(s.claims for s in plan.scenes))

    def test_tampering_rejected(self):
        plan=build_plan(*CASES[0])
        plan.scenes[-1].narration="Incorrect modified explanation."
        with self.assertRaises(ValueError):
            verify_reproducible(plan)
