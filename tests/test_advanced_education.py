"""Advanced capability calculations and integration with the real scene schema."""
from __future__ import annotations

import math
import unittest

from studio.advanced.planner import build_plan, verify_reproducible
from studio.ai_ml.lessons import gradient_descent, linear_regression, softmax_attention
from studio.engineering_math.lessons import euler_decay,newton_root
from studio.engineering_math.advanced_topics import fourier_square,symmetric_eigenvectors,taylor_exponential
from studio.ai_ml.optimization import logistic_loss


CASES=[
    ("engineering_math","newton_root",{"radicand":7,"initial":3,"iterations":4}),
    ("engineering_math","euler_decay",{"rate":.8,"initial":5,"step":.2,"iterations":5}),
    ("ai_ml","gradient_descent",{"initial":-3,"optimum":2,"learning_rate":.15,"iterations":5}),
    ("ai_ml","linear_regression",{"x":[-2,0,1,3],"y":[-1,2,4,7]}),
    ("ai_ml","softmax_attention",{"logits":[2,1,-1],"values":[4,-2,6]}),
    ("engineering_math","taylor_exponential",{"degree":5,"probe":1.1}),
    ("engineering_math","fourier_square",{"odd_terms":5,"probe":.75}),
    ("engineering_math","symmetric_eigenvectors",{"a":3,"b":1,"d":2}),
    ("ai_ml","logistic_loss",{"feature":2,"weight":.8,"bias":-.5,"target":1}),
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

    def test_taylor_error_bound(self):
        for n in range(1,9):
            for x in (-2,-.5,0,.8,2):
                r=taylor_exponential(degree=n,probe=x).evidence
                self.assertLessEqual(r["absolute_error"],r["remainder_bound"]+1e-12)
                self.assertAlmostEqual(r["coefficients"][-1],1/math.factorial(n))

    def test_fourier_terms_and_jump(self):
        r=fourier_square(odd_terms=6,probe=.6).evidence
        self.assertEqual(r["harmonics"],[1,3,5,7,9,11])
        self.assertAlmostEqual(r["partial_sum"],4/math.pi*sum(math.sin(k*.6)/k for k in r["harmonics"]))
        self.assertAlmostEqual(fourier_square(odd_terms=6,probe=0).evidence["partial_sum"],0)

    def test_symmetric_eigenpair_invariants(self):
        for a,b,d in ((3,1,2),(-3,1,2),(3,0,2)):
            r=symmetric_eigenvectors(a=a,b=b,d=d).evidence
            self.assertAlmostEqual(math.prod(r["eigenvalues"]),a*d-b*b)
            for v,av,lam in zip(r["unit_eigenvectors"],r["images"],r["eigenvalues"]):
                self.assertAlmostEqual(math.hypot(*v),1)
                for p,q in zip(av,v):
                    self.assertAlmostEqual(p,lam*q)
            self.assertAlmostEqual(sum(p*q for p,q in zip(*r["unit_eigenvectors"])),0)

    def test_logistic_gradient_and_extremes(self):
        for feature,weight,bias,target in ((2,.8,-.5,1),(5,5,5,0),(-5,5,-5,1),(0,1,0,0)):
            r=logistic_loss(feature=feature,weight=weight,bias=bias,target=target).evidence
            self.assertTrue(0<=r["probability"]<=1)
            self.assertGreaterEqual(r["loss"],0)
            self.assertAlmostEqual(r["weight_gradient"],r["finite_difference_weight_gradient"],places=6)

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
                    self.assertGreaterEqual(len(plan.scenes),3)
                    self.assertTrue(any(s.claims for s in plan.scenes))

    def test_tampering_rejected(self):
        plan=build_plan(*CASES[0])
        plan.scenes[-1].narration="Incorrect modified explanation."
        with self.assertRaises(ValueError):
            verify_reproducible(plan)
