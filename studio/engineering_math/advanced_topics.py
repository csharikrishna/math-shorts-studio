"""Parameterized engineering mathematics: approximation, signals and eigensystems."""
from __future__ import annotations

import math
import numpy as np

from studio.advanced.contracts import Lesson, card, count, display, literal, number, padded
from studio.ai.scene_schema import (
    AnimationEvent, ConstructionOp, ConstructionParams, SceneObject, SceneV3, StructuredClaim,
)


def taylor_exponential(*, degree: int, probe: float) -> Lesson:
    """Maclaurin approximation to exp(x) with a pointwise error, not a general series solver."""
    n = count(degree,"degree",1,8)
    x = number(probe,"probe",-2,2)
    coeffs = [1/math.factorial(k) for k in range(n+1)]
    approx = math.fsum(c*x**k for k,c in enumerate(coeffs))
    exact = math.exp(x)
    err = abs(exact-approx)
    # Taylor's remainder for exp on the segment from 0 to x.
    bound = math.exp(max(0,x))*abs(x)**(n+1)/math.factorial(n+1)
    samples = [-2+i/25 for i in range(101)]
    poly_samples = [math.fsum(c*v**k for k,c in enumerate(coeffs)) for v in samples]
    yr = padded([0,*poly_samples,math.exp(2)])
    ax = SceneObject(id="taylor_axes",kind="axes",persist=False,x_range=[-2,2],
                     y_range=yr,x_label="x",y_label="y")
    ref = SceneObject(id="taylor_exact",kind="function_plot",persist=False,axes_id=ax.id,
                      expr="exp(x)",label="Exact exponential")
    dot = SceneObject(id="taylor_probe",kind="point",persist=False,axes_id=ax.id,
                      coords=[x,exact],color_role="highlight")
    visual=SceneV3(scene_id="taylor_visual",purpose="Compare exact function with its polynomial",
                   narration=(f"The exponential is the reference curve. <bookmark mark='poly'/> "
                              f"Here is its degree {n} Maclaurin approximation. "
                              f"<bookmark mark='probe'/> At x equal to {display(x)}, compare the approximate and exact values. "
                              "Agreement near zero does not imply that a finite polynomial is the exponential everywhere."),
                   composition="annotated_chart",objects=[ax,ref,dot],
                   constructions=[ConstructionOp(op="taylor_approximation",output_ids=["taylor_poly"],
                                    params=ConstructionParams(expr="exp(x)",degree=n,x0=0,axes_id=ax.id),
                                    color_role="secondary",persist=False,label=f"Degree {n}")],
                   events=[AnimationEvent(op="create",target_id=ax.id),
                           AnimationEvent(op="draw",target_id=ref.id),
                           AnimationEvent(op="draw",target_id="taylor_poly",anchor_mark="poly"),
                           AnimationEvent(op="create",target_id=dot.id,anchor_mark="probe")],
                   claims=[StructuredClaim(kind="coefficient_correctness",expr="exp(x)",expected_degree=n,
                                            expected_value=coeffs[-1],tolerance=1e-8),
                           StructuredClaim(kind="point_on_function",object_ids=[ref.id,dot.id],expr="exp(x)")])
    method=card("taylor_method","Maclaurin expansion",["eˣ = Σ xᵏ/k! (infinite series)",
                f"P_{n}(x) = Σ xᵏ/k! for k = 0,…,{n}","Expand around x = 0"],
                "Repeated differentiation of the exponential gives the same function. "
                "At zero, every derivative equals one. Divide the kth derivative value by k factorial "
                "to obtain the coefficient of the kth power.")
    # The preceding narration describes the derivative generically but the card itself
    # has no formal curve; the numerical coefficient claim belongs to the visual.
    method.narration = ("Every order of differentiation gives the exponential function again. "
                        "At zero, these values are all one. Divide the kth such value by k factorial "
                        "to obtain the coefficient of the kth power.")
    summary=card("taylor_check","Approximation error",[f"P_{n}(x) ≈ {display(approx)}",
                 f"Exact ≈ {display(exact)}",f"Error ≈ {display(err)}",
                 f"Taylor remainder bound ≈ {display(bound)}"],
                 "A finite polynomial is an approximation. Taylor's remainder theorem bounds the absolute error "
                 "using the maximum exponential value between zero and the evaluation point.")
    return Lesson("Maclaurin series for the exponential",("Build a Taylor polynomial","Interpret a remainder bound"),
                  ("Expansion at zero","Real x in [-2,2]"),
                  {"degree":n,"probe":x},{"coefficients":coeffs,"approximation":approx,
                  "exact":exact,"absolute_error":err,"remainder_bound":bound},(method,visual,summary))


def fourier_square(*, odd_terms: int, probe: float) -> Lesson:
    """Unit square wave, period 2*pi; finite odd-harmonic Fourier sum."""
    n=count(odd_terms,"odd_terms",2,12)
    x=number(probe,"probe",-math.pi,math.pi)
    harmonics=list(range(1,2*n,2))
    coefficients=[4/(math.pi*k) for k in harmonics]
    estimate=math.fsum(c*math.sin(k*x) for k,c in zip(harmonics,coefficients))
    # At the jumps the Fourier limit is zero; elsewhere the target is sign(sin x).
    is_jump=abs(math.sin(x))<1e-12
    target=0.0 if is_jump else (1.0 if math.sin(x)>0 else -1.0)
    scenes=[]
    for i,m in enumerate((1,n)):
        prefix=f"fourier_{i}"
        ax=SceneObject(id=f"{prefix}_axes",kind="axes",persist=False,x_range=[-math.pi,math.pi],
                       y_range=[-1.45,1.45],x_label="x (rad)",y_label="amplitude")
        # Draw horizontal pieces separately to avoid interpolating across the discontinuity.
        left=SceneObject(id=f"{prefix}_left",kind="line",persist=False,axes_id=ax.id,
                         coords=[-math.pi,-1],end_coords=[0,-1],line_style="dashed",color_role="secondary")
        right=SceneObject(id=f"{prefix}_right",kind="line",persist=False,axes_id=ax.id,
                          coords=[0,1],end_coords=[math.pi,1],line_style="dashed",color_role="secondary")
        curve=f"{prefix}_sum"
        scenes.append(SceneV3(scene_id=prefix,purpose=f"Square wave with {m} odd harmonics",
                      narration=(f"The dashed horizontal segments show the unit square wave away from its jumps. "
                                 f"<bookmark mark='sum'/> The solid curve is the Fourier sum with {m} odd harmonic terms. "
                                 + ("A single sine wave misses the flat portions." if m==1 else
                                    "The additional harmonics improve the shape away from the jumps, but oscillations near a jump remain.")),
                      composition="annotated_chart",objects=[ax,left,right],
                      constructions=[ConstructionOp(op="fourier_partial_sum",output_ids=[curve],persist=False,
                                       params=ConstructionParams(n_terms=m,axes_id=ax.id),label=f"{m} odd terms")],
                      events=[AnimationEvent(op="create",target_id=ax.id),
                              AnimationEvent(op="draw",target_id=left.id),
                              AnimationEvent(op="draw",target_id=right.id),
                              AnimationEvent(op="draw",target_id=curve,anchor_mark="sum")]))
    method=card("fourier_method","Square-wave Fourier series",
                ["f(x) = sign(sin x), away from jumps","S_N(x) = (4/π) Σ sin(kx)/k",
                 "k = 1, 3, 5, …, 2N−1"],
                "Fourier series represent a periodic function using sinusoidal harmonics. "
                "This odd unit square wave has only odd sine harmonics. Their coefficients are four divided by pi times the harmonic index.")
    summary=card("fourier_check","Finite sum versus target",
                 [f"At x = {display(x)}, S_N ≈ {display(estimate)}",
                  f"Reference Fourier limit = {display(target)}","Gibbs oscillations remain near jumps."],
                 "A finite Fourier sum is not the original discontinuous waveform. At a jump, the limiting series takes the midpoint value zero. "
                 "Away from the jumps it approaches the square wave, while the overshoot near a jump does not vanish in height.")
    # The existing scene validator requires at least one explicit claim, in addition
    # to constructions. Verify the first harmonic is the analytic first term.
    scenes[0].claims.append(StructuredClaim(kind="function_equivalence",
                        expr="4/pi*sin(x)",expected_expr="sin(x)*(4/pi)",
                        object_ids=[f"fourier_0_sum"],tolerance=1e-8))
    return Lesson("Fourier series: square-wave synthesis",("Explain odd harmonics","Interpret Gibbs phenomenon"),
                  ("Unit amplitude","Period 2π","Finite odd-harmonic sum"),
                  {"odd_terms":n,"probe":x},{"harmonics":harmonics,"coefficients":coefficients,
                   "partial_sum":estimate,"reference_limit":target},(method,*scenes,summary))


def symmetric_eigenvectors(*, a: float, b: float, d: float) -> Lesson:
    """Real symmetric 2x2 matrix with distinct, nonzero eigenvalues."""
    aa=number(a,"a",-6,6); bb=number(b,"b",-6,6); dd=number(d,"d",-6,6)
    matrix=np.array([[aa,bb],[bb,dd]],dtype=float)
    vals,vecs=np.linalg.eigh(matrix)
    if abs(vals[1]-vals[0])<.15 or min(abs(vals))<.15:
        raise ValueError("Choose distinct eigenvalues separated by at least 0.15 and away from zero")
    eigvals=[float(v) for v in vals]
    vectors=[]
    for j in range(2):
        v=vecs[:,j]
        # Deterministic sign convention for reproducible plans.
        idx=int(np.argmax(np.abs(v)))
        if v[idx]<0:
            v=-v
        vectors.append([float(z) for z in v])
    images=[[float(z) for z in matrix@np.array(v)] for v in vectors]
    det=aa*dd-bb*bb
    radius=1.2*max(1.0,*[abs(z) for row in images for z in row])
    matrix_obj=SceneObject(id="eigen_matrix",kind="matrix",persist=False,
                           matrix_rows=[[display(aa),display(bb)],[display(bb),display(dd)]],label="Symmetric A")
    matrix_scene=SceneV3(scene_id="eigen_matrix_scene",purpose="The matrix and its eigenvalue equation",
                        narration=("A real symmetric matrix has real eigenvalues and an orthonormal eigenbasis. "
                                   f"For this matrix the two eigenvalues are approximately {display(eigvals[0])} "
                                   f"and {display(eigvals[1])}."),
                        composition="centered_focus",objects=[matrix_obj],
                        events=[AnimationEvent(op="reveal",target_id=matrix_obj.id)],
                        claims=[StructuredClaim(kind="eigenvalue_determinant",matrix_2x2=matrix.tolist(),
                                                expected_value=det,tolerance=1e-8)])
    visual_scenes=[]
    for i,(v,av,lam) in enumerate(zip(vectors,images,eigvals)):
        prefix=f"eigen_{i}"
        ax=SceneObject(id=f"{prefix}_axes",kind="axes",persist=False,x_range=[-radius,radius],
                       y_range=[-radius,radius],equal_aspect=True)
        source=SceneObject(id=f"{prefix}_v",kind="vector",persist=False,axes_id=ax.id,
                           coords=[0,0],end_coords=v,line_arrow=True,color_role="primary",label="v")
        image=SceneObject(id=f"{prefix}_av",kind="vector",persist=False,axes_id=ax.id,
                           coords=[0,0],end_coords=av,line_arrow=True,color_role="secondary",label="Av")
        visual_scenes.append(SceneV3(scene_id=prefix,purpose=f"Eigenvector {i+1} and its image",
                              narration=(f"This unit vector is eigenvector {i+1}. <bookmark mark='image'/> "
                                         f"Its matrix image equals the same vector multiplied by {display(lam)}. "
                                         "A negative eigenvalue reverses the direction; a positive one preserves it."),
                              composition="annotated_chart",objects=[ax,source,image],
                              events=[AnimationEvent(op="create",target_id=ax.id),
                                      AnimationEvent(op="draw",target_id=source.id),
                                      AnimationEvent(op="draw",target_id=image.id,anchor_mark="image")]))
    summary=card("eigen_check","Eigenvalue identity",
                 [f"λ₁ ≈ {display(eigvals[0])}",f"λ₂ ≈ {display(eigvals[1])}",
                  f"λ₁λ₂ = det(A) ≈ {display(det)}"],
                 "An eigenvector is a nonzero direction whose image is a scalar multiple of itself. "
                 "For this two by two matrix the product of its eigenvalues gives its signed area scaling factor. "
                 "General nonsymmetric matrices need not have this real orthonormal eigenbasis.")
    return Lesson("Symmetric matrices and eigenvectors",("Interpret Av = λv","Relate eigenvalues to area scaling"),
                  ("Real symmetric 2x2 matrix","Distinct nonzero eigenvalues"),
                  {"a":aa,"b":bb,"d":dd},{"matrix":matrix.tolist(),"eigenvalues":eigvals,
                   "unit_eigenvectors":vectors,"images":images,"determinant":det,
                   "eigen_residuals":[math.hypot(*(np.array(av)-lam*np.array(v))) for v,av,lam in zip(vectors,images,eigvals)]},
                  (matrix_scene,*visual_scenes,summary))
