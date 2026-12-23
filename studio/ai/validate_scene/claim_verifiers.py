"""Symbolic, geometric, probability, and linear-algebra StructuredClaim verifiers."""

from __future__ import annotations

import math

from studio.ai.expr import compile_expr
from studio.ai.math_truth import (
    bayes_posterior,
    definite_integral,
    distribution_stats,
    eval_function,
    extract_taylor_coefficients,
    functions_equivalent,
    is_local_minimum,
    is_row_stochastic_matrix,
    is_stationary_point,
    matrix_transform_and_eigen,
    symbolic_derivative,
    verify_eigenvalue_stability_regime,
    verify_graph_stochastic_weights,
    verify_polynomial_degree,
    verify_stationary_distribution,
)
from studio.ai.scene_schema import SceneObject, SceneV3, StructuredClaim, VideoPlanV3
from studio.ai.world_model import is_right_triangle, is_square, polygon_area, triangles_congruent, verify_partition

_POLYGON_KINDS = ("right_triangle", "square", "congruent_triangles", "nonzero_area", "partition_of", "area_conservation", "area_equality")


def _verify_polygon_claim(
    where: str,
    cl: StructuredClaim,
    live_objs: dict[str, SceneObject],
    live_polys: dict[str, list[list[float]]],
    issues: list[str],
    verified_claims: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> None:
    non_polys = [oid for oid in cl.object_ids if live_objs[oid].kind != "polygon"]
    if non_polys:
        msg = f"{where} claim {cl.kind}: incompatible non-polygon object(s) {non_polys}."
        issues.append(msg); failed_claims.append(msg)
        return
    polys = [live_polys[oid] for oid in cl.object_ids if oid in live_polys]
    if cl.kind == "right_triangle":
        bad = [oid for oid, verts in zip(cl.object_ids, polys) if not is_right_triangle(verts)]
        if bad:
            msg = f"{where} claim right_triangle: {bad} not valid right triangle(s)."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: right_triangle({cl.object_ids})")
    elif cl.kind == "square":
        bad = [oid for oid, verts in zip(cl.object_ids, polys) if not is_square(verts)]
        if bad:
            msg = f"{where} claim square: {bad} not valid square(s)."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: square({cl.object_ids})")
    elif cl.kind == "congruent_triangles":
        if len(polys) < 2 or any(not triangles_congruent(polys[0], v) for v in polys[1:]):
            msg = f"{where} claim congruent_triangles: triangles {cl.object_ids} are not congruent."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: congruent_triangles({cl.object_ids})")
    elif cl.kind == "nonzero_area":
        if any(polygon_area(v) <= 1e-6 for v in polys):
            msg = f"{where} claim nonzero_area: zero-area polygon in {cl.object_ids}."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: nonzero_area({cl.object_ids})")
    elif cl.kind == "partition_of":
        cid = cl.container_id
        if not cid or cid not in live_polys:
            msg = f"{where} claim partition_of: container_id {cid!r} is not a live polygon."
            issues.append(msg); failed_claims.append(msg)
        else:
            p_issues = verify_partition(polys, live_polys[cid])
            if p_issues:
                for pi in p_issues:
                    issues.append(f"{where} claim partition_of: {pi}")
                failed_claims.append(f"{where}: partition_of({cl.object_ids} in {cid})")
            else:
                verified_claims.append(f"{where}: partition_of({cl.object_ids} in {cid})")
    elif cl.kind in ("area_conservation", "area_equality"):
        cid = cl.container_id
        total_pieces = sum(polygon_area(pc) for pc in polys)
        if cid and cid in live_polys:
            target_area = polygon_area(live_polys[cid])
            if abs(total_pieces - target_area) > cl.tolerance:
                msg = f"{where} claim {cl.kind}: sum={total_pieces:.4f} vs {cid}={target_area:.4f}."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: {cl.kind}({cl.object_ids} == {cid})")
        elif cl.expected_value is not None:
            if abs(total_pieces - cl.expected_value) > cl.tolerance:
                msg = f"{where} claim {cl.kind}: sum={total_pieces:.4f} vs expected={cl.expected_value:.4f}."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: {cl.kind}({cl.object_ids} == {cl.expected_value})")
        else:
            msg = f"{where} claim {cl.kind}: requires container_id or expected_value."
            issues.append(msg); unsupported_claims.append(msg)


def _verify_calculus_symbolic_claim(
    where: str,
    cl: StructuredClaim,
    live_objs: dict[str, SceneObject],
    issues: list[str],
    verified_claims: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> bool:
    if cl.kind == "point_on_function":
        pts = [live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind == "point"]
        fns = [live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind == "function_plot"]
        expr = cl.expr or (fns[0].expr if fns else None)
        if not pts or not expr:
            msg = f"{where} claim point_on_function: requires a point object and function_plot/expr."
            issues.append(msg); failed_claims.append(msg)
        else:
            ok_all = True
            for pt in pts:
                if not pt.coords or len(pt.coords) < 2:
                    ok_all = False; break
                try:
                    yv = eval_function(expr, pt.coords[0])
                except Exception as exc:
                    ok_all = False
                    msg = f"{where} claim point_on_function: invalid expr {expr!r} ({exc})."
                    issues.append(msg); failed_claims.append(msg)
                    break
                if abs(yv - pt.coords[1]) > cl.tolerance:
                    ok_all = False
                    msg = f"{where} claim point_on_function: point {pt.id}={pt.coords} does not lie on {expr} (f(x)={yv:.4f})."
                    issues.append(msg); failed_claims.append(msg)
            if ok_all:
                verified_claims.append(f"{where}: point_on_function({cl.object_ids})")
        return True

    if cl.kind in ("stationary_point", "local_minimum"):
        expr = cl.expr or next((live_objs[oid].expr for oid in cl.object_ids if live_objs[oid].kind == "function_plot" and live_objs[oid].expr), None)
        xv = cl.x_val
        if xv is None:
            pt = next((live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind == "point" and live_objs[oid].coords), None)
            xv = pt.coords[0] if pt and pt.coords else None
        if not expr or xv is None:
            msg = f"{where} claim {cl.kind}: requires expr and x_val (or point)."
            issues.append(msg); failed_claims.append(msg)
        else:
            try:
                ok = is_stationary_point(expr, xv, tol=cl.tolerance) if cl.kind == "stationary_point" else is_local_minimum(expr, xv, tol=cl.tolerance)
                if not ok:
                    msg = f"{where} claim {cl.kind}: x={xv} is not a valid {cl.kind} of {expr}."
                    issues.append(msg); failed_claims.append(msg)
                else:
                    verified_claims.append(f"{where}: {cl.kind}({expr} at x={xv})")
            except Exception as exc:
                msg = f"{where} claim {cl.kind}: invalid expr {expr!r} ({exc})."
                issues.append(msg); failed_claims.append(msg)
        return True

    if cl.kind == "derivative_equality":
        if not cl.expr or not cl.expected_expr:
            msg = f"{where} claim derivative_equality: requires expr and expected_expr."
            issues.append(msg); failed_claims.append(msg)
        else:
            try:
                d = symbolic_derivative(cl.expr)
                if not functions_equivalent(d, cl.expected_expr):
                    msg = f"{where} claim derivative_equality: d/dx({cl.expr})={d} != {cl.expected_expr}."
                    issues.append(msg); failed_claims.append(msg)
                else:
                    verified_claims.append(f"{where}: derivative_equality({cl.expr})")
            except Exception as exc:
                msg = f"{where} claim derivative_equality: invalid expression ({exc})."
                issues.append(msg); failed_claims.append(msg)
        return True

    if cl.kind == "function_equivalence":
        try:
            if not cl.expr or not cl.expected_expr or not functions_equivalent(cl.expr, cl.expected_expr):
                msg = f"{where} claim function_equivalence: {cl.expr} != {cl.expected_expr}."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: function_equivalence({cl.expr})")
        except Exception as exc:
            msg = f"{where} claim function_equivalence: invalid expression ({exc})."
            issues.append(msg); failed_claims.append(msg)
        return True

    if cl.kind == "polynomial_degree":
        expr = cl.expr or next((live_objs[oid].expr for oid in cl.object_ids if live_objs[oid].expr), None)
        try:
            if not expr or cl.expected_degree is None or not verify_polynomial_degree(expr, cl.expected_degree):
                msg = f"{where} claim polynomial_degree: {expr} does not have degree {cl.expected_degree}."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: polynomial_degree({cl.expected_degree})")
        except Exception as exc:
            msg = f"{where} claim polynomial_degree: {exc}"
            issues.append(msg); failed_claims.append(msg)
        return True

    if cl.kind == "coefficient_correctness":
        if not cl.expr or cl.expected_degree is None or cl.expected_value is None:
            msg = f"{where} claim coefficient_correctness: requires expr, expected_degree, and expected_value."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            try:
                coeffs = extract_taylor_coefficients(cl.expr, cl.expected_degree)
                if abs(coeffs[cl.expected_degree] - cl.expected_value) > cl.tolerance:
                    msg = f"{where} claim coefficient_correctness: coeff[{cl.expected_degree}]={coeffs[cl.expected_degree]:.5f} != {cl.expected_value}."
                    issues.append(msg); failed_claims.append(msg)
                else:
                    verified_claims.append(f"{where}: coefficient_correctness({cl.expr})")
            except Exception as exc:
                msg = f"{where} claim coefficient_correctness: invalid scalar expression {cl.expr!r} ({exc})."
                issues.append(msg); failed_claims.append(msg)
        return True

    if cl.kind == "definite_integral_value":
        if not cl.expr or cl.a_bound is None or cl.b_bound is None or cl.expected_value is None:
            msg = f"{where} claim definite_integral_value: requires expr, a_bound, b_bound, expected_value."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            try:
                res = definite_integral(cl.expr, cl.a_bound, cl.b_bound)
                val = float(res["integral_exact"])  # type: ignore[arg-type]
                if abs(val - cl.expected_value) > max(cl.tolerance, 1e-2):
                    msg = f"{where} claim definite_integral_value: got {val:.5f} != {cl.expected_value}."
                    issues.append(msg); failed_claims.append(msg)
                else:
                    verified_claims.append(f"{where}: definite_integral_value({val:.4f})")
            except Exception as exc:
                msg = f"{where} claim definite_integral_value: {exc}"
                issues.append(msg); failed_claims.append(msg)
        return True

    return False


def _verify_probability_claim(
    where: str,
    cl: StructuredClaim,
    live_objs: dict[str, SceneObject],
    issues: list[str],
    verified_claims: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> bool:
    if cl.kind == "probability_normalization":
        bars = [live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind == "bar_chart"]
        if not bars:
            msg = f"{where} claim probability_normalization: requires a bar_chart object."
            issues.append(msg); failed_claims.append(msg)
        else:
            s = sum(bars[0].values)
            if abs(s - 1.0) > max(cl.tolerance, 1e-3) or any(v < 0 for v in bars[0].values):
                msg = f"{where} claim probability_normalization: values sum to {s:.5f} (expected 1.0)."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: probability_normalization({bars[0].id})")
        return True

    if cl.kind == "conditional_probability":
        if cl.prior is None or cl.likelihood is None or cl.false_positive is None or cl.expected_value is None:
            msg = f"{where} claim conditional_probability: requires prior, likelihood, false_positive, expected_value."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            res = bayes_posterior(cl.prior, cl.likelihood, cl.false_positive)
            if abs(res["posterior"] - cl.expected_value) > max(cl.tolerance, 1e-3):
                msg = f"{where} claim conditional_probability: posterior={res['posterior']:.4f} != {cl.expected_value:.4f}."
                issues.append(msg); failed_claims.append(msg)
            elif abs(res["delta"]) < 1e-4:
                msg = f"{where} claim conditional_probability: evidence is independent of hypothesis (posterior == prior == {cl.prior:.4f})."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: conditional_probability(posterior={res['posterior']:.4f})")
        return True

    if cl.kind == "distribution_stats":
        bars = [live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind == "bar_chart"]
        if not bars or not bars[0].bar_labels or cl.mu is None or cl.sigma is None:
            msg = f"{where} claim distribution_stats: requires labeled bar_chart, mu, and sigma."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            try:
                supp = [float(x) for x in bars[0].bar_labels]
                mu_calc, sig_calc = distribution_stats(supp, bars[0].values)
                if abs(mu_calc - cl.mu) > max(cl.tolerance, 1e-2) or abs(sig_calc - cl.sigma) > max(cl.tolerance, 1e-2):
                    msg = f"{where} claim distribution_stats: got (mu={mu_calc:.4f}, sigma={sig_calc:.4f}) != ({cl.mu}, {cl.sigma})."
                    issues.append(msg); failed_claims.append(msg)
                else:
                    verified_claims.append(f"{where}: distribution_stats(mu={mu_calc:.2f}, sigma={sig_calc:.2f})")
            except ValueError as exc:
                msg = f"{where} claim distribution_stats: {exc}"
                issues.append(msg); failed_claims.append(msg)
        return True

    return False


def _verify_linalg_ode_markov_claim(
    where: str,
    sc: SceneV3,
    cl: StructuredClaim,
    live_objs: dict[str, SceneObject],
    issues: list[str],
    verified_claims: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> bool:
    if cl.kind == "eigenvalue_determinant":
        if not cl.matrix_2x2 or cl.expected_value is None:
            msg = f"{where} claim eigenvalue_determinant: requires matrix_2x2 and expected_value (determinant)."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            try:
                eig = matrix_transform_and_eigen(cl.matrix_2x2)
                det_v = float(eig["determinant"])  # type: ignore[arg-type]
                if abs(det_v - cl.expected_value) > max(cl.tolerance, 1e-3):
                    msg = f"{where} claim eigenvalue_determinant: det={det_v:.4f} != {cl.expected_value}."
                    issues.append(msg); failed_claims.append(msg)
                else:
                    verified_claims.append(f"{where}: eigenvalue_determinant(det={det_v:.4f})")
            except Exception as exc:
                msg = f"{where} claim eigenvalue_determinant: {exc}"
                issues.append(msg); failed_claims.append(msg)
        return True

    if cl.kind == "eigenvalue_stability_regime":
        if not cl.matrix_2x2:
            msg = f"{where} claim eigenvalue_stability_regime: requires matrix_2x2."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            try:
                ok_reg, reg_detail = verify_eigenvalue_stability_regime(
                    cl.matrix_2x2, expected_regime=cl.expected_regime, statement=cl.statement or sc.narration,
                )
                if not ok_reg:
                    msg = f"{where} claim eigenvalue_stability_regime: {reg_detail}."
                    issues.append(msg); failed_claims.append(msg)
                else:
                    verified_claims.append(f"{where}: eigenvalue_stability_regime({reg_detail})")
            except Exception as exc:
                msg = f"{where} claim eigenvalue_stability_regime: {exc}"
                issues.append(msg); failed_claims.append(msg)
        return True

    if cl.kind == "ode_equilibrium":
        if not cl.dx_expr or not cl.dy_expr:
            msg = f"{where} claim ode_equilibrium: requires dx_expr and dy_expr."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            try:
                from studio.ai.simulation import infer_phase_var_names

                v0, v1 = infer_phase_var_names(cl.dx_expr, cl.dy_expr)
                scope_e = tuple(dict.fromkeys([v0, v1, "t"]))
                fx = compile_expr(cl.dx_expr, scope_e)
                fy = compile_expr(cl.dy_expr, scope_e)
                xv, yv = float(cl.x_val or 0.0), float(cl.expected_value or 0.0)
                kw_e = {v0: xv, v1: yv, "t": 0.0}
                dx_v, dy_v = float(fx(**kw_e)), float(fy(**kw_e))
                if math.hypot(dx_v, dy_v) > max(cl.tolerance, 1e-3):
                    msg = (
                        f"{where} claim ode_equilibrium: |({dx_v:.4f}, {dy_v:.4f})| != 0 at ({xv}, {yv}) "
                        "— both dx_expr and dy_expr must vanish at a fixed point; use simulation_trajectory_bounds for oscillating/non-equilibrium states."
                    )
                    issues.append(msg); failed_claims.append(msg)
                else:
                    verified_claims.append(f"{where}: ode_equilibrium({xv}, {yv})")
            except Exception as exc:
                msg = f"{where} claim ode_equilibrium: {exc}"
                issues.append(msg); failed_claims.append(msg)
        return True

    if cl.kind == "markov_stochastic_invariant":
        mats = [live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind == "matrix"]
        bars = [live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind == "bar_chart"]
        graphs = [live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind == "graph_network"]
        mk_con = next((c for c in sc.constructions if c.op == "markov_chain_evolution" and c.params.transition_matrix), None)
        checked_any = False
        mk_failed = False
        for mat_obj in mats:
            try:
                p_mat = [[float(cell) for cell in row] for row in mat_obj.matrix_rows]
            except ValueError:
                p_mat = []
            if p_mat:
                ok_m, m_msg = is_row_stochastic_matrix(p_mat, tol=max(cl.tolerance, 2e-2))
                checked_any = True
                if not ok_m:
                    msg = f"{where} claim markov_stochastic_invariant ({mat_obj.id}): {m_msg}."
                    issues.append(msg); failed_claims.append(msg); mk_failed = True
        for bar_obj in bars:
            checked_any = True
            if mk_con and mk_con.params.transition_matrix and bar_obj.values:
                ok_s, s_msg = verify_stationary_distribution(mk_con.params.transition_matrix, bar_obj.values, tol=max(cl.tolerance, 2e-2))
                if not ok_s:
                    msg = f"{where} claim markov_stochastic_invariant ({bar_obj.id}): {s_msg}."
                    issues.append(msg); failed_claims.append(msg); mk_failed = True
            elif abs(sum(bar_obj.values) - 1.0) > max(cl.tolerance, 2e-2) or any(v < -1e-6 for v in bar_obj.values):
                msg = f"{where} claim markov_stochastic_invariant ({bar_obj.id}): distribution sum={sum(bar_obj.values):.4f} != 1.0."
                issues.append(msg); failed_claims.append(msg); mk_failed = True
        for g_obj in graphs:
            checked_any = True
            ok_g, g_msg = verify_graph_stochastic_weights(len(g_obj.points_list), g_obj.edge_pairs, tol=max(cl.tolerance, 5e-2))
            if not ok_g:
                msg = f"{where} claim markov_stochastic_invariant ({g_obj.id}): {g_msg}."
                issues.append(msg); failed_claims.append(msg); mk_failed = True
        if not checked_any and mk_con and mk_con.params.transition_matrix:
            ok_m, m_msg = is_row_stochastic_matrix(mk_con.params.transition_matrix, tol=max(cl.tolerance, 2e-2))
            checked_any = True
            if not ok_m:
                msg = f"{where} claim markov_stochastic_invariant: {m_msg}."
                issues.append(msg); failed_claims.append(msg); mk_failed = True
        if not checked_any:
            msg = f"{where} claim markov_stochastic_invariant: no verifiable stochastic matrix, distribution bar_chart, or weighted graph linked in object_ids."
            issues.append(msg); unsupported_claims.append(msg)
        elif not mk_failed:
            verified_claims.append(f"{where}: markov_stochastic_invariant({cl.object_ids})")
        return True

    return False


def verify_static_or_symbolic_claim(
    where: str,
    plan: VideoPlanV3,
    sc: SceneV3,
    cl: StructuredClaim,
    live_objs: dict[str, SceneObject],
    live_polys: dict[str, list[list[float]]],
    issues: list[str],
    verified_claims: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> bool:
    """Verify static, symbolic, geometry, probability, or Markov claims. Returns True if handled."""
    if cl.kind == "capability_evidence":
        from studio.advanced.verification import verify_evidence_claim

        ok_ev, msg_ev = verify_evidence_claim(plan, cl)
        if ok_ev:
            verified_claims.append(f"{where}: capability_evidence({msg_ev})")
        else:
            msg = f"{where} claim capability_evidence: {msg_ev}"
            issues.append(msg); failed_claims.append(msg)
        return True
    if cl.kind in _POLYGON_KINDS:
        _verify_polygon_claim(where, cl, live_objs, live_polys, issues, verified_claims, failed_claims, unsupported_claims)
        return True
    if _verify_calculus_symbolic_claim(where, cl, live_objs, issues, verified_claims, failed_claims, unsupported_claims):
        return True
    if _verify_probability_claim(where, cl, live_objs, issues, verified_claims, failed_claims, unsupported_claims):
        return True
    if cl.kind == "convergence_assumptions":
        if not cl.statement.strip():
            msg = f"{where} claim convergence_assumptions: statement must explicitly specify assumptions."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: convergence_assumptions")
        return True
    return _verify_linalg_ode_markov_claim(where, sc, cl, live_objs, issues, verified_claims, failed_claims, unsupported_claims)
