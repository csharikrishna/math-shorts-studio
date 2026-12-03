"""Spectral and dynamical-simulation StructuredClaim verifiers."""

from __future__ import annotations

import math
import re

import numpy as np

from studio.ai.scene_schema import SceneObject, SceneV3, StructuredClaim, VideoPlanV3
from studio.ai.world_model import all_coords_finite


def verify_model_linked_claim(
    where: str,
    plan: VideoPlanV3,
    sc: SceneV3,
    cl: StructuredClaim,
    live_objs: dict[str, SceneObject],
    computed_models: dict[str, dict[str, object]],
    issues: list[str],
    verified_claims: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> None:
    """Verify spectral-pipeline and dynamical-simulation StructuredClaim variants."""
    if cl.kind in (
        "fourier_winding_centroid",
        "spectral_derivation_consistency",
        "signal_filtering_equivalence",
        "parseval_energy_conservation",
    ):
        _verify_spectral_claim(where, cl, live_objs, computed_models, issues, verified_claims, failed_claims, unsupported_claims)
        return

    if cl.kind in (
        "simulation_trajectory_bounds",
        "frequency_response_peak",
        "state_bounds",
        "positivity",
        "conservation_law",
        "energy_dissipation",
        "periodicity",
        "numerical_accuracy",
        "parameter_validity",
        "physical_units",
    ):
        _verify_dynamical_claim(where, plan, sc, cl, live_objs, computed_models, issues, verified_claims, failed_claims, unsupported_claims)


def _verify_spectral_claim(
    where: str,
    cl: StructuredClaim,
    live_objs: dict[str, SceneObject],
    computed_models: dict[str, dict[str, object]],
    issues: list[str],
    verified_claims: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> None:
    m_data = computed_models.get(cl.model_id or "") if cl.model_id else None
    if m_data is None:
        inferred_mid = next((live_objs[oid].model_id for oid in cl.object_ids if live_objs[oid].model_id in computed_models), None)
        m_data = computed_models.get(inferred_mid) if inferred_mid else None
    if m_data is None:
        msg = f"{where} claim {cl.kind}: requires a valid LinkedMathModelSpec model_id (signal_spectral_pipeline)."
        issues.append(msg); unsupported_claims.append(msg)
    elif cl.kind == "fourier_winding_centroid":
        fake_1d = [oid for oid in cl.object_ids if live_objs[oid].kind == "function_plot"]
        if fake_1d:
            msg = f"{where} claim fourier_winding_centroid: rejects 1D Cartesian function_plot {fake_1d}; must bind genuine 2D complex winding curve."
            issues.append(msg); failed_claims.append(msg)
        else:
            exp_c = list(m_data.get("centroid_point") or [0.0, 0.0])  # type: ignore[arg-type]
            pts_objs = [live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind in ("point", "vector")]
            mismatch = False
            for po in pts_objs:
                got = po.end_coords if po.kind == "vector" else po.coords
                if got and (abs(got[0] - exp_c[0]) > max(cl.tolerance, 2e-2) or abs(got[1] - exp_c[1]) > max(cl.tolerance, 2e-2)):
                    mismatch = True
            if mismatch:
                msg = f"{where} claim fourier_winding_centroid: visual centroid differs from trapezoidal integral C(w)={exp_c}."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: fourier_winding_centroid(C={exp_c})")
    elif cl.kind == "spectral_derivation_consistency":
        spec_objs = [live_objs[oid] for oid in cl.object_ids if live_objs[oid].kind == "data_series" and live_objs[oid].points_list]
        exp_peak = list(m_data.get("spectrum_peak") or [0.0, 0.0])  # type: ignore[arg-type]
        if not spec_objs:
            msg = f"{where} claim spectral_derivation_consistency: requires materialized spectrum data_series object."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            peak_got = max(spec_objs[0].points_list, key=lambda p: p[1])
            if abs(peak_got[1] - exp_peak[1]) > max(cl.tolerance, 5e-2):
                msg = f"{where} claim spectral_derivation_consistency: curve peak {peak_got} != derived {exp_peak}."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: spectral_derivation_consistency(peak={exp_peak})")
    elif cl.kind == "signal_filtering_equivalence":
        meas = dict(m_data.get("measurements") or {})  # type: ignore[arg-type]
        e_raw = float(meas.get("energy_time_raw", 0.0))
        e_filt = float(meas.get("energy_time_filtered", 0.0))
        if e_raw <= 0 or abs(e_raw - e_filt) < max(1e-4, 0.01 * e_raw):
            msg = f"{where} claim signal_filtering_equivalence: filtered signal did not measurably alter spectral energy (raw={e_raw}, filt={e_filt})."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: signal_filtering_equivalence(e_raw={e_raw:.2f}, e_filt={e_filt:.2f})")
    elif cl.kind == "parseval_energy_conservation":
        meas = dict(m_data.get("measurements") or {})  # type: ignore[arg-type]
        rel_err = float(meas.get("parseval_rel_error", 1.0))
        if rel_err > max(cl.tolerance, 5e-3):
            msg = f"{where} claim parseval_energy_conservation: relative error {rel_err:.6f} exceeds tolerance."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: parseval_energy_conservation(rel_err={rel_err:.2e})")


def _verify_dynamical_claim(
    where: str,
    plan: VideoPlanV3,
    sc: SceneV3,
    cl: StructuredClaim,
    live_objs: dict[str, SceneObject],
    computed_models: dict[str, dict[str, object]],
    issues: list[str],
    verified_claims: list[str],
    failed_claims: list[str],
    unsupported_claims: list[str],
) -> None:
    m_spec = next((ms for ms in (getattr(plan, "math_models", []) or []) if ms.model_id == cl.model_id), None)
    m_data = computed_models.get(cl.model_id or "") if cl.model_id else None
    if m_data is None:
        inferred_mid = next((live_objs[oid].model_id for oid in cl.object_ids if oid in live_objs and live_objs[oid].model_id in computed_models), None)
        m_data = computed_models.get(inferred_mid) if inferred_mid else None
        if m_spec is None and inferred_mid:
            m_spec = next((ms for ms in (getattr(plan, "math_models", []) or []) if ms.model_id == inferred_mid), None)
    if m_data is None:
        msg = f"{where} claim {cl.kind}: requires a valid LinkedMathModelSpec model_id."
        issues.append(msg); unsupported_claims.append(msg)
    elif cl.kind in ("simulation_trajectory_bounds", "state_bounds"):
        pts_l = list(m_data.get("phase_orbit") or m_data.get("time_series_x") or [])
        if len(pts_l) < 4 or not all_coords_finite(pts_l):
            msg = f"{where} claim {cl.kind}: simulation has empty or nonfinite states."
            issues.append(msg); failed_claims.append(msg)
        else:
            s_vars_m = list(m_data.get("state_vars") or [])
            states_m = list(m_data.get("states") or [])
            derived_m = dict(m_data.get("derived") or {})
            if cl.state_var and cl.state_var in derived_m and derived_m[cl.state_var]:
                series = [float(v) for v in derived_m[cl.state_var]]
            else:
                col_idx = s_vars_m.index(cl.state_var) if (cl.state_var and cl.state_var in s_vars_m) else 0
                series = [float(st[col_idx]) for st in states_m if len(st) > col_idx] if states_m else [float(p[min(1, len(p) - 1)]) for p in pts_l]
            lo_b = cl.lower_bound if cl.lower_bound is not None else (cl.a_bound if cl.kind == "state_bounds" else None)
            hi_b = cl.upper_bound if cl.upper_bound is not None else (cl.b_bound if cl.kind == "state_bounds" else None)
            mn_v, mx_v = min(series), max(series)
            span_v = max(abs(st[i] - states_m[0][i]) for st in states_m for i in range(len(st))) if states_m else (mx_v - mn_v)
            if cl.kind == "state_bounds" and lo_b is None and hi_b is None:
                msg = f"{where} claim state_bounds: requires explicit lower_bound/upper_bound or a_bound/b_bound."
                issues.append(msg); unsupported_claims.append(msg)
            elif lo_b is not None and mn_v < float(lo_b) - cl.tolerance:
                msg = f"{where} claim {cl.kind}: min({cl.state_var or 'state'})={mn_v:.4f} violates lower bound {lo_b}."
                issues.append(msg); failed_claims.append(msg)
            elif hi_b is not None and mx_v > float(hi_b) + cl.tolerance:
                msg = f"{where} claim {cl.kind}: max({cl.state_var or 'state'})={mx_v:.4f} violates upper bound {hi_b}."
                issues.append(msg); failed_claims.append(msg)
            elif cl.expected_value is not None and mx_v > float(cl.expected_value) + cl.tolerance:
                msg = f"{where} claim {cl.kind}: max={mx_v:.4f} exceeds asserted expected_value={cl.expected_value}."
                issues.append(msg); failed_claims.append(msg)
            elif span_v <= 1e-6 and "equilibrium" not in f"{cl.statement} {sc.narration}".lower():
                msg = f"{where} claim {cl.kind}: simulation collapsed to constant state {states_m[0] if states_m else pts_l[0]}."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: {cl.kind}(n={len(series)}, range=[{mn_v:.3f}, {mx_v:.3f}])")
    elif cl.kind == "positivity":
        states_m = list(m_data.get("states") or [])
        s_vars_m = list(m_data.get("state_vars") or [])
        if not states_m:
            msg = f"{where} claim positivity: simulation has no state trajectory."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            cols = [s_vars_m.index(cl.state_var)] if (cl.state_var and cl.state_var in s_vars_m) else list(range(len(states_m[0])))
            min_val = min(float(st[ci]) for st in states_m for ci in cols)
            if min_val <= 0.0:
                msg = f"{where} claim positivity: state dropped to {min_val:.5f} <= 0 (positivity violated)."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: positivity(min={min_val:.4f} > 0)")
    elif cl.kind == "conservation_law":
        inv_expr = (cl.expr or "").strip()
        derived_m = dict(m_data.get("derived") or {})
        inv_seq: list[float] = []
        if inv_expr and inv_expr in derived_m:
            inv_seq = [float(v) for v in derived_m[inv_expr]]
        elif inv_expr:
            from studio.ai.simulation import evaluate_derived_observables, SimulationResult

            sim_tmp = SimulationResult(solver="verify", state_vars=list(m_data.get("state_vars") or ["x", "y"]), t_axis=list(m_data.get("t_axis") or []), states=list(m_data.get("states") or []))
            try:
                inv_seq = evaluate_derived_observables(sim_tmp, {"inv": inv_expr}, params=(m_spec.params if m_spec else None))["inv"]
            except Exception as exc:
                msg = f"{where} claim conservation_law: failed evaluating {inv_expr!r}: {exc}"
                issues.append(msg); failed_claims.append(msg)
                return
        elif "conserved_invariant" in derived_m:
            inv_seq = [float(v) for v in derived_m["conserved_invariant"]]
        elif "total_energy" in derived_m:
            inv_seq = [float(v) for v in derived_m["total_energy"]]
        if len(inv_seq) < 2:
            msg = f"{where} claim conservation_law: requires expr or model derived conserved observable."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            ref_v = inv_seq[0]
            rel_drift = max(abs(v - ref_v) for v in inv_seq) / max(1.0, abs(ref_v))
            tol_use = max(cl.tolerance, 5e-3)
            if rel_drift > tol_use:
                msg = f"{where} claim conservation_law: quantity varied by rel_drift={rel_drift:.5f} > {tol_use}."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: conservation_law(drift={rel_drift:.2e})")
    elif cl.kind == "energy_dissipation":
        derived_m = dict(m_data.get("derived") or {})
        e_seq = list(derived_m.get("total_energy") or derived_m.get("energy") or derived_m.get("mechanical_energy") or (derived_m.get(cl.state_var) if cl.state_var else None) or [])
        if not e_seq and cl.expr:
            from studio.ai.simulation import evaluate_derived_observables, SimulationResult

            sim_tmp = SimulationResult(solver="verify", state_vars=list(m_data.get("state_vars") or ["x", "v"]), t_axis=list(m_data.get("t_axis") or []), states=list(m_data.get("states") or []))
            e_seq = evaluate_derived_observables(sim_tmp, {"E": cl.expr}, params=(m_spec.params if m_spec else None))["E"]
        if len(e_seq) < 4:
            msg = f"{where} claim energy_dissipation: requires explicit total_energy derivation and physical assumptions."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            inc_max = max(float(e_seq[i + 1]) - float(e_seq[i]) for i in range(len(e_seq) - 1))
            net_drop = float(e_seq[0]) - float(e_seq[-1])
            if inc_max > max(cl.tolerance, 1e-3) or net_drop <= 1e-4:
                msg = f"{where} claim energy_dissipation: E_init={e_seq[0]:.4f}, E_final={e_seq[-1]:.4f}, max_step_inc={inc_max:.5f} violates monotone dissipation."
                issues.append(msg); failed_claims.append(msg)
            else:
                verified_claims.append(f"{where}: energy_dissipation(drop={net_drop:.4f})")
    elif cl.kind == "periodicity":
        states_m = list(m_data.get("states") or [])
        t_ax = list(m_data.get("t_axis") or [])
        if len(states_m) < 16 or len(t_ax) != len(states_m):
            msg = f"{where} claim periodicity: insufficient simulation samples to check periodicity."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            y0 = np.asarray(states_m[0], dtype=float)
            scale_p = max(1.0, float(np.linalg.norm(y0)))
            dists = [float(np.linalg.norm(np.asarray(st, dtype=float) - y0)) / scale_p for st in states_m]
            span_orbit = max(dists)
            left_idx = next((i for i, d in enumerate(dists) if d > 0.12), None)
            ret_idx = next((i for i in range((left_idx or 0) + 4, len(dists)) if dists[i] <= max(cl.tolerance * 20.0, 0.05)), None) if left_idx is not None else None
            if span_orbit <= 0.05 or ret_idx is None:
                post_dists = dists[left_idx + 4:] if left_idx is not None else dists
                msg = f"{where} claim periodicity: trajectory does not complete a near-periodic return (max_disp={span_orbit:.4f}, min_post_dist={min(post_dists or [1.0]):.4f})."
                issues.append(msg); failed_claims.append(msg)
            else:
                est_period = float(t_ax[ret_idx]) - float(t_ax[0])
                if cl.expected_value is not None and abs(est_period - float(cl.expected_value)) > max(cl.tolerance, 0.15 * float(cl.expected_value)):
                    msg = f"{where} claim periodicity: observed period {est_period:.3f} != expected {cl.expected_value}."
                    issues.append(msg); failed_claims.append(msg)
                else:
                    verified_claims.append(f"{where}: periodicity(T~={est_period:.2f})")
    elif cl.kind == "numerical_accuracy":
        meas = dict(m_data.get("measurements") or {})
        max_err = float(meas.get("max_error_est", 0.0))
        rtol_m = float(meas.get("rtol", 1e-4))
        if max_err > max(cl.tolerance, rtol_m * 10.0):
            msg = f"{where} claim numerical_accuracy: max_error_est={max_err:.2e} exceeds tolerance."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: numerical_accuracy(solver={meas.get('solver_algorithm', meas.get('solver'))}, err={max_err:.2e})")
    elif cl.kind == "parameter_validity":
        p_dict = dict(m_spec.params or {}) if m_spec else {}
        bad_p = [f"{k}={v}" for k, v in p_dict.items() if (not math.isfinite(float(v)) or float(v) < 0.0)]
        if m_spec and m_spec.mass is not None and float(m_spec.mass) <= 0.0:
            bad_p.append(f"mass={m_spec.mass}")
        if m_spec and m_spec.natural_freq is not None and float(m_spec.natural_freq) <= 0.0:
            bad_p.append(f"natural_freq={m_spec.natural_freq}")
        if bad_p:
            msg = f"{where} claim parameter_validity: invalid physical parameter(s) {bad_p}."
            issues.append(msg); failed_claims.append(msg)
        elif not (p_dict or (m_spec and (m_spec.mass is not None or m_spec.natural_freq is not None))):
            msg = f"{where} claim parameter_validity: requires explicit declared model parameters."
            issues.append(msg); unsupported_claims.append(msg)
        else:
            verified_claims.append(f"{where}: parameter_validity({list(p_dict.keys())})")
    elif cl.kind == "physical_units":
        declared_u = dict(cl.units or {}) or dict(m_data.get("units") or {})
        if not declared_u or not all(str(v).strip() for v in declared_u.values()):
            msg = f"{where} claim physical_units: requires explicit non-empty variable unit declarations."
            issues.append(msg); unsupported_claims.append(msg)
        elif m_spec and m_spec.kind == "signal_spectral_pipeline" and m_spec.angular_units == "hz" and "rad/s" in str(declared_u.get("freq", "")).lower():
            msg = f"{where} claim physical_units: model angular_units='hz' conflicts with declared unit {declared_u}."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: physical_units({declared_u})")
    elif cl.kind == "frequency_response_peak":
        meas = dict(m_data.get("measurements") or {})
        has_pk = bool(meas.get("has_nonzero_resonance_peak", False))
        has_sing = bool(meas.get("has_singularity", False))
        zeta_v = float(meas.get("damping_ratio", 0.0))
        w_res = float(meas.get("resonance_freq", 0.0))
        low_st = f"{cl.statement} {sc.narration}".lower()
        claims_nonzero_pk = bool(re.search(r"\bnonzero\s+resonance\s+peak\b|\balways\s+has\s+a\s+resonance\s+peak\b", low_st))
        if zeta_v >= (1.0 / math.sqrt(2.0)) - 1e-4 and (w_res > 1e-3 or claims_nonzero_pk):
            msg = f"{where} claim frequency_response_peak: zeta={zeta_v:.3f} >= 1/sqrt(2) cannot yield a nonzero resonance peak."
            issues.append(msg); failed_claims.append(msg)
        elif has_sing and cl.expected_value is not None:
            msg = f"{where} claim frequency_response_peak: undamped resonance at w0={meas.get('singularity_freq')} is unbounded (singularity), cannot equal finite expected_value={cl.expected_value}."
            issues.append(msg); failed_claims.append(msg)
        elif cl.expected_value is not None and abs(w_res - float(cl.expected_value)) > max(cl.tolerance, 5e-2):
            msg = f"{where} claim frequency_response_peak: computed w_res={w_res:.4f} != expected {cl.expected_value}."
            issues.append(msg); failed_claims.append(msg)
        else:
            verified_claims.append(f"{where}: frequency_response_peak(zeta={zeta_v:.2f}, w_res={w_res:.2f}, has_pk={has_pk}, singularity={has_sing})")
