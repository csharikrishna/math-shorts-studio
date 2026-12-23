"""Autonomous CreativeBrief, ScriptIR, and per-chapter VideoPlanV3 planning."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import re
import threading
from typing import Any, Callable

from studio.ai.director import GeminiDirector, MAX_REPAIRS, V3_STYLE_GUIDE, slugify
from studio.ai.knowledge import AudienceLevel, ChapterSpec, ContinuityState, LongFormPlan
from studio.ai.scene_schema import VideoPlanV3
from studio.ai.validate_scene import validate_scene_plan
from studio.ai.world_model import materialize_constructions
from studio.creative.dialogue import clean_spoken_text, format_dialogue_instructions
from studio.creative.director import CreativeDirector
from studio.creative.script_ir import (
    NarrationBeatIR,
    ScriptIR,
    approve_script_ir,
    commit_script_revision,
    export_script_md,
    lock_script_to_plan,
    validate_script_ir,
)
from studio.longform_engine.common import KOKORO_EFFECTIVE_WPS, _LongFormOutline, _allocate_chapter_budgets, _atomic_write_json
from studio.paths import build_dir
from studio.registry import capabilities_prompt_summary
from studio.storage.cache import JobStore


def _load_or_generate_brief(
    topic: str,
    *,
    lf_dir: Path,
    logs_dir: Path,
    req_sig: str,
    audience: AudienceLevel,
    narration_mode: str,
    model: str | None,
    provider_name: str,
    free_only: bool,
) -> Any:
    """Load cached CreativeBrief or generate one upfront and export STORYLINES.md."""
    from studio.creative.models import CreativeBrief, export_storylines_md

    brief_cache = logs_dir / f"brief_{req_sig}.json"
    if brief_cache.exists():
        brief = CreativeBrief.model_validate_json(brief_cache.read_text(encoding="utf-8"))
    else:
        cdir = CreativeDirector(model=model, provider_name=provider_name, free_only=free_only)
        brief = cdir.generate_brief(topic, audience=audience, narration_mode=narration_mode)  # type: ignore[arg-type]
        brief_cache.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    (lf_dir / "STORYLINES.md").write_text(export_storylines_md(brief), encoding="utf-8")
    return brief


def _load_or_generate_outline(
    topic: str,
    brief: Any,
    director: GeminiDirector,
    *,
    logs_dir: Path,
    req_sig: str,
    target_duration_s: float,
    audience: AudienceLevel,
    narration_mode: str,
    n_chapters: int,
    gen_log: list[dict[str, object]],
) -> tuple[_LongFormOutline, LongFormPlan]:
    """Load cached outline or generate a structured LongFormPlan outline with chapter budgets."""
    outline_prompt = (
        f"Create a structured LongFormPlan for an educational documentary on: {topic}\n"
        f"Audience: {audience}. Narration mode: {narration_mode}.\n"
        f"Selected Strategy: {brief.selected_strategy}. Central Question: {brief.concept.central_question}.\n"
        f"Key Misconceptions to Address: {'; '.join(brief.concept.common_misconceptions)}\n"
        f"Target total duration: {target_duration_s:.0f}s across EXACTLY {n_chapters} substantive chapters "
        f"(assign realistic `target_duration_s` per chapter summing to ~{target_duration_s:.0f}s based on conceptual depth, NOT equal chunks).\n"
        "Include:\n"
        "- central_question & narrative_arc & selected_strategy explaining WHY the topic matters\n"
        "- knowledge_tree with prerequisite-ordered nodes and verifiable claims\n"
        "- chapters covering intuition -> construction -> formal mechanism -> edge cases/regimes -> applications -> synthesis\n"
        "- chapter_bridges for EACH chapter detailing prev_chapter_summary, established_definitions, introduced_variables, unresolved_questions, and next_transition\n"
        "- continuity with shared defined_variables, introduced_terms, and color_map."
    )
    outline_cache = logs_dir / "outline_cached.json"
    sig_file = logs_dir / "outline_sig.txt"
    if outline_cache.exists() and sig_file.exists() and sig_file.read_text(encoding="utf-8").strip() == req_sig:
        outline = _LongFormOutline.model_validate_json(outline_cache.read_text(encoding="utf-8"))
        gen_log.append({"stage": "outline_cache_hit"})
    else:
        outline, resp = director.provider.generate_structured(outline_prompt, _LongFormOutline, temperature=0.4)
        outline_cache.write_text(outline.model_dump_json(indent=2), encoding="utf-8")
        sig_file.write_text(req_sig, encoding="utf-8")
        gen_log.append({"stage": "outline", "model": resp.model, "latency_s": resp.latency_s, "tokens": [resp.prompt_tokens, resp.completion_tokens]})
    chapter_budgets = _allocate_chapter_budgets(outline.chapters, target_duration_s)
    for ch_obj, b_s in zip(outline.chapters, chapter_budgets):
        ch_obj.target_duration_s = b_s

    lf_plan = LongFormPlan(
        topic=outline.topic,
        audience=outline.audience,
        knowledge_tree=outline.knowledge_tree,
        chapters=outline.chapters,
        continuity=ContinuityState(
            defined_variables={v.symbol: v.meaning for v in outline.defined_variables},
            introduced_terms=outline.introduced_terms,
            color_map={c.role: c.color for c in outline.color_map},
        ),
    )
    (logs_dir / "longform_plan_raw.json").write_text(lf_plan.model_dump_json(indent=2), encoding="utf-8")
    _atomic_write_json(logs_dir / "narrative_bridges.json", outline.model_dump())
    return outline, lf_plan


def _normalize_script_beats(beats: list[NarrationBeatIR], parse_script_fn: Callable[[str], Any]) -> list[NarrationBeatIR]:
    """Deterministically split overly long beats at sentence boundaries and enforce unique beat_ids."""
    normalized_beats: list[NarrationBeatIR] = []
    used_beat_keys: set[str] = set()
    for b in beats:
        plain_w = parse_script_fn(b.spoken_text)[0].split()
        if len(plain_w) > 46:
            parts_s = [s.strip() for s in re.split(r"(?<=[.!?])\s+", b.spoken_text.strip()) if s.strip()]
            if len(parts_s) >= 2:
                mid = max(1, len(parts_s) // 2)
                chunks_s = [" ".join(parts_s[:mid]), " ".join(parts_s[mid:])]
            else:
                raw_toks = b.spoken_text.split()
                mid = max(1, len(raw_toks) // 2)
                chunks_s = [" ".join(raw_toks[:mid]), " ".join(raw_toks[mid:])]
            for ci, ch_txt in enumerate(chunks_s):
                sc_id = b.scene_id if ci == 0 else f"{b.scene_id}_p{ci + 1}"
                while f"{b.chapter_id}__{sc_id}" in used_beat_keys:
                    sc_id = f"{sc_id}x"
                used_beat_keys.add(f"{b.chapter_id}__{sc_id}")
                c_marks = re.findall(r"<bookmark\s+mark=['\"]([^'\"]+)['\"]\s*/>", ch_txt)
                normalized_beats.append(
                    b.model_copy(
                        deep=True,
                        update={
                            "scene_id": sc_id,
                            "beat_id": f"{b.chapter_id}__{sc_id}",
                            "spoken_text": ch_txt,
                            "anchor_marks": c_marks,
                        },
                    )
                )
            continue
        sc_id = b.scene_id
        while f"{b.chapter_id}__{sc_id}" in used_beat_keys:
            sc_id = f"{sc_id}_2"
        used_beat_keys.add(f"{b.chapter_id}__{sc_id}")
        if sc_id != b.scene_id:
            b = b.model_copy(deep=True, update={"scene_id": sc_id, "beat_id": f"{b.chapter_id}__{sc_id}"})
        normalized_beats.append(b)
    return normalized_beats


def _build_or_load_approved_script(
    topic: str,
    brief: Any,
    outline: _LongFormOutline,
    lf_plan: LongFormPlan,
    *,
    logs_dir: Path,
    req_sig: str,
    target_duration_s: float,
    per_ch_s: float,
    audience: AudienceLevel,
    narration_mode: str,
    model: str | None,
    provider_name: str,
    free_only: bool,
    bridge_map: dict[str, Any],
    node_map: dict[str, Any],
    gen_log: list[dict[str, object]],
) -> ScriptIR:
    """Load cached approved ScriptIR or draft, review, repair, normalize, and lock it."""
    from studio.audio.tts import parse_script

    script_cache_file = logs_dir / f"script_{req_sig}_approved.json"
    if script_cache_file.exists():
        cand_doc = ScriptIR.model_validate_json(script_cache_file.read_text(encoding="utf-8"))
        cand_cids = {b.chapter_id or (b.beat_id.split("__", 1)[0] if "__" in b.beat_id else "") for b in cand_doc.beats}
        if all(c.chapter_id in cand_cids for c in lf_plan.chapters) and len(cand_doc.beats) >= len(lf_plan.chapters) * 2:
            gen_log.append({"stage": "script_ir_cache_hit", "beats": len(cand_doc.beats)})
            return cand_doc

    cdir = CreativeDirector(model=model, provider_name=provider_name, free_only=free_only)
    ch_beat_lists: list[list[NarrationBeatIR]] = [None] * len(lf_plan.chapters)  # type: ignore[list-item]
    log_lock = threading.Lock()

    def _draft_ch_script(idx: int, ch: ChapterSpec) -> tuple[int, list[NarrationBeatIR]]:
        ch_target_s = float(ch.target_duration_s or per_ch_s)
        ch_min_words = max(32, int(ch_target_s * 1.55))
        ch_max_words = max(ch_min_words + 16, int(ch_target_s * 1.92))
        prev_fallback = (
            f"Previous Chapter ({lf_plan.chapters[idx - 2].title}): {lf_plan.chapters[idx - 2].summary}"
            if idx >= 2
            else "Opening of documentary: pose the concrete central puzzle before introducing formulas."
        )
        node_ctx = "; ".join(f"{node_map[nid].title}: {[c.statement for c in node_map[nid].claims]}" for nid in ch.node_ids if nid in node_map)
        bridge = bridge_map.get(ch.chapter_id)
        bridge_ctx = (
            f"Previous Summary: {bridge.prev_chapter_summary or prev_fallback}\n"
            f"Established Definitions: {bridge.established_definitions}\n"
            f"Unresolved Question Entering Chapter: {bridge.unresolved_questions}\n"
            f"Next Chapter Transition: {bridge.next_transition}\n"
            if bridge
            else f"Previous Summary: {prev_fallback}\n"
        )
        n_beats = max(2, min(7, round(ch_target_s / 15.0)))
        s_prompt = (
            f"Authoritative Script-First Beat Sequence (NO rendering code) for Chapter {idx}/{len(lf_plan.chapters)}:\n"
            f"TOPIC: {topic}\nCENTRAL QUESTION: {brief.concept.central_question or outline.central_question}\n"
            f"STRATEGY: {brief.selected_strategy} | MODE: {narration_mode} | AUDIENCE: {audience}\n"
            f"CHAPTER: {ch.chapter_id} — {ch.title}\nSUMMARY: {ch.summary}\n{bridge_ctx}"
            f"KNOWLEDGE NODES: {node_ctx}\nVARIABLES: {json.dumps(lf_plan.continuity.defined_variables)}\n"
            f"TARGET: {n_beats} beats totaling {ch_min_words}-{ch_max_words} spoken words (~{ch_target_s:.0f}s).\n"
            "RULES:\n"
            f"- Use beat_id='{ch.chapter_id}__s1'..'s{n_beats}' and scene_id='scene_1'..'scene_{n_beats}'.\n"
            "- Pure speakable English (NO LaTeX macros, NO underscore identifiers like x_dot; write 'x dot').\n"
            "- Concrete example before formulas; define symbols when first introduced (`symbols_introduced`).\n"
            "- Connect naturally from previous beat without cliches or repeated opening stems.\n"
            "- Populate visual_intent, educational_purpose, mathematical_claims, and anchor_marks cleanly."
        )
        ch_ir, s_resp = cdir.provider.generate_structured(s_prompt, ScriptIR, temperature=0.4)
        with log_lock:
            gen_log.append({"stage": f"script_{ch.chapter_id}", "model": s_resp.model, "latency_s": s_resp.latency_s})
        seen_sids: set[str] = set()
        for bi, b in enumerate(ch_ir.beats, 1):
            b.chapter_id = ch.chapter_id
            cand_sid = (b.scene_id or f"scene_{bi}").strip()
            if cand_sid in seen_sids:
                cand_sid = f"scene_{bi}"
            seen_sids.add(cand_sid)
            b.scene_id = cand_sid
            b.beat_id = f"{ch.chapter_id}__{b.scene_id}"
            b.spoken_text = clean_spoken_text(b.spoken_text)
            b.estimated_duration_s = round(max(2.5, len(parse_script(b.spoken_text)[0].split()) / KOKORO_EFFECTIVE_WPS + 0.35), 2)
        rep = cdir.review_script(ch_ir, use_llm=False)
        if not rep.approved:
            ch_ir = cdir.repair_script(ch_ir, rep, target_duration_s=ch_target_s)
            seen_sids.clear()
            for bi, b in enumerate(ch_ir.beats, 1):
                b.chapter_id = ch.chapter_id
                cand_sid = (b.scene_id or f"scene_{bi}").strip()
                if cand_sid in seen_sids:
                    cand_sid = f"scene_{bi}"
                seen_sids.add(cand_sid)
                b.scene_id = cand_sid
                b.beat_id = f"{ch.chapter_id}__{b.scene_id}"
                b.spoken_text = clean_spoken_text(b.spoken_text)
        return idx, ch_ir.beats

    script_workers = max(1, min(len(lf_plan.chapters), int(os.environ.get("STUDIO_LLM_WORKERS", "1"))))
    with ThreadPoolExecutor(max_workers=script_workers) as pool:
        sfuts = [pool.submit(_draft_ch_script, idx, ch) for idx, ch in enumerate(lf_plan.chapters, 1)]
        for fut in as_completed(sfuts):
            s_idx, s_beats = fut.result()
            ch_beat_lists[s_idx - 1] = s_beats

    all_beats = [b for bl in ch_beat_lists if bl for b in bl]
    est_script_s = sum(len(parse_script(b.spoken_text)[0].split()) for b in all_beats) / KOKORO_EFFECTIVE_WPS + len(lf_plan.chapters) * 1.2
    extra_idx = 1
    while est_script_s < target_duration_s * 0.90 and extra_idx <= 4:
        ext_id = f"ext_{extra_idx}"
        ext_ch = ChapterSpec(
            chapter_id=ext_id,
            title=f"Deep Dive {extra_idx}: Case Studies & Edge Regimes in {topic}",
            summary=f"Apply core mechanism to edge cases, trade-offs, and contrasting regimes in {topic}.",
            node_ids=[],
            target_duration_s=min(90.0, max(45.0, target_duration_s - est_script_s)),
        )
        lf_plan.chapters.append(ext_ch)
        _, ext_beats = _draft_ch_script(len(lf_plan.chapters), ext_ch)
        all_beats.extend(ext_beats)
        est_script_s += sum(len(parse_script(b.spoken_text)[0].split()) for b in ext_beats) / KOKORO_EFFECTIVE_WPS + 1.2
        extra_idx += 1

    valid_modes = ("single_educator", "conversational_explainer", "socratic", "discussion", "documentary", "technical_instructor")
    doc_script = ScriptIR(
        topic=lf_plan.topic,
        title=lf_plan.topic,
        audience=audience,
        narration_mode=narration_mode if narration_mode in valid_modes else "documentary",  # type: ignore[arg-type]
        strategy=brief.selected_strategy,
        central_question=brief.concept.central_question,
        concept_analysis=brief.concept,
        beats=all_beats,
    )
    commit_script_revision(doc_script, stage="initial", notes="Assembled chapter-ordered ScriptIR before visual scene planning", approve=False)
    rep_global = cdir.review_script(doc_script, use_llm=True)
    pre_s_issues = validate_script_ir(doc_script)
    gen_log.append({"stage": "editorial_review_global", "approved": rep_global.approved, "summary": rep_global.summary, "schema_issues": pre_s_issues})
    if (not rep_global.approved) or pre_s_issues:
        if pre_s_issues:
            from studio.creative.director import EditorialIssue

            existing_issues = list(getattr(rep_global, "issues", []) or [])
            for si_msg in pre_s_issues:
                existing_issues.append(EditorialIssue(beat_id="global", category="clarity", detail=str(si_msg)))
            rep_global.issues = existing_issues
        doc_script = cdir.repair_script(doc_script, rep_global, target_duration_s=target_duration_s)
        for b in doc_script.beats:
            if not b.chapter_id:
                b.chapter_id = b.beat_id.split("__", 1)[0] if "__" in b.beat_id else "ch_1"
            b.beat_id = f"{b.chapter_id}__{b.scene_id}"
            b.spoken_text = clean_spoken_text(b.spoken_text)

    doc_script.beats = _normalize_script_beats(doc_script.beats, parse_script)
    if doc_script.locked:
        commit_script_revision(
            doc_script,
            stage="editorial_repair",
            notes="Normalized beat boundaries and unique beat_ids prior to final approval",
            approve=False,
        )
    approve_script_ir(doc_script, notes="Global ScriptIR approved and permanently locked prior to scene compilation")
    script_cache_file.write_text(doc_script.model_dump_json(indent=2), encoding="utf-8")
    return doc_script


def _build_chapter_compile_prompt(
    topic: str,
    idx: int,
    total_chapters: int,
    ch: ChapterSpec,
    node_ctx: str,
    defined_variables: dict[str, str],
    ch_beats: list[NarrationBeatIR],
) -> str:
    """Build the structured VideoPlanV3 compilation prompt for a single approved chapter script."""
    from studio.ai.visual_intelligence import build_visual_intelligence_brief

    _vi_decs, _vi_txt = build_visual_intelligence_brief(ch_beats)
    locked_spec_lines = "\n".join(
        f"- scene_id='{b.scene_id}' | speaker='{b.speaker}' | visual_intent='{b.visual_intent}' | claims={b.mathematical_claims} | spoken_text={json.dumps(b.spoken_text)}"
        + (f" | contract={b.demo_contract.model_dump(exclude_none=True)}" if getattr(b, "demo_contract", None) is not None else "")
        for b in ch_beats
    )
    return (
        f"Compile an exact VideoPlanV3 VISUAL PLAN bound 1-to-1 to the APPROVED ScriptIR beats below.\n"
        f"Overall Topic: {topic}\nChapter {idx}/{total_chapters}: {ch.title}\n"
        f"Summary: {ch.summary}\nKnowledge context: {node_ctx}\n"
        f"Shared Continuity Variables: {json.dumps(defined_variables)}\n"
        "APPROVED BEATS (preserve exact `scene_id`, `speaker`, and `narration` verbatim; add deterministic simulations/constructions, visual objects, meaningful state-changing motion events, and verified StructuredClaim objects):\n"
        f"VISUAL INTELLIGENCE BEAT DECISIONS:\n{_vi_txt}\n"
        "CLAIM, SIMULATION & MOTION RULES:\n"
        "- NEVER leave an axes empty or containing only 1-2 tiny isolated points without curves/vector_field/trajectories/mechanical_body! Start trajectories AWAY from exact equilibria so orbits visibly evolve!\n"
        "- For `dynamical_simulation` models, ALWAYS supply explicit non-empty `state_vars`, matching `rhs_exprs`, and matching `initial_state` (plus `units` and `derived_exprs` for invariants/energies). Choose `x_label`, `y_label`, and `legend_items` cleanly.\n"
        "- For multiple simultaneous plots/panels in one scene, give each `axes`/`table`/`bar_chart`/`mechanical_body` distinct `panel_slot` (`left`/`right` in 16:9, `top`/`bottom` in 9:16), or use `dual_time_series`, `physical_system_with_displacement`, `physical_system_with_phase_space`, `vector_field_with_trajectory`, `state_with_conserved_chart`.\n"
        "- NEVER trace an unlinked static `point` — always bind moving points to `model_id` (`model_output='centroid_point'|'time_point'|'spectrum_peak'|'body_point'`)!\n"
        "- NEVER use cryptic placeholder annotations like `?` — write concise, informative labels (`Prey x(t)`, `Center Equil.`, etc.).\n"
        "- NEVER rely only on static fade/create across dynamic explanation beats: whenever narration describes motion, oscillation, decay, phase portraits, trajectories, convergence, or resonance, declare shared `math_models` (`dynamical_simulation`, `frequency_response`, `signal_spectral_pipeline`, etc.) + reusable components (`mechanical_body` with `spring`/`damper`/`spring_damper`/`rod`, `vector_field`, `data_series`, `vector`, live `bar_chart` `energy_bars`, `annotation` readout) driven by `op='animate_param'` or `'trace'`!\n"
        "- Use `frequency_response` for driven steady-state gain & verify damping threshold: nonzero resonance peak ONLY occurs when damping_ratio < 1/sqrt(2) (~0.707) at w_res = w0*sqrt(1 - 2*zeta^2) (distinct from free damped frequency w_d = w0*sqrt(1 - zeta^2)); ALWAYS leave expected_value=null on frequency_response_peak unless citing an exact verified number, and declare a second model_id when comparing another damping_ratio!\n"
        "- NEVER attach polygon claims (`nonzero_area`, `square`, `right_triangle`, `area_conservation`) to `axes`, `parametric_curve`, `function_plot`, `point`, or `vector`.\n"
        "- NEVER emit `stationary_point` without BOTH `expr` and `x_val`; for ODE fixed points use `ode_equilibrium` with `dx_expr` and `dy_expr`.\n"
        "- ALL expression strings (`expr`, `expected_expr`, `dx_expr`, `dy_expr`) MUST evaluate cleanly using numeric constants and ONLY `x` (or `t` / `x, y` in ODEs); NEVER write symbolic Greek constants like `omega`, `gamma`, `zeta`, `k`, `m`, `A` inside `expr` (put numeric parameters inside `math_models[].params` or plug in concrete numbers).\n"
        "- Every `claim_ledger[].exact_narration_span` MUST copy an exact plain-English substring from `scene.narration` (without `<bookmark>` tags).\n"
        "- Populate `simulation_trajectory_bounds`, `frequency_response_peak`, `ode_equilibrium`, `fourier_winding_centroid`, `spectral_derivation_consistency`, `signal_filtering_equivalence`, `parseval_energy_conservation`, `function_equivalence`, `point_on_function`, `derivative_equality`, `definite_integral_value`, or `coefficient_correctness` cleanly.\n"
        f"{locked_spec_lines}"
    )


def _build_repair_fix_prompt(ch_plan: VideoPlanV3, issues: list[str]) -> str:
    """Build a targeted VideoPlanV3 repair prompt augmented with observed simulation ranges."""
    sim_hints: list[str] = []
    if any(k in msg for msg in issues for k in ("simulation_trajectory_bounds", "state_bounds", "positivity")):
        from studio.ai.simulation import simulate_model as _sim_hint_fn

        for _mm in ch_plan.math_models:
            if _mm.kind in ("dynamical_simulation", "ode_system", "pendulum", "lotka_volterra", "harmonic_oscillator"):
                try:
                    _sr = _sim_hint_fn(_mm)
                    _spans = [f"{sv} in [{min(vals):.3f}, {max(vals):.3f}]" for sv, vals in _sr.series.items() if vals]
                    if _spans:
                        sim_hints.append(f"- Model '{_mm.model_id}' actual simulated ranges: {', '.join(_spans)}")
                except Exception:
                    pass
    sim_hint_block = (
        "\nOBSERVED SIMULATION RANGES (use these exact simulated extrema instead of guessing narrow bounds or positivity on sign-changing states):\n"
        + "\n".join(sim_hints)
        + "\n"
        if sim_hints
        else ""
    )
    return (
        "Fix EVERY listed VideoPlanV3 validation issue strictly WITHOUT altering scene_id or spoken narration:\n- "
        + "\n- ".join(issues)
        + sim_hint_block
        + "\nRULES WHEN FIXING:\n"
        "- Never attach polygon claims (`nonzero_area`, `square`, `right_triangle`, `area_conservation`) to non-polygons or equations; for energy dissipation use `energy_dissipation` ONLY on models with positive damping and explicit `derived_exprs={'total_energy': '...'}` or explicit `mass`+`stiffness` (if the model is undamped/conservative, use `conservation_law` instead!); for positive states use `positivity`; and NEVER assert `positivity` on oscillatory/rotational states (like pendulum angles or velocities) that cross zero — use `simulation_trajectory_bounds` with `lower_bound`/`upper_bound` covering the true simulated extrema.\n"
        "- For `ode_equilibrium`, `(x_val, expected_value)` MUST be a true fixed point where BOTH `dx_expr == 0` and `dy_expr == 0` (e.g. `(0, 0)` or nontrivial interior root); for oscillating/non-equilibrium states, use `simulation_trajectory_bounds` instead.\n"
        "- Never redeclare a persistent object ID from an earlier scene without a preceding `remove`, and never animate an object before its `create` event.\n"
        "- For `markov_stochastic_invariant`, reference a `matrix` or `bar_chart` in `object_ids` whose entries verify row sums = 1.0 and invariant stationary distribution.\n"
        "- For `frequency_response_peak`, set `expected_value=null` (let engine verify exact `w_res = w0*sqrt(1 - 2*zeta^2)` from model) or declare a separate `frequency_response` `model_id` for a different damping_ratio.\n"
        "- For `polynomial_degree` or `coefficient_correctness`, ALWAYS set a scalar polynomial string `expr` in `x` (e.g. `x**2 + x + 1`), or replace with `simulation_trajectory_bounds` / `frequency_response_peak` / `ode_equilibrium`.\n"
        "- For dynamic motion gaps, add real state-changing animation events (`animate_param` on `mechanical_body`/model-linked object with `param_range`, `trace`/`draw` on curves, `move`/`transform`/`morph` on geometry) and NEVER rely only on `create`/`reveal`.\n"
        "- Ensure every narrative mathematical claim has a matching verified StructuredClaim or ConstructionOp.\n"
        f"\nCurrent JSON:\n{ch_plan.model_dump_json(exclude_none=True)}"
    )


def create_longform_plan(
    topic: str,
    *,
    target_duration_s: float = 300.0,
    audience: AudienceLevel = "general",
    narration_mode: str = "documentary",
    model: str | None = None,
    provider_name: str = "gemini",
    free_only: bool = True,
    on_progress: Callable[[str], None] | None = None,
) -> tuple[LongFormPlan, list[VideoPlanV3]]:
    """Autonomously generate CreativeBrief/ScriptIR -> GlobalNarrativePlan -> ChapterBridges -> validated chapters."""
    slug = slugify(topic)
    lf_dir = build_dir() / f"longform_{slug}"
    logs_dir = lf_dir / "logs"
    logs_dir.mkdir(parents=True, exist_ok=True)
    gen_log: list[dict[str, object]] = []

    director = GeminiDirector(model=model, provider_name=provider_name, free_only=free_only)
    n_chapters = max(5, min(10, round(target_duration_s / 82.0))) if target_duration_s >= 300.0 else max(3, min(8, round(target_duration_s / 36.0)))
    per_ch_s = target_duration_s / n_chapters

    registry_caps = capabilities_prompt_summary(backend="manimgx", aspect="16:9", compact=True)
    dlg_rules = format_dialogue_instructions(narration_mode)  # type: ignore[arg-type]
    ch_system = f"{V3_STYLE_GUIDE}\n\n{dlg_rules}\n\n{registry_caps}"

    req_sig = JobStore.content_hash(
        {"topic": topic, "dur": target_duration_s, "aud": audience, "mode": narration_mode, "n": n_chapters, "v": "v41"}
    )
    brief = _load_or_generate_brief(
        topic,
        lf_dir=lf_dir,
        logs_dir=logs_dir,
        req_sig=req_sig,
        audience=audience,
        narration_mode=narration_mode,
        model=model,
        provider_name=provider_name,
        free_only=free_only,
    )
    if on_progress:
        on_progress(f"planning global narrative arc, knowledge tree & {n_chapters} chapters (~{target_duration_s:.0f}s target)...")

    outline, lf_plan = _load_or_generate_outline(
        topic,
        brief,
        director,
        logs_dir=logs_dir,
        req_sig=req_sig,
        target_duration_s=target_duration_s,
        audience=audience,
        narration_mode=narration_mode,
        n_chapters=n_chapters,
        gen_log=gen_log,
    )
    bridge_map = {b.chapter_id: b for b in outline.chapter_bridges}
    node_map = {n.node_id: n for n in lf_plan.knowledge_tree.nodes}

    doc_script = _build_or_load_approved_script(
        topic,
        brief,
        outline,
        lf_plan,
        logs_dir=logs_dir,
        req_sig=req_sig,
        target_duration_s=target_duration_s,
        per_ch_s=per_ch_s,
        audience=audience,
        narration_mode=narration_mode,
        model=model,
        provider_name=provider_name,
        free_only=free_only,
        bridge_map=bridge_map,
        node_map=node_map,
        gen_log=gen_log,
    )
    (lf_dir / "SCRIPT.md").write_text(export_script_md(doc_script), encoding="utf-8")
    _atomic_write_json(lf_dir / "script_ir_approved.json", doc_script.model_dump())

    beats_by_chapter: dict[str, list[NarrationBeatIR]] = {}
    for b in doc_script.beats:
        cid = b.chapter_id or (b.beat_id.split("__", 1)[0] if "__" in b.beat_id else "")
        beats_by_chapter.setdefault(cid, []).append(b)

    log_lock = threading.Lock()
    ordered_plans: list[VideoPlanV3 | None] = [None] * len(lf_plan.chapters)

    def _compile_chapter_from_script(idx: int, ch: ChapterSpec) -> tuple[int, VideoPlanV3]:
        from studio.ai.validate_scene import verify_scene_plan_detailed as _v3_det
        from studio.repair import repair_plan_scenes, repair_scene_deterministically

        ch_beats = beats_by_chapter.get(ch.chapter_id, [])
        ch_script = ScriptIR(
            topic=doc_script.topic,
            title=ch.title,
            audience=doc_script.audience,
            narration_mode=doc_script.narration_mode,
            strategy=doc_script.strategy,
            central_question=doc_script.central_question,
            concept_analysis=doc_script.concept_analysis,
            beats=[b.model_copy(deep=True) for b in ch_beats],
            revisions=list(doc_script.revisions),
            approved_revision=doc_script.approved_revision,
            locked=doc_script.locked,
        )
        ch_target_s = float(ch.target_duration_s or per_ch_s)
        ch_cache_file = logs_dir / f"ch_{req_sig}_{ch.chapter_id}_valid.json"
        if ch_cache_file.exists():
            cached_cp = VideoPlanV3.model_validate_json(ch_cache_file.read_text(encoding="utf-8"))
            cached_det = _v3_det(cached_cp, require_claims=True)
            cached_cov = cached_det.get("verification_coverage", {}) if isinstance(cached_det, dict) else {}
            if not cached_det.get("issues") and int(cached_cov.get("unsupported", 0)) == 0 and (not ch_beats or len(cached_cp.scenes) >= len(ch_beats)):
                try:
                    if ch_beats:
                        lock_script_to_plan(cached_cp, ch_script, stage="approved", restore_locked_spoken_text=True, strict_ids=True)
                    if on_progress:
                        on_progress(f"reusing cached chapter {idx}/{len(lf_plan.chapters)}: {ch.title}")
                    return idx, cached_cp
                except ValueError:
                    pass
        if on_progress:
            on_progress(f"compiling visuals from approved script {idx}/{len(lf_plan.chapters)}: {ch.title} (~{ch_target_s:.0f}s)")
        node_ctx = "; ".join(f"{node_map[nid].title}: {[c.statement for c in node_map[nid].claims]}" for nid in ch.node_ids if nid in node_map)
        ch_prompt = _build_chapter_compile_prompt(
            topic, idx, len(lf_plan.chapters), ch, node_ctx, lf_plan.continuity.defined_variables, ch_beats
        )
        ch_plan = None
        issues: list[str] = []
        for _attempt in range(2):
            ch_plan, ch_resp = director.provider.generate_structured(ch_prompt, VideoPlanV3, system=ch_system, temperature=0.35)
            with log_lock:
                gen_log.append({
                    "stage": f"chapter_{ch.chapter_id}",
                    "model": ch_resp.model,
                    "latency_s": round(ch_resp.latency_s, 3),
                    "prompt_tokens": ch_resp.prompt_tokens,
                    "completion_tokens": ch_resp.completion_tokens,
                })
            if ch_beats:
                lock_script_to_plan(ch_plan, ch_script, stage="approved", restore_locked_spoken_text=True, strict_ids=True)
            for r_idx in range(1, MAX_REPAIRS + 1):
                try:
                    ch_plan, _ = repair_scene_deterministically(ch_plan)
                    if ch_beats:
                        lock_script_to_plan(ch_plan, ch_script, stage="approved", restore_locked_spoken_text=True, strict_ids=True)
                except Exception:
                    pass
                det_r = _v3_det(ch_plan, require_claims=True)
                issues = list(det_r.get("issues", [])) + [str(u) for u in det_r.get("unclaimed_math_scenes", [])]
                if len(ch_plan.scenes) >= 2 and (det_r.get("dynamic_motion_gaps") or int(det_r.get("animated_scenes", 0)) < max(1, (len(ch_plan.scenes) + 1) // 2)):
                    dyn_msgs = list(det_r.get("dynamic_motion_gaps", [])) or [
                        f"Chapter has only {det_r.get('animated_scenes', 0)}/{len(ch_plan.scenes)} scenes with motion events; add real animate_param, trace, move, transform, or morph events on physical/mathematical objects."
                    ]
                    issues.extend(dyn_msgs[:3])
                if not issues:
                    break
                fix_prompt = _build_repair_fix_prompt(ch_plan, issues)
                ch_plan, _ = director.provider.generate_structured(fix_prompt, VideoPlanV3, system=ch_system, temperature=0.25)
                try:
                    ch_plan, _ = repair_scene_deterministically(ch_plan)
                except Exception:
                    pass
                if ch_beats:
                    lock_script_to_plan(ch_plan, ch_script, stage="approved", restore_locked_spoken_text=True, strict_ids=True)
                with log_lock:
                    gen_log.append({"stage": f"chapter_{ch.chapter_id}_repair_{r_idx}", "issues": issues})
            issues = validate_scene_plan(ch_plan, require_claims=True)
            if not issues:
                break

        if issues or ch_plan is None:
            _atomic_write_json(logs_dir / f"failed_{ch.chapter_id}.json", ch_plan.model_dump() if ch_plan else {})
            raise RuntimeError(f"Chapter {ch.chapter_id} failed validation after repairs: {issues}")
        mat = materialize_constructions(ch_plan)
        mat, rep_evidence = repair_plan_scenes(
            mat,
            provider=director.provider if os.environ.get("STUDIO_SCENE_LLM_REPAIR", "") == "1" else None,
            preview_verify=os.environ.get("STUDIO_SCENE_PREVIEW_REPAIR", "") == "1",
            look_name=os.environ.get("STUDIO_LOOK_DEFAULT", "light"),
            out_dir=logs_dir / f"repair_{ch.chapter_id}",
        )
        if rep_evidence:
            with log_lock:
                gen_log.append({"stage": f"chapter_{ch.chapter_id}_visual_repair", "repairs": rep_evidence})
        if ch_beats:
            lock_script_to_plan(mat, ch_script, stage="approved", restore_locked_spoken_text=True, strict_ids=True)
        post_issues = validate_scene_plan(mat, require_claims=True)
        if post_issues:
            raise RuntimeError(f"Post-script-lock validation failed in {ch.chapter_id}: {post_issues}")
        ch_cache_file.write_text(mat.model_dump_json(indent=2), encoding="utf-8")
        return idx, mat

    llm_workers = max(1, min(len(lf_plan.chapters), int(os.environ.get("STUDIO_LLM_WORKERS", "1"))))
    pool = ThreadPoolExecutor(max_workers=llm_workers)
    try:
        futs = [pool.submit(_compile_chapter_from_script, idx, ch) for idx, ch in enumerate(lf_plan.chapters, 1)]
        for fut in as_completed(futs):
            c_idx, mat = fut.result()
            ordered_plans[c_idx - 1] = mat
        pool.shutdown(wait=True)
    except Exception:
        pool.shutdown(wait=False, cancel_futures=True)
        raise

    chapter_plans: list[VideoPlanV3] = [cp for cp in ordered_plans if cp is not None]
    _atomic_write_json(logs_dir / "longform_plan_final.json", lf_plan.model_dump())
    _atomic_write_json(logs_dir / "generation_log.json", gen_log)
    return lf_plan, chapter_plans
