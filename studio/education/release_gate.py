"""Evidence-first production release gate for Math Shorts Studio.

Run: python -m studio.education.release_gate bundle.zip --commit <40-hex SHA>
This verifies the release evidence contract and artifact identity. It cannot
authenticate a human reviewer or establish video quality from a score alone.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import shutil
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from studio.education.worked_inputs import FIELDS
from studio.education.objective_variants import VARIANTS
from studio.renderers.hyperframes.semantic_timeline import verify_evidence

_SHA = re.compile(r"[0-9a-f]{40}\Z")
_SHA256 = re.compile(r"[0-9a-f]{64}\Z")
_SAMPLE = re.compile(r"[a-zA-Z0-9_-]{1,100}\Z")
MAX_JSON = 16 * 1024 * 1024
MAX_VIDEO = 512 * 1024 * 1024
MIN_JOBS = 100
MIN_RENDER_JOBS = 10
MIN_SUCCESS_RATE = .99
MIN_REVIEW = 8.5
HD_STREAM_DIMS = {"widescreen_hd": (1920, 1080), "shorts_hd": (1080, 1920)}
STREAM_PROFILES = {**{k: (*v, 60) for k, v in HD_STREAM_DIMS.items()},
                   "widescreen_fast": (1280, 720, 30), "shorts_fast": (720, 1280, 30)}
DIMENSIONS = {
    "generalization": ("input_fidelity","parameter_robustness","objective_fidelity","scope_and_composition"),
    "direction": ("instructional_sequence","mathematical_visual_reasoning","narration_and_pacing","practice_and_feedback"),
}


def _json(z: zipfile.ZipFile, name: str) -> Any:
    if z.getinfo(name).file_size > MAX_JSON:
        raise ValueError(f"Evidence too large: {name}")
    return json.loads(z.read(name))


def _hash(z: zipfile.ZipFile, name: str, limit: int = MAX_JSON) -> str:
    if z.getinfo(name).file_size > limit:
        raise ValueError(f"Artifact too large: {name}")
    digest = hashlib.sha256()
    with z.open(name) as stream:
        for block in iter(lambda: stream.read(65536), b""):
            digest.update(block)
    return digest.hexdigest()


def _number(value: Any) -> bool:
    try:
        return type(value) in (int,float) and math.isfinite(value)
    except OverflowError:
        return False


def _verify_media(z: zipfile.ZipFile, name: str, manifest: dict[str, Any]) -> None:
    """Probe the actual archived MP4, not self-reported manifest metadata."""
    from studio.provenance import probe_mp4_streams
    if z.getinfo(name).file_size > MAX_VIDEO:
        raise ValueError(f"Artifact too large: {name}")
    with tempfile.TemporaryDirectory(prefix="studio-release-") as root:
        path = Path(root) / "sample.mp4"
        with z.open(name) as source, path.open("wb") as target:
            shutil.copyfileobj(source, target, length=65536)
        actual = probe_mp4_streams(path)
    declared = manifest["stream_info"]
    width, height, fps = STREAM_PROFILES[manifest["format_name"]]
    if (actual.get("width") != width or actual.get("height") != height
            or not _number(actual.get("fps")) or abs(actual["fps"] - fps) > .1
            or not _number(actual.get("v_dur")) or actual["v_dur"] <= 0
            or not _number(actual.get("a_dur")) or actual["a_dur"] <= 0
            or abs(actual["v_dur"] - actual["a_dur"]) > .1
            or actual.get("sample_rate") != 48000 or actual.get("channels") != 2):
        raise ValueError("Archived MP4 failed live format/audio stream verification")
    for key in ("width", "height", "sample_rate", "channels"):
        if actual[key] != declared.get(key):
            raise ValueError(f"Archived MP4 contradicts manifest: {key}")


def _verify_hd_media(z: zipfile.ZipFile, name: str, manifest: dict[str, Any]) -> None:
    if manifest["format_name"] not in HD_STREAM_DIMS:
        raise ValueError("Acceptance sample requires HD media")
    _verify_media(z, name, manifest)


def review_scores(reviewers: Any, samples: set[str]) -> tuple[dict[str,float], list[str]]:
    """Require two separately identified reviews, each above both thresholds."""
    issues: list[str] = []
    scores: dict[str,list[float]] = {k:[] for k in DIMENSIONS}
    if not isinstance(reviewers,list) or len(reviewers)<2:
        return {}, ["At least two independent teaching/product reviews are required"]
    ids: set[str] = set()
    for reviewer in reviewers:
        if not isinstance(reviewer,dict):
            issues.append("Malformed reviewer"); continue
        rid=reviewer.get("reviewer_id")
        if not isinstance(rid,str) or not rid.strip() or rid in ids:
            issues.append("Reviewer identifiers must be distinct"); continue
        ids.add(rid)
        for dimension, criteria in DIMENSIONS.items():
            rows=reviewer.get(dimension)
            if not isinstance(rows,dict) or set(rows)!=set(criteria):
                issues.append(f"{rid}: incomplete {dimension} rubric"); continue
            vals=[]
            for criterion in criteria:
                record=rows[criterion]
                if not isinstance(record,dict):
                    issues.append(f"{rid}/{criterion}: missing record"); continue
                score, refs, note=record.get("score"),record.get("samples"),record.get("reason")
                if not _number(score) or not 0<=score<=10 or not isinstance(refs,list) or not refs or any(not isinstance(r,str) or r not in samples for r in refs) or not isinstance(note,str) or not note.strip():
                    issues.append(f"{rid}/{criterion}: score, sample evidence and rationale required"); continue
                vals.append(float(score))
            if len(vals)==len(criteria):
                avg=sum(vals)/len(vals)
                scores[dimension].append(avg)
                if avg<MIN_REVIEW:
                    issues.append(f"{rid}: {dimension} {avg:.2f} below {MIN_REVIEW}")
    return {k:round(min(v),3) for k,v in scores.items() if v},issues


def audit_bundle(path: Path, commit: str) -> dict[str,Any]:
    if not _SHA.fullmatch(commit):
        raise ValueError("Supply a full lowercase Git commit SHA")
    issues: list[str] = []
    samples: set[str] = set()
    verified_media: dict[str, tuple[int, dict[str, Any]]] = {}
    exact_caps: set[str] = set()
    variants: set[tuple[str,str]] = set()
    formats: set[str] = set()
    themes: set[str] = set()
    compound_count=0
    result: dict[str,Any] = {"evaluated_commit":commit}
    with zipfile.ZipFile(path) as z:
        names=z.namelist()
        if len(names)!=len(set(names)):
            return {**result,"approved":False,"issues":["Duplicate ZIP member names"]}
        for name in sorted(names):
            if not name.startswith("manifests/") or not name.endswith(".manifest.json"):
                continue
            sid=name[len("manifests/"):-len(".manifest.json")]
            if not _SAMPLE.fullmatch(sid):
                issues.append(f"Invalid sample identity: {sid}"); continue
            prefix=f"artifacts/{sid}/"
            try:
                man=_json(z,name)
                cfg=man["renderer_config"]
                if man.get("git_commit_sha")!=commit or man.get("git_dirty") is not False or man.get("working_tree_fingerprint")!="clean":
                    raise ValueError("Sample is not from the exact clean evaluated revision")
                if man.get("qa_approved") is not True or man.get("production_state")!="publication_approved":
                    raise ValueError("Sample has not passed publication QA")
                fmt_name = man.get("format_name")
                if fmt_name not in HD_STREAM_DIMS:
                    raise ValueError(f"Production acceptance requires 1080p/60fps HD format, got {fmt_name!r}")
                sinfo = man.get("stream_info") or {}
                exp_w, exp_h = HD_STREAM_DIMS[fmt_name]
                if sinfo.get("width") != exp_w or sinfo.get("height") != exp_h or float(sinfo.get("fps") or 0) < 59.9:
                    raise ValueError(f"HD stream_info mismatch for {fmt_name}: {sinfo}")
                mp4=f"videos/{sid}.mp4"
                if _hash(z,mp4,MAX_VIDEO)!=man["final_mp4_sha256"] or z.getinfo(mp4).file_size!=man["file_size_bytes"]:
                    raise ValueError("MP4 identity mismatch")
                _verify_hd_media(z, mp4, man)
                for filename,expected in (
                    ("reviewed_lesson.json",cfg["reviewed_lesson_sha256"]),
                    ("REVIEW.json",cfg["qa_evidence_sha256"]),
                    ("REVIEW.md",man["qa_report_sha256"]),
                    ("caption_ir.json",man["caption_ir_sha256"]),
                    ("semantic_schedule.json",cfg["semantic_schedule_sha256"]),
                    ("semantic_evidence.json",cfg["semantic_evidence_sha256"]),
                ):
                    if not expected or _hash(z,prefix+filename)!=expected:
                        raise ValueError(f"Evidence identity mismatch: {filename}")
                draft=_json(z,prefix+"reviewed_lesson.json")
                if draft.get("publication") is not None:
                    if _hash(z,prefix+"PUBLICATION.json") != cfg.get("publication_sha256") or _json(z,prefix+"PUBLICATION.json") != draft["publication"]:
                        raise ValueError("Publication copy differs from frozen draft")
                plan=_json(z,prefix+"plan.json")
                qa=_json(z,prefix+"REVIEW.json")
                schedule=_json(z,prefix+"semantic_schedule.json")["checkpoints"]
                evidence=_json(z,prefix+"semantic_evidence.json")
                digest=hashlib.sha256(json.dumps(plan,sort_keys=True,ensure_ascii=False,default=str).encode("utf-8")).hexdigest()
                if draft["source_commit"]!=commit or draft["source_tree"]!="clean" or draft["plan"]!=plan or draft["plan_sha256"]!=digest or man["video_plan_sha256"]!=digest:
                    raise ValueError("Frozen reviewed plan does not match evaluated revision")
                if qa.get("approved") is not True or qa.get("overall_score")!=man.get("qa_overall_score"):
                    raise ValueError("QA report contradicts manifest")
                expected={(s["scene_id"],e["target_id"],e["end_anchor_mark"]):e["expected_end_param"] for s in plan["scenes"] for e in s["events"] if e.get("end_anchor_mark")}
                actual={(cp["scene_id"],cp["object_id"],cp["mark"]):cp["expected_param"] for cp in schedule}
                if len(actual)!=len(schedule) or expected!=actual:
                    raise ValueError("Semantic schedule differs from frozen plan")
                failures=verify_evidence(schedule,evidence)
                if failures:
                    raise ValueError("Semantic capture failed: "+str(failures[0]))
                scope=qa.get("semantic_coverage",{})
                if scope.get("declared_endpoints")!=len(expected) or scope.get("verified_endpoints")!=len(expected):
                    raise ValueError("Missing or inconsistent structured semantic scope")
                modules=draft["modules"]
                if not modules:
                    raise ValueError("No reviewed module")
                local_exact=set()
                local_variants=set()
                for mod in modules:
                    ip=mod["instructional_plan"]
                    cid=ip["capability_id"]
                    if cid not in FIELDS:
                        raise ValueError("Unknown capability in sample")
                    worked=ip["worked_example"]
                    question=ip["practice_question"]
                    if worked["problem"]==question["question"]:
                        raise ValueError("Practice repeats the worked example")
                    if mod.get("worked_inputs") is not None:
                        if mod["worked_inputs"]!=worked["params"]:
                            raise ValueError("Teacher input changed")
                        local_exact.add(cid)
                    variant=mod.get("objective_variant")
                    if variant:
                        if variant not in VARIANTS.get(cid,()) or worked.get("objective_variant")!=variant or question.get("objective_variant")!=variant:
                            raise ValueError("Assessment goal changed")
                        local_variants.add((cid,variant))
                if not any(n.startswith(prefix+"frames/") and n.endswith(".png") for n in names):
                    raise ValueError("Decoded sample frames missing")
                media_hash = man["final_mp4_sha256"]
                if media_hash in verified_media:
                    raise ValueError("Duplicate video content cannot count as another acceptance sample")
                verified_media[media_hash] = (man["file_size_bytes"], sinfo)
                samples.add(sid)
                exact_caps.update(local_exact)
                variants.update(local_variants)
                formats.add(man["format_name"])
                themes.add(man["look_name"])
                compound_count+=len(modules)>1
            except (KeyError,ValueError,TypeError,AttributeError,OSError,zipfile.BadZipFile) as exc:
                issues.append(f"{sid}: {exc}")
        missing=sorted(set(FIELDS)-exact_caps)
        if missing:
            issues.append("Missing exact-input rendered capabilities: "+", ".join(missing))
        missing_variants=sorted({(c,v) for c,vs in VARIANTS.items() for v in vs}-variants)
        if missing_variants:
            issues.append("Missing rendered objective variants: "+str(missing_variants))
        if not {"widescreen_hd","shorts_hd"}<=formats or len(themes)<2 or not compound_count:
            issues.append("Require portrait, landscape, at least two themes and a compound render")
        result.update({"verified_samples":len(samples),"exact_capabilities":len(exact_caps),"objective_variants":len(variants),"compound_samples":compound_count})
        try:
            release=_json(z,"release_evidence.json")
            if release.get("evaluated_commit")!=commit:
                raise ValueError("Release evidence revision mismatch")
            if release.get("critical_defects")!=[]:
                issues.append("Critical defects must be explicitly empty")
            log_name="tests/full_suite.log"
            if _hash(z,log_name)!=release.get("full_suite_log_sha256"):
                issues.append("Raw test log hash mismatch")
            log=z.read(log_name).decode("utf-8",errors="replace")
            if not re.search(r"Ran\s+[1-9]\d*\s+tests?\b",log) or not re.search(r"(?m)^OK\s*$",log) or re.search(r"(?m)^FAILED|ResourceWarning:",log):
                issues.append("Full regression log must report tests, OK, no skipped tests or resource warnings")
            jobs=release.get("planning_jobs") if "planning_jobs" in release else release.get("jobs")
            if not isinstance(jobs,list) or len(jobs)<MIN_JOBS:
                issues.append(f"Require at least {MIN_JOBS} consecutive valid planning workload jobs")
            else:
                ids=set()
                success=0
                for job in jobs:
                    jid=job.get("job_id") if isinstance(job,dict) else None
                    if not isinstance(jid,str) or not jid or jid in ids or job.get("commit")!=commit or type(job.get("success")) is not bool or not _number(job.get("duration_s")) or job["duration_s"]<=0 or not _number(job.get("peak_rss_mb")) or job["peak_rss_mb"]<=0:
                        issues.append("Malformed, duplicate or unmeasured planning workload record"); break
                    ids.add(jid)
                    success+=job["success"]
                rate=success/len(jobs)
                result["workload_success_rate"]=rate
                if rate<MIN_SUCCESS_RATE:
                    issues.append(f"Planning workload success {rate:.2%} below {MIN_SUCCESS_RATE:.0%}")
            rjobs=release.get("render_jobs")
            if not isinstance(rjobs,list) or len(rjobs)<MIN_RENDER_JOBS:
                issues.append(f"Require at least {MIN_RENDER_JOBS} genuine MP4 rendering workload jobs")
            else:
                rids=set()
                used_media=set()
                first_attempt_success=0
                rsuccess=0
                for job in rjobs:
                    jid=job.get("job_id") if isinstance(job,dict) else None
                    mp4_h=job.get("mp4_sha256") if isinstance(job,dict) else None
                    fsize=job.get("file_size_bytes") if isinstance(job,dict) else None
                    if (
                        not isinstance(jid,str) or not jid or jid in rids or job.get("commit")!=commit
                        or type(job.get("success")) is not bool or not _number(job.get("duration_s")) or job["duration_s"]<=0
                        or not _number(job.get("peak_rss_mb")) or job["peak_rss_mb"]<=0
                        or (job.get("success") and (not isinstance(mp4_h,str) or not _SHA256.fullmatch(mp4_h)
                            or type(fsize) is not int or fsize<=0 or mp4_h in used_media
                            ))
                    ):
                        issues.append("Malformed, duplicate or unbacked rendering workload record"); break
                    rids.add(jid)
                    if job["success"]:
                        if mp4_h in verified_media:
                            if verified_media[mp4_h] != (fsize, job.get("stream_info")):
                                issues.append("Rendering workload metadata differs from verified sample")
                                break
                        else:
                            # Endurance jobs may use fast formats, but still require real
                            # media and an independently checked stream profile.
                            if not _SAMPLE.fullmatch(jid) or job.get("format_name") not in STREAM_PROFILES:
                                issues.append("Unbacked rendering workload record")
                                break
                            member = f"workload_videos/{jid}.mp4"
                            if _hash(z,member,MAX_VIDEO) != mp4_h or z.getinfo(member).file_size != fsize:
                                raise ValueError("Workload media identity mismatch")
                            _verify_media(z,member,job)
                        used_media.add(mp4_h)
                        count = job.get("attempt_count")
                        if count == 1 and type(count) is int:
                            first_attempt_success += 1
                    rsuccess+=job["success"]
                rrate=rsuccess/len(rjobs)
                result["render_workload_success_rate"]=rrate
                result["artifact_backed_render_jobs"]=len(used_media)
                result["first_attempt_successes_recorded"]=first_attempt_success
                result["sustained_100_render_target_met"]=len(rjobs)>=100 and len(used_media)>=99 and rrate>=MIN_SUCCESS_RATE
                if rrate<MIN_SUCCESS_RATE:
                    issues.append(f"Rendering workload success {rrate:.2%} below {MIN_SUCCESS_RATE:.0%}")
            ratings, review_issues=review_scores(release.get("reviewers"),samples)
            result["minimum_reviewer_scores"]=ratings
            issues.extend(review_issues)
        except (KeyError,ValueError,TypeError,AttributeError,OSError,zipfile.BadZipFile) as exc:
            issues.append(f"Release evidence: {exc}")
    return {**result,"approved":not issues,"pilot_approved":not issues,
            "production_approved":not issues and result.get("sustained_100_render_target_met",False), "issues":issues,
            "scope":"Artifact consistency and reported acceptance evidence; not a substitute for independent user testing or decoded-video review."}


def main() -> int:
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("bundle",type=Path)
    parser.add_argument("--commit",required=True)
    parser.add_argument("--require-sustained", action="store_true", help="Require 100 artifact-backed render attempts at 99% success in addition to HD acceptance.")
    args=parser.parse_args()
    try:
        report=audit_bundle(args.bundle,args.commit)
    except (ValueError,OSError,zipfile.BadZipFile) as exc:
        report={"approved":False,"issues":[str(exc)]}
    print(json.dumps(report,indent=2,ensure_ascii=False))
    return 0 if report.get("production_approved" if args.require_sustained else "approved", False) else 1


if __name__=="__main__":
    raise SystemExit(main())
