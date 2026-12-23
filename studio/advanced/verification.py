"""Verification of advanced capabilities: independent oracles, determinism, tamper detection.

Status vocabulary (never upgraded by an LLM):

* ``exact``      - the oracle reproduced the result symbolically / in exact arithmetic.
* ``numerical``  - the oracle agreed within a stated tolerance by an independent method.
* ``sampled``    - seeded statistical demonstration; checks are statistical with stated bounds.
* ``conceptual`` - a scoped explanatory model (e.g. an architecture diagram); invariants checked,
                   but not a formal mathematical result.
"""

from __future__ import annotations

from functools import lru_cache
import json
import math
import re
from typing import Any

from studio.advanced.capability import Capability, Check, CapabilityInputError
from studio.io_utils import canonical_json as _canonical_json, digest as _digest
from studio.mathcore._util import jsonable

MAX_EVIDENCE_BYTES = 400_000


class VerificationError(ValueError):
    pass


def canonical_json(obj: Any) -> str:
    # Advanced evidence digests historically use ensure_ascii=True; pin it here
    # so existing evidence_sha256 hashes never drift across non-ASCII math symbols.
    return _canonical_json(obj, ensure_ascii=True)


def digest(obj: Any) -> str:
    return _digest(obj, ensure_ascii=True)


def compute_evidence(cap: Capability, inputs: dict[str, Any]) -> dict[str, Any]:
    """Validated inputs -> finite JSON evidence (raises CapabilityInputError / ValueError)."""
    raw = cap.compute(dict(inputs))
    if not isinstance(raw, dict):
        raise VerificationError(f"{cap.id}: compute must return a dict")
    ev = jsonable(raw)
    if len(canonical_json(ev)) > MAX_EVIDENCE_BYTES:
        raise VerificationError(f"{cap.id}: evidence exceeds {MAX_EVIDENCE_BYTES} bytes; reduce sampled states")
    return ev


def run_oracle(cap: Capability, inputs: dict[str, Any], evidence: dict[str, Any]) -> list[Check]:
    checks = cap.oracle(dict(inputs), evidence)
    if not checks:
        raise VerificationError(f"{cap.id}: oracle returned no checks")
    if not all(isinstance(c, Check) for c in checks):
        raise VerificationError(f"{cap.id}: oracle must return Check objects")
    return checks


def verify_run(cap: Capability, raw_inputs: dict[str, Any] | None) -> dict[str, Any]:
    """Validate inputs, compute twice (determinism), run the oracle. Never raises on failed checks."""
    inputs = cap.validate_inputs(raw_inputs)
    ev = compute_evidence(cap, inputs)
    ev2 = compute_evidence(cap, inputs)
    checks = run_oracle(cap, inputs, ev)
    deterministic = canonical_json(ev) == canonical_json(ev2)
    return {
        "capability_id": cap.id,
        "inputs": jsonable(inputs),
        "evidence": ev,
        "evidence_sha256": digest(ev),
        "checks": [c.as_dict() for c in checks],
        "deterministic": deterministic,
        "passed": deterministic and all(c.passed for c in checks),
        "result_kind": cap.result_kind,
    }


@lru_cache(maxsize=2048)
def _cached_run(cap_id: str, inputs_json: str) -> tuple[str, bool, str]:
    from studio.advanced.registry import resolve

    cap = resolve(cap_id)
    try:
        rep = verify_run(cap, json.loads(inputs_json))
    except (CapabilityInputError, ValueError, ArithmeticError) as exc:
        return "", False, f"recomputation rejected inputs: {exc}"
    failed = [c["name"] for c in rep["checks"] if not c["passed"]]
    if not rep["deterministic"]:
        return rep["evidence_sha256"], False, "computation is not deterministic"
    if failed:
        return rep["evidence_sha256"], False, f"oracle checks failed: {failed}"
    return rep["evidence_sha256"], True, f"{len(rep['checks'])} oracle checks"


def verify_evidence_claim(plan: Any, claim: Any) -> tuple[bool, str]:
    """Validator hook for ``capability_evidence`` claims.

    ``claim.statement`` is JSON ``{"example": i}`` (and optionally ``"capability_id"``)
    selecting which recorded run the scene displays (0 = the plan's primary run)."""
    prov = [p for p in (getattr(plan, "instructional_provenance", None) or []) if isinstance(p, dict)
            and p.get("kind") == "advanced_capability"]
    if len(prov) != 1:
        return False, "plan has no single advanced_capability provenance entry"
    entry = prov[0]
    try:
        stmt = json.loads(claim.statement or "{}")
        if not isinstance(stmt, dict):
            return False, "claim statement must be a JSON object"
        which = int(stmt.get("example", 0))
        runs = entry["runs"]
        if which < 0 or which >= len(runs):
            return False, "claim run index out of range"
        run = runs[which]
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return False, "claim does not reference a recorded input set"
    run_cap_id = run.get("capability_id") or entry.get("capability_id")
    if not run_cap_id:
        return False, "recorded run is missing capability_id"
    stmt_cap = stmt.get("capability_id")
    if stmt_cap is not None and str(stmt_cap) != str(run_cap_id):
        return False, f"claim binds to {stmt_cap!r} but run #{which} belongs to {run_cap_id!r}"
    sha, ok, msg = _cached_run(str(run_cap_id), canonical_json(run.get("inputs")))
    if not ok:
        return False, f"{run_cap_id}#{which}: {msg}"
    if sha != run.get("evidence_sha256"):
        return False, f"{run_cap_id}#{which}: recorded evidence does not match recomputation (tampered or stale plan)"
    return True, f"{run_cap_id}#{which}: {msg}"


# ----------------------------------------------------------------------------- narration numbers

_NUM_RE = re.compile(r"(?<![A-Za-z_])[-−]?\d+(?:\.\d+)?(?:e[-+]?\d+)?")
_SMALL_INTEGERS = set(range(0, 13))


def _flatten_numbers(obj: Any, out: list[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        if math.isfinite(obj):
            out.append(float(obj))
    elif isinstance(obj, dict):
        for v in obj.values():
            _flatten_numbers(v, out)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            _flatten_numbers(v, out)


def untraceable_numbers(texts: list[str], sources: list[Any], *, allowed_text: str = "") -> list[str]:
    """Numbers spoken or displayed that are not a rounding of any computed/input value.

    Small integers (0-12) are allowed (counts, step numbers, '2 by 2'); so are numbers that
    appear literally in ``allowed_text`` (formulas declared in the capability's derivation)."""
    values: list[float] = []
    for s in sources:
        _flatten_numbers(s, values)
    derived = set()
    for v in values:
        derived.update({v, -v, abs(v), 100 * v})  # percentages
    allowed_literals = set(_NUM_RE.findall(allowed_text))
    bad = []
    for text in texts:
        clean = re.sub(r"<bookmark[^>]*>", "", text)
        for tok in _NUM_RE.findall(clean):
            t = tok.replace("−", "-")
            if t in allowed_literals or t.lstrip("-") in allowed_literals:
                continue
            x = float(t)
            if x.is_integer() and abs(x) in _SMALL_INTEGERS:
                continue
            decimals = len(t.split(".")[1].split("e")[0]) if "." in t else 0
            tol = 0.5 * 10 ** (-decimals) * (1 + 1e-9)
            if "e" in t.lower():
                tol = abs(x) * 0.05
            sig_tol = abs(x) * 5e-4  # 4-significant-digit display of large values
            if not any(abs(abs(x) - abs(v)) <= max(tol, sig_tol) for v in derived):
                bad.append(tok)
    return bad
