"""Typed contract shared by every advanced (engineering mathematics and AI/ML) capability.

A capability is a bounded, parameterized teaching unit:

* ``params`` declare every accepted input with explicit ranges and shapes.
* ``compute`` produces JSON-serializable evidence (the numbers the lesson will show).
* ``oracle`` re-derives the key facts by an *independent* method (closed form, SymPy,
  a different algorithm, finite differences, an invariant) and returns named checks.
* ``teach`` turns verified evidence into pedagogy: hook, intuition, a progressive
  derivation, computed visuals, a misconception and practice questions.

Nothing in a lesson is authored by an LLM except optional wording; the numbers, the
visual states and the assessment answers always come from ``compute``.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import math
from typing import Any, Literal

Domain = Literal["engineering_math", "ai_ml"]
Difficulty = Literal["introductory", "intermediate", "advanced"]
ResultKind = Literal["exact", "numerical", "sampled", "conceptual"]
ParamKind = Literal["float", "int", "choice", "bool", "vector", "int_vector", "matrix", "text"]

DOMAINS: tuple[Domain, ...] = ("engineering_math", "ai_ml")
MAX_TEXT_LEN = 400


class CapabilityInputError(ValueError):
    """Raised for inputs outside a capability's declared, supported domain."""


@dataclass(frozen=True)
class Param:
    """One declared input with explicit bounds; validation never guesses or clamps."""

    name: str
    kind: ParamKind
    description: str
    default: Any
    low: float | None = None
    high: float | None = None
    choices: tuple[str, ...] = ()
    min_len: int = 1
    max_len: int = 1
    shape: tuple[int, int] | None = None  # exact (rows, cols) for matrices; None = square 2..max_len
    unit: str = ""

    def schema(self) -> dict[str, Any]:
        out: dict[str, Any] = {"name": self.name, "kind": self.kind, "description": self.description,
                               "default": self.default}
        if self.low is not None:
            out["low"] = self.low
        if self.high is not None:
            out["high"] = self.high
        if self.choices:
            out["choices"] = list(self.choices)
        if self.kind in ("vector", "int_vector", "text"):
            out["min_len"], out["max_len"] = self.min_len, self.max_len
        if self.kind == "matrix":
            out["shape"] = list(self.shape) if self.shape else f"square, 2..{self.max_len}"
        if self.unit:
            out["unit"] = self.unit
        return out

    def _scalar(self, value: Any, label: str) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise CapabilityInputError(f"{label} must be a number")
        v = float(value)
        if not math.isfinite(v):
            raise CapabilityInputError(f"{label} must be finite")
        if self.low is not None and v < self.low or self.high is not None and v > self.high:
            raise CapabilityInputError(f"{label} must be within [{self.low}, {self.high}]")
        return v

    def coerce(self, value: Any) -> Any:
        label = self.name
        if self.kind == "float":
            return self._scalar(value, label)
        if self.kind == "int":
            if type(value) is not int:
                raise CapabilityInputError(f"{label} must be an integer")
            self._scalar(value, label)
            return value
        if self.kind == "bool":
            if type(value) is not bool:
                raise CapabilityInputError(f"{label} must be true or false")
            return value
        if self.kind == "choice":
            if value not in self.choices:
                raise CapabilityInputError(f"{label} must be one of {list(self.choices)}")
            return value
        if self.kind == "text":
            if not isinstance(value, str) or not self.min_len <= len(value.strip()) <= min(self.max_len, MAX_TEXT_LEN):
                raise CapabilityInputError(f"{label} must be text of {self.min_len} to {self.max_len} characters")
            if any(ord(c) < 32 and c not in "\n\t" for c in value):
                raise CapabilityInputError(f"{label} contains control characters")
            return value.strip()
        if self.kind in ("vector", "int_vector"):
            if not isinstance(value, list) or not self.min_len <= len(value) <= self.max_len:
                raise CapabilityInputError(f"{label} must be a list of {self.min_len} to {self.max_len} numbers")
            if self.kind == "int_vector":
                if any(type(v) is not int for v in value):
                    raise CapabilityInputError(f"{label} must contain integers")
                return [int(self._scalar(v, label)) for v in value]
            return [self._scalar(v, label) for v in value]
        if self.kind == "matrix":
            if not isinstance(value, list) or not value or not all(isinstance(r, list) for r in value):
                raise CapabilityInputError(f"{label} must be a list of rows")
            rows, cols = len(value), len(value[0])
            if any(len(r) != cols for r in value):
                raise CapabilityInputError(f"{label} rows must have equal length")
            if self.shape is not None:
                if (rows, cols) != tuple(self.shape):
                    raise CapabilityInputError(f"{label} must be {self.shape[0]}x{self.shape[1]}")
            elif rows != cols or not 2 <= rows <= self.max_len:
                raise CapabilityInputError(f"{label} must be square, 2x2 to {self.max_len}x{self.max_len}")
            return [[self._scalar(v, label) for v in r] for r in value]
        raise CapabilityInputError(f"unsupported parameter kind {self.kind}")


@dataclass(frozen=True)
class Check:
    """Outcome of one independent oracle comparison."""

    name: str
    passed: bool
    detail: str
    method: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"name": self.name, "passed": self.passed, "detail": self.detail, "method": self.method}


def close(name: str, got: float, expected: float, *, tol: float = 1e-8, method: str = "") -> Check:
    """Absolute-or-relative closeness check that fails on any non-finite value."""
    g, e = float(got), float(expected)
    ok = math.isfinite(g) and math.isfinite(e) and abs(g - e) <= tol * max(1.0, abs(e))
    return Check(name, ok, f"got {g:.10g}, expected {e:.10g} (tol {tol:g})", method)


def all_close(name: str, got: Any, expected: Any, *, tol: float = 1e-8, method: str = "") -> Check:
    import numpy as np

    g = np.asarray(got, dtype=float)
    e = np.asarray(expected, dtype=float)
    if g.shape != e.shape:
        return Check(name, False, f"shape {g.shape} != {e.shape}", method)
    if not (np.all(np.isfinite(g)) and np.all(np.isfinite(e))):
        return Check(name, False, "non-finite value", method)
    err = float(np.max(np.abs(g - e))) if g.size else 0.0
    scale = max(1.0, float(np.max(np.abs(e))) if e.size else 1.0)
    return Check(name, err <= tol * scale, f"max abs error {err:.3e} (tol {tol:g})", method)


def holds(name: str, condition: bool, detail: str, method: str = "invariant") -> Check:
    return Check(name, bool(condition), detail, method)


# --------------------------------------------------------------------------- teaching content


@dataclass(frozen=True)
class Step:
    """One progressively revealed derivation line (readable math text) plus what to say about it."""

    line: str
    say: str


@dataclass(frozen=True)
class Practice:
    """Assessment item whose answer is computed, never authored."""

    question: str
    answer: str
    explanation: str = ""


@dataclass(frozen=True)
class Teaching:
    """Pedagogical content derived from verified evidence. Visual specs live in visuals.py."""

    hook: str                       # counter-intuitive question or motivating situation
    intuition: str                  # analogy / geometric picture before formalism
    steps: tuple[Step, ...]         # progressive derivation of the method
    visuals: tuple[Any, ...]        # studio.advanced.visuals.* specs, in teaching order
    takeaway: str                   # one-sentence summary of what was shown
    misconception: tuple[str, str]  # (common wrong belief, correction)
    practice: tuple[Practice, ...] = ()
    result_lines: tuple[str, ...] = ()  # key computed facts for the summary card
    formal_note: str = ""           # extra rigor for advanced / postgraduate audiences
    application: str = ""           # where this shows up in engineering or ML practice


@dataclass(frozen=True)
class Capability:
    id: str
    domain: Domain
    category: str
    title: str
    summary: str
    objectives: tuple[str, ...]
    topics: tuple[str, ...]            # curriculum topics (exact strings from curriculum.py)
    params: tuple[Param, ...]
    examples: tuple[Mapping[str, Any], ...]  # >= 3 distinct valid parameter sets for tests
    invalid_examples: tuple[Mapping[str, Any], ...]  # >= 1 inputs that must be rejected
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    compute: Callable[[dict[str, Any]], dict[str, Any]]
    oracle: Callable[[dict[str, Any], dict[str, Any]], list[Check]]
    teach: Callable[[dict[str, Any], dict[str, Any]], Teaching]
    oracle_method: str                 # human-readable description of the independent check
    result_kind: ResultKind = "numerical"
    difficulty: Difficulty = "intermediate"
    prerequisites: tuple[str, ...] = ()
    cross_check: Callable[[dict[str, Any]], None] | None = None  # extra input constraints
    visual_family: str = "plot"
    tags: tuple[str, ...] = field(default_factory=tuple)

    def defaults(self) -> dict[str, Any]:
        return {p.name: p.default for p in self.params}

    def validate_inputs(self, raw: Mapping[str, Any] | None) -> dict[str, Any]:
        """Return fully-populated, coerced inputs; reject unknown keys and out-of-range values."""
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping) or any(not isinstance(k, str) for k in raw):
            raise CapabilityInputError("inputs must be a JSON object with string keys")
        known = {p.name for p in self.params}
        unknown = sorted(set(raw) - known)
        if unknown:
            raise CapabilityInputError(f"unknown parameter(s) for {self.id}: {unknown}; accepted: {sorted(known)}")
        out = {p.name: p.coerce(raw[p.name] if p.name in raw else p.default) for p in self.params}
        if self.cross_check is not None:
            try:
                self.cross_check(out)
            except CapabilityInputError:
                raise
            except (ValueError, ArithmeticError) as exc:
                raise CapabilityInputError(str(exc)) from exc
        return out

    def describe(self) -> dict[str, Any]:
        return {
            "id": self.id, "domain": self.domain, "category": self.category, "title": self.title,
            "summary": self.summary, "objectives": list(self.objectives), "topics": list(self.topics),
            "difficulty": self.difficulty, "prerequisites": list(self.prerequisites),
            "params": [p.schema() for p in self.params], "assumptions": list(self.assumptions),
            "limitations": list(self.limitations), "oracle_method": self.oracle_method,
            "result_kind": self.result_kind, "visual_family": self.visual_family,
            "examples": [dict(e) for e in self.examples],
        }


# Short constructors keep capability modules readable.

def p_float(name: str, default: float, low: float, high: float, description: str, unit: str = "") -> Param:
    return Param(name, "float", description, default, low=low, high=high, unit=unit)


def p_int(name: str, default: int, low: int, high: int, description: str) -> Param:
    return Param(name, "int", description, default, low=low, high=high)


def p_choice(name: str, default: str, choices: tuple[str, ...], description: str) -> Param:
    return Param(name, "choice", description, default, choices=choices)


def p_bool(name: str, default: bool, description: str) -> Param:
    return Param(name, "bool", description, default)


def p_vector(name: str, default: list[float], low: float, high: float, min_len: int, max_len: int,
             description: str) -> Param:
    return Param(name, "vector", description, default, low=low, high=high, min_len=min_len, max_len=max_len)


def p_int_vector(name: str, default: list[int], low: int, high: int, min_len: int, max_len: int,
                 description: str) -> Param:
    return Param(name, "int_vector", description, default, low=low, high=high, min_len=min_len, max_len=max_len)


def p_matrix(name: str, default: list[list[float]], low: float, high: float, description: str,
             shape: tuple[int, int] | None = None, max_size: int = 4) -> Param:
    return Param(name, "matrix", description, default, low=low, high=high, shape=shape, max_len=max_size)


def p_text(name: str, default: str, description: str, min_len: int = 1, max_len: int = 240) -> Param:
    return Param(name, "text", description, default, min_len=min_len, max_len=max_len)


def fmt(value: float, digits: int = 4) -> str:
    """Spoken/displayed number: compact, never scientific notation for ordinary magnitudes."""
    v = float(value)
    if not math.isfinite(v):
        raise ValueError("cannot display a non-finite value")
    if v == 0 or abs(v) < 10 ** (-digits - 2):
        return "0"
    if abs(v) >= 1e6 or abs(v) < 1e-4:
        return f"{v:.{max(1, digits - 1)}e}"
    s = f"{v:.{digits}g}"
    if "e" in s:
        s = f"{v:.{digits}f}".rstrip("0").rstrip(".")
    return s
