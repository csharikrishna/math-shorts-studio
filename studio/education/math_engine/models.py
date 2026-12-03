"""Shared K-12 worked example models and choice canonicalization helpers."""

from __future__ import annotations

import random
from typing import Any
from pydantic import BaseModel, Field

from studio.education.safe_math import choice_key, numeric_value


class WorkedExample(BaseModel):
    capability_id: str = ""
    objective_variant: str = ""
    problem: str
    knowns: list[str] = Field(default_factory=list)
    goal: str
    steps: list[str] = Field(default_factory=list)
    final_answer: str
    common_mistake: str = ""
    params: dict[str, Any] = Field(default_factory=dict)
    seed: int = 0
    verified: bool = True


class PracticeQuestion(BaseModel):
    capability_id: str = ""
    objective_variant: str = ""
    question: str
    choices: list[str] = Field(default_factory=list)
    correct_index: int = 0
    correct_answer: str
    hint: str = ""
    explanation: str
    grade: int = 5
    seed: int = 42
    params: dict[str, Any] = Field(default_factory=dict)
    verified: bool = True


def safe_numeric_from_sympy_str(expr_str: str) -> float:
    """Evaluate a bounded real arithmetic expression without string evaluation."""
    return numeric_value(expr_str)


def _canonical_choice_key(raw: str) -> str:
    """Compare exact numeric answers and unordered root sets."""
    return choice_key(raw)


def _distinct_randomized_choices(ans: str, distractors: list[str], *, seed: int = 42, strict: bool = False) -> tuple[list[str], int]:
    """Build 4 mathematically distinct answer choices and place correct_answer at a seeded index."""
    seen_keys = {_canonical_choice_key(ans)}
    cleaned_dist: list[str] = []
    for d in distractors:
        dk = _canonical_choice_key(d)
        if dk not in seen_keys and d not in cleaned_dist:
            seen_keys.add(dk)
            cleaned_dist.append(d)
        if len(cleaned_dist) == 3:
            break
    if strict and len(cleaned_dist) < 3:
        raise ValueError("Insufficient mathematically distinct topic-specific distractors")
    pad_n = 11
    while len(cleaned_dist) < 3:
        cand = str(pad_n)
        ck = _canonical_choice_key(cand)
        if ck not in seen_keys:
            seen_keys.add(ck)
            cleaned_dist.append(cand)
        pad_n += 1
    choices = [ans, *cleaned_dist[:3]]
    rng = random.Random(seed)
    rng.shuffle(choices)
    return choices, choices.index(ans)

