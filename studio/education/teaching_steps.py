"""Exact, reusable teaching-state transitions for one-variable linear equations."""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class LinearState:
    a: Fraction
    b: Fraction
    c: Fraction
    d: Fraction
    operation: str
    instruction: str

    @property
    def solution(self) -> Fraction:
        if self.a == self.c:
            raise ValueError("Expected a uniquely solvable linear equation")
        return (self.d - self.b) / (self.a - self.c)

    @staticmethod
    def side(coef: Fraction, const: Fraction) -> str:
        if not coef:
            return str(const)
        term = "x" if coef == 1 else "-x" if coef == -1 else f"{coef}x"
        return term + (f" + {const}" if const > 0 else f" - {-const}" if const < 0 else "")

    @property
    def lhs(self) -> str:
        return self.side(self.a, self.b)

    @property
    def rhs(self) -> str:
        return self.side(self.c, self.d)


def linear_states(a: int, b: int, c: int, d: int) -> list[LinearState]:
    """Each operation is applied to both sides and verified exactly.

    Supports negative/zero constants, negative coefficients, fractional roots,
    and already simplified equations. No text expression evaluation.
    """
    a, b, c, d = map(Fraction, (a,b,c,d))
    original = LinearState(a,b,c,d,"Starting equation","Start with both sides equal.")
    solution = original.solution
    states = [original]
    if c:
        op = f"Subtract {c}x" if c > 0 else f"Add {-c}x"
        states.append(LinearState(a-c,b,Fraction(0),d,op,op + " on both sides."))
        a, c = a-c, Fraction(0)
    if b:
        op = f"Subtract {b}" if b > 0 else f"Add {-b}"
        states.append(LinearState(a,Fraction(0),c,d-b,op,op + " on both sides."))
        d,b = d-b,Fraction(0)
    if a != 1:
        states.append(LinearState(Fraction(1),Fraction(0),Fraction(0),d/a,
                                  f"Divide by {a}",f"Divide both sides by {a}."))
    if any(state.solution != solution for state in states):
        raise ValueError("Equation transformation changed the exact solution")
    final = states[-1]
    if (final.a,final.b,final.c,final.d) != (1,0,0,solution):
        raise ValueError("Derivation does not isolate x")
    return states
