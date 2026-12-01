"""Tests verifying independent practice questions are exact, relevant, and unambiguous."""
from __future__ import annotations

import unittest
from fractions import Fraction

from studio.education.math_engine import (
    _distinct_randomized_choices,
    generate_practice_question,
)
from studio.education.safe_math import choice_key


class TestPracticeQuality(unittest.TestCase):
    def assert_valid_choices(self, question):
        self.assertEqual(len(question.choices), 4)
        self.assertEqual(len({choice_key(v) for v in question.choices}), 4)
        self.assertEqual(question.choices[question.correct_index], question.correct_answer)

    def test_seeded_capability_matrix(self):
        for kind, grade in [
            ("ratios_percentages", 7),
            ("area_perimeter", 5),
            ("exponents_powers", 8),
            ("coordinate_points", 8),
            ("statistics_mean_median", 7),
        ]:
            for difficulty in ("foundational", "standard", "challenge"):
                for seed in range(40):
                    with self.subTest(kind=kind, difficulty=difficulty, seed=seed):
                        q = generate_practice_question(kind, grade=grade, difficulty=difficulty, seed=seed)
                        self.assert_valid_choices(q)
                        if kind == "ratios_percentages":
                            self.assertTrue(all(v.endswith("%") for v in q.choices))
                        else:
                            self.assertTrue(all(choice_key(v).startswith("num:") for v in q.choices))

    def test_exact_nonterminating_and_boundary_percentages(self):
        for part, whole in ((1, 3), (1, 8), (0, 10), (10, 10), (1, 20)):
            q = generate_practice_question("ratios_percentages", grade=7, part=part, whole=whole)
            self.assert_valid_choices(q)
            self.assertTrue(all(v.endswith("%") for v in q.choices))
            self.assertEqual(Fraction(q.correct_answer[:-1]), Fraction(100*part, whole))
        q = generate_practice_question("ratios_percentages", grade=7, part=1, whole=3)
        self.assertEqual(q.correct_answer, "100/3%")

    def test_concrete_misconceptions(self):
        for kind, params, correct, mistake in [
            ("area_perimeter", {"width": 3, "height": 5}, "15", "16"),
            ("exponents_powers", {"base": 3, "exp": 4}, "81", "12"),
            ("coordinate_points", {"x1": 0, "y1": 0, "x2": 4, "y2": 2}, "1/2", "2"),
            ("statistics_mean_median", {"values": [1, 2, 9, 4, 3]}, "3", "9"),
        ]:
            with self.subTest(kind=kind):
                q = generate_practice_question(kind, grade=8, **params)
                self.assert_valid_choices(q)
                self.assertEqual(q.correct_answer, correct)
                self.assertIn(mistake, q.choices)

    def test_strict_selector_never_pads_with_unrelated_numbers(self):
        with self.assertRaises(ValueError):
            _distinct_randomized_choices("25%", ["1/4", "25%", "50%"], strict=True)
        choices, index = _distinct_randomized_choices(
            "25%", ["1/4", "25%", "50%", "75%", "10%"], seed=12, strict=True
        )
        self.assertEqual(choices[index], "25%")
        self.assertTrue(all(v.endswith("%") for v in choices))
        self.assertEqual(len({choice_key(v) for v in choices}), 4)

    def test_reproducible_order(self):
        kwargs = dict(kind="ratios_percentages", grade=7, part=1, whole=8, seed=19)
        self.assertEqual(generate_practice_question(**kwargs), generate_practice_question(**kwargs))


if __name__ == "__main__":
    unittest.main()
