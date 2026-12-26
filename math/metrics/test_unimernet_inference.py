from __future__ import annotations

import unittest

from metrics.unimernet_inference import tokenize_expression


class LatexCanonicalizationTests(unittest.TestCase):
    def assert_same(self, left: str, right: str) -> None:
        self.assertEqual(tokenize_expression(left), tokenize_expression(right))

    def test_vertical_bar_aliases(self) -> None:
        self.assert_same(r"\vert x \mid y \rvert", r"| x | y |")
        self.assert_same(r"\lVert x \rVert", r"\| x \|")

    def test_relation_and_prime_aliases(self) -> None:
        self.assert_same(r"x \leqslant y \geqslant z", r"x \leq y \geq z")
        self.assert_same("f ^ ' (x)", r"f ^ \prime (x)")

    def test_non_symbol_wrappers_are_flattened(self) -> None:
        self.assert_same(r"\mathbb{R}", "R")
        self.assert_same(r"\mathrm { F ^ 1 _ 0 }", r"F ^ 1 _ 0")
        self.assert_same(r"\mbox { T r }", "T r")
        self.assert_same(r"x \mathrm d", "x d")

    def test_known_glued_crohme_commands_are_split(self) -> None:
        self.assert_same(r"u_n\gtM", r"u_n \gt M")
        self.assert_same(r"R_g\ltq^{-1}\ltl_0", r"R_g \lt q^{-1} \lt l_0")

    def test_valid_command_with_same_prefix_is_not_split(self) -> None:
        self.assertEqual(tokenize_expression(r"x \gtrsim y"), ("x", r"\gtrsim", "y"))


if __name__ == "__main__":
    unittest.main()
