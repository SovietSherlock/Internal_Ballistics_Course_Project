"""Автоматические проверки прямой задачи на тестовой постановке методички."""

from __future__ import annotations

import unittest
from pathlib import Path

from direct_problem import (
    DirectProblemInput,
    PowderSpec,
    bore_area,
    compare_with_reference,
    reference_test_input,
    run_direct_problem,
)


class DirectProblemTests(unittest.TestCase):
    """Проверки контракта, результата и референсного сценария."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = reference_test_input()
        cls.result = run_direct_problem(cls.data)

    def test_variant_area_formula(self) -> None:
        expected = 0.26 * 3.141592653589793 * 0.1524**2
        self.assertAlmostEqual(bore_area(0.1524, 1.04), expected, places=15)

    def test_reference_case_keeps_methodical_physics_settings(self) -> None:
        self.assertEqual(self.data.heat, {"enabled": False, "heat_barrel": False})
        self.assertEqual(self.data.windage, {"shock_wave": False, "p_0a": 0.0})

    def test_reference_case_is_successful(self) -> None:
        self.assertTrue(self.result.is_success)
        self.assertEqual(self.result.stop_reason, "x_p")
        self.assertGreater(len(self.result.layers), 1)
        self.assertAlmostEqual(self.result.summary["final_position_m"], 5.0, places=8)
        self.assertGreater(self.result.summary["final_velocity_m_s"], 700.0)

    def test_reference_comparison_has_no_failed_rows(self) -> None:
        reference = Path("Results/Direct problem/Tables/Test/reference_test_results.csv")
        comparison = compare_with_reference(self.result, reference)
        self.assertGreaterEqual(len(comparison), 10)
        self.assertTrue(all(row["Допуск пройден"] == "Да" for row in comparison))
        self.assertEqual(comparison[0]["Характеристика"], "Дульная скорость, м/с")
        self.assertEqual(comparison[0]["Ожидаемое значение (1-D)"], "787.15")
        self.assertEqual(comparison[0]["Расчётное значение"], "787.09")

    def test_invalid_input_is_controlled(self) -> None:
        invalid = DirectProblemInput(
            q=-1.0,
            d=0.122,
            W_0=0.01092,
            powders=(PowderSpec(omega=6.3, dbname="17/7"),),
        )
        result = run_direct_problem(invalid)
        self.assertEqual(result.status, "invalid_input")
        self.assertEqual(result.stop_reason, "input_validation")
        self.assertTrue(result.diagnostics)


if __name__ == "__main__":
    unittest.main()
