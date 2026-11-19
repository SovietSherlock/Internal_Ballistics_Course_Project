"""Проверки смешанной DE-оптимизации обратной задачи."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from inverse_optimizer import (
    InverseJob,
    InverseSearchConfig,
    _decode_vector,
    _score_point,
    run_inverse_optimization,
)
from inverse_problem import MixturePoint


def synthetic_point(alpha: float, W_pm: float, feasible: bool = True) -> MixturePoint:
    """Сформировать дешёвую точку для тестирования оптимизатора."""
    return MixturePoint(
        component_names=("A", "B"),
        fractions=(alpha, 1.0 - alpha),
        masses_kg=(alpha, 1.0 - alpha),
        metrics={
            "p_max_plus20_mpa": 200.0,
            "p_muzzle_plus50_mpa": 50.0,
            "l_m_plus20_m": 3.0,
            "eta_e_plus20": 0.3,
            "W_pm_plus20_m3": W_pm,
        },
        margins={
            "pressure_mpa": 150.0,
            "muzzle_pressure_hot_mpa": 50.0,
            "length_m": 4.62,
            "burn_position": 0.3,
        },
        constraint_flags={
            "target_plus20": feasible,
            "target_plus50": feasible,
            "pressure": feasible,
            "muzzle_pressure_hot": feasible,
            "length": feasible,
            "burn_position": feasible,
        },
        feasible=feasible,
        status="feasible" if feasible else "infeasible",
    )


class InverseOptimizerTests(unittest.TestCase):
    """Проверки диапазонов, штрафа и воспроизводимости DE."""

    def test_config_contains_reassigned_ranges(self) -> None:
        config = InverseSearchConfig()
        self.assertEqual(config.delta_values[0], 200.0)
        self.assertEqual(config.delta_values[-1], 850.0)
        self.assertEqual(len(config.delta_values), 14)
        self.assertEqual(config.charge_ratio_values[0], 0.15)
        self.assertEqual(config.charge_ratio_values[-1], 0.50)
        self.assertEqual(len(config.charge_ratio_values), 8)
        config.validate()

    def test_discrete_vector_decoding_and_alpha_rounding(self) -> None:
        config = InverseSearchConfig()
        self.assertEqual(_decode_vector((0.1, 0.2, 0.123), config), (200.0, 0.15, 0.124))
        self.assertEqual(_decode_vector((99.0, 99.0, 2.0), config), (850.0, 0.5, 1.0))

    def test_feasible_solution_beats_infeasible_solution(self) -> None:
        feasible_score, feasible_violation = _score_point(synthetic_point(0.5, 0.1, True))
        infeasible_score, infeasible_violation = _score_point(synthetic_point(0.5, 0.01, False))
        self.assertEqual(feasible_violation, 0.0)
        self.assertGreater(infeasible_violation, 0.0)
        self.assertLess(feasible_score, infeasible_score)

    def test_de_is_reproducible_with_fixed_seed(self) -> None:
        def fake_worker(job: InverseJob) -> MixturePoint:
            objective = (
                abs(job.delta_kg_m3 - 500.0) / 1000.0
                + abs(job.charge_ratio - 0.30)
                + abs(job.alpha - 0.4)
            )
            return synthetic_point(job.alpha, objective, True)

        config = InverseSearchConfig(workers=1, population_size=4, generations=2)
        with patch("inverse_optimizer._evaluate_inverse_job", side_effect=fake_worker):
            first = run_inverse_optimization("A", "B", config)
        with patch("inverse_optimizer._evaluate_inverse_job", side_effect=fake_worker):
            second = run_inverse_optimization("A", "B", config)
        self.assertEqual(
            (
                first.best_evaluation.delta_kg_m3,
                first.best_evaluation.charge_ratio,
                first.best_evaluation.alpha,
            ),
            (
                second.best_evaluation.delta_kg_m3,
                second.best_evaluation.charge_ratio,
                second.best_evaluation.alpha,
            ),
        )
        self.assertEqual(first.best_evaluation.score, second.best_evaluation.score)


if __name__ == "__main__":
    unittest.main()
