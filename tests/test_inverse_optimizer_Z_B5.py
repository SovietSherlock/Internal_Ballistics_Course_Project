"""Проверки отдельного оптимизатора критерия температурной независимости."""

from __future__ import annotations

import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from inverse_optimizer import InverseSearchConfig
from inverse_optimizer_Z_B5 import (
    ZB5Job,
    _evaluate_zb5_job,
    _score_zb5_point,
    ZB5_GRAPH_DELTA_TICK_KG_M3,
    ZB5_GRAPH_OMEGA_OVER_Q_TICK,
    ZB5_DELTA_MIN_KG_M3,
    ZB5_DELTA_MAX_KG_M3,
    ZB5_OMEGA_OVER_Q_MIN,
    ZB5_OMEGA_OVER_Q_MAX,
    format_zb5_summary_table,
    run_all_zb5_compositions,
    save_zb5_batch,
)
from inverse_problem import MixturePoint


def fake_zb5_point(job: ZB5Job) -> MixturePoint:
    """Дешёвая синтетическая точка с известным Z_B5=0.4."""
    fractions = job.fractions
    lengths = (6.0, 5.0, 4.0)
    z_b5 = (lengths[0] - lengths[2]) / lengths[1]
    metrics = {
        "v_mz_minus50_m_s": 700.0,
        "v_mz_plus20_m_s": 700.0,
        "v_mz_plus50_m_s": 700.0,
        "l_m_minus50_m": lengths[0],
        "l_m_plus20_m": lengths[1],
        "l_m_plus50_m": lengths[2],
        "p_m_max_minus50_mpa": 200.0,
        "p_m_max_plus20_mpa": 210.0,
        "p_m_max_plus50_mpa": 220.0,
        "p_muzzle_plus50_mpa": 50.0,
        "eta_e_plus20": 0.3,
        "Z_B5": z_b5,
        "abs_Z_B5": abs(z_b5),
        "W_pm_plus20_m3": 0.1,
        "p_max_plus20_mpa": 210.0,
    }
    return MixturePoint(
        component_names=job.component_names,
        fractions=fractions,
        masses_kg=fractions,
        metrics=metrics,
        margins={
            "pressure_mpa": 140.0,
            "muzzle_pressure_hot_mpa": 50.0,
            "length_m": 2.62,
            "burn_position": 0.3,
        },
        constraint_flags={
            "target_minus50": True,
            "target_plus20": True,
            "target_plus50": True,
            "pressure": True,
            "muzzle_pressure_hot": True,
            "length": True,
            "burn_position": True,
            "z_b5_defined": True,
        },
        feasible=True,
        status="feasible",
    )


class ZB5OptimizerTests(unittest.TestCase):
    """Проверки формулы, batch-этапов и сохранения Z_B5."""

    def test_batch_uses_corrected_zb5_formula(self) -> None:
        config = InverseSearchConfig(workers=1, population_size=4, generations=1)
        progress_events: list[str] = []
        with patch("inverse_optimizer_Z_B5._evaluate_zb5_job", side_effect=fake_zb5_point):
            result = run_all_zb5_compositions(
                ("A", "B", "C"),
                config,
                screen_top_n=3,
                fast_pair_limit=1,
                fast_triplet_limit=1,
                final_pair_limit=1,
                final_triplet_limit=1,
                progress_callback=lambda stage, current, total, details: progress_events.append(stage),
            )
        self.assertEqual(len(result.single_results), 3)
        self.assertTrue(all(result_item.powder_names for result_item in result.single_results))
        self.assertEqual(result.config.delta_values[0], 25.0)
        self.assertEqual(result.config.delta_values[-1], 325.0)
        self.assertEqual(len(result.config.delta_values), 13)
        self.assertEqual(result.config.charge_ratio_values[0], 0.25)
        self.assertEqual(result.config.charge_ratio_values[-1], 0.70)
        self.assertEqual(len(result.config.charge_ratio_values), 19)
        self.assertEqual((ZB5_DELTA_MIN_KG_M3, ZB5_DELTA_MAX_KG_M3), (25.0, 325.0))
        self.assertEqual((ZB5_OMEGA_OVER_Q_MIN, ZB5_OMEGA_OVER_Q_MAX), (0.25, 0.70))
        self.assertEqual(ZB5_GRAPH_DELTA_TICK_KG_M3, 50.0)
        self.assertEqual(ZB5_GRAPH_OMEGA_OVER_Q_TICK, 0.05)
        self.assertEqual(config.delta_values[0], 200.0)
        self.assertEqual(config.delta_values[-1], 850.0)
        self.assertEqual(config.charge_ratio_values[0], 0.075)
        self.assertEqual(config.charge_ratio_values[-1], 0.425)
        self.assertTrue(
            all(
                abs((result_item.best_evaluation.fractions or result_item.best_evaluation.point.fractions)[0] - 1.0)
                < 1e-12
                for result_item in result.single_results
            )
        )
        self.assertEqual(len(result.pair_screening_results), 3)
        self.assertEqual(len(result.triplet_screening_results), 1)
        self.assertEqual(len(result.candidate_pairs), 1)
        self.assertEqual(len(result.candidate_triplets), 1)
        self.assertEqual(
            sum(item.selection_source == "ranked" for item in result.pair_screening_results),
            1,
        )
        self.assertEqual(len(result.fast_pair_results), 1)
        self.assertEqual(len(result.fast_triplet_results), 1)
        self.assertTrue(
            {
                "zb5_single_de",
                "zb5_pair_screening",
                "zb5_fast_pairs",
                "zb5_final_pairs",
                "zb5_triplet_screening",
                "zb5_fast_triplets",
                "zb5_final_triplets",
            }.issubset(progress_events)
        )
        rows = result.final_summary_rows()
        self.assertEqual(len(rows), 3)
        self.assertTrue(all(abs(row["Z_B5"] - 0.4) < 1e-12 for row in rows))
        self.assertTrue(all(abs(row["abs_Z_B5"] - 0.4) < 1e-12 for row in rows))
        table = format_zb5_summary_table(rows)
        self.assertIn("l_m −50, м", table)
        self.assertIn("Z_B5", table)

    def test_cold_pressure_is_diagnostic_only_for_zb5(self) -> None:
        config = InverseSearchConfig(workers=1, population_size=4, generations=1)
        job = ZB5Job(
            component_names=("A", "B"),
            fractions=(0.5, 0.5),
            delta_kg_m3=500.0,
            charge_ratio=0.25,
            n_cells=4,
            cfl=0.9,
            dt_s=1e-6,
            integration_method="rk4",
            steps_max=100,
        )

        def fake_run_case(experiment, component_names, fractions, temperature_k):
            pressure = 360.0 if math.isclose(temperature_k, 223.15) else 200.0
            case = {
                "status": "success",
                "stop_reason": "v_p",
                "target_reached": True,
                "final_velocity_m_s": 700.0,
                "final_position_m": 4.0,
                "summary": {
                    "max_mean_pressure_mpa": pressure,
                    "muzzle_mean_pressure_mpa": 50.0,
                    "position_at_full_burn_projectile_m": 1.0,
                },
                "diagnostics": [],
            }
            return case, None

        with patch("inverse_optimizer_Z_B5._run_case", side_effect=fake_run_case):
            point = _evaluate_zb5_job(job)

        self.assertTrue(point.feasible)
        self.assertTrue(point.constraint_flags["pressure"])
        self.assertFalse(point.constraint_flags["pressure_minus50"])
        self.assertTrue(point.constraint_flags["pressure_plus20"])
        self.assertTrue(point.constraint_flags["pressure_plus50"])
        self.assertEqual(point.metrics["p_m_max_minus50_mpa"], 360.0)
        self.assertEqual(point.margins["pressure_minus50_mpa"], -10.0)

    def test_normal_pressure_is_a_zb5_feasibility_constraint(self) -> None:
        job = ZB5Job(
            component_names=("A", "B"),
            fractions=(0.5, 0.5),
            delta_kg_m3=200.0,
            charge_ratio=0.4,
            n_cells=4,
            cfl=0.9,
            dt_s=1e-6,
            integration_method="rk4",
            steps_max=100,
        )

        def fake_run_case(experiment, component_names, fractions, temperature_k):
            pressure = 360.0 if math.isclose(temperature_k, 293.15) else 200.0
            case = {
                "status": "success",
                "stop_reason": "v_p",
                "target_reached": True,
                "final_velocity_m_s": 700.0,
                "final_position_m": 4.0,
                "summary": {
                    "max_mean_pressure_mpa": pressure,
                    "muzzle_mean_pressure_mpa": 50.0,
                    "position_at_full_burn_projectile_m": 1.0,
                },
                "diagnostics": [],
            }
            return case, None

        with patch("inverse_optimizer_Z_B5._run_case", side_effect=fake_run_case):
            point = _evaluate_zb5_job(job)

        self.assertFalse(point.feasible)
        self.assertFalse(point.constraint_flags["pressure"])
        self.assertTrue(point.constraint_flags["pressure_minus50"])
        self.assertFalse(point.constraint_flags["pressure_plus20"])
        self.assertTrue(point.constraint_flags["pressure_plus50"])
        self.assertEqual(point.margins["pressure_mpa"], -10.0)

    def test_only_normal_mean_pressure_is_scored_for_zb5(self) -> None:
        job = ZB5Job(
            component_names=("A", "B"),
            fractions=(0.5, 0.5),
            delta_kg_m3=200.0,
            charge_ratio=0.4,
            n_cells=4,
            cfl=0.9,
            dt_s=1e-6,
            integration_method="rk4",
            steps_max=100,
        )
        point = fake_zb5_point(job)
        point.metrics["p_m_max_minus50_mpa"] = 500.0
        point.metrics["p_m_max_plus50_mpa"] = 500.0
        score, violation = _score_zb5_point(point)
        self.assertAlmostEqual(score, 0.4)
        self.assertEqual(violation, 0.0)

        point.metrics["p_m_max_plus20_mpa"] = 400.0
        _, violation = _score_zb5_point(point)
        self.assertGreater(violation, 0.0)

    def test_zb5_is_undefined_when_target_speed_is_not_reached(self) -> None:
        job = ZB5Job(
            component_names=("A", "B"),
            fractions=(0.5, 0.5),
            delta_kg_m3=500.0,
            charge_ratio=0.25,
            n_cells=4,
            cfl=0.9,
            dt_s=1e-6,
            integration_method="rk4",
            steps_max=100,
        )

        def fake_run_case(experiment, component_names, fractions, temperature_k):
            case = {
                "status": "success",
                "stop_reason": "x_p",
                "target_reached": False,
                "final_velocity_m_s": 650.0,
                "final_position_m": 7.62,
                "summary": {
                    "max_mean_pressure_mpa": 200.0,
                    "muzzle_mean_pressure_mpa": 50.0,
                    "position_at_full_burn_projectile_m": 1.0,
                },
                "diagnostics": [],
            }
            return case, None

        with patch("inverse_optimizer_Z_B5._run_case", side_effect=fake_run_case):
            point = _evaluate_zb5_job(job)

        self.assertIsNone(point.metrics["Z_B5"])
        self.assertIsNone(point.metrics["abs_Z_B5"])
        self.assertFalse(point.constraint_flags["z_b5_defined"])

    def test_zb5_save_creates_separate_summary_and_log(self) -> None:
        config = InverseSearchConfig(workers=1, population_size=4, generations=1)
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            with patch("inverse_optimizer_Z_B5._evaluate_zb5_job", side_effect=fake_zb5_point):
                result = run_all_zb5_compositions(
                    ("A", "B", "C"),
                    config,
                    screen_top_n=3,
                    fast_pair_limit=1,
                    fast_triplet_limit=1,
                    final_pair_limit=1,
                    final_triplet_limit=1,
                )
                save_zb5_batch(result, output)
            self.assertTrue((output / "Tables" / "final_summary_Z_B5.csv").is_file())
            self.assertTrue((output / "Tables" / "pair_screening_Z_B5.csv").is_file())
            self.assertTrue((output / "Tables" / "triplet_screening_Z_B5.csv").is_file())
            self.assertTrue((output / "Other" / "Z_B5_run.log").is_file())
            self.assertTrue((output / "Graphs" / "best_three_component_Z_B5_map.png").is_file())


if __name__ == "__main__":
    unittest.main()
