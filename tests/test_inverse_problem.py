"""Автоматические проверки анализа чувствительности смеси."""

from __future__ import annotations

import unittest
from unittest.mock import patch

from inverse_problem import (
    InversePhysicsConfig,
    MixturePoint,
    MixtureSensitivityExperiment,
    SensitivityInputError,
    build_mixture_input,
    calculate_relative_effects,
    determine_thresholds,
    evaluate_composition,
    estimate_max_effective_components,
    generate_alpha_grid,
    generate_composition_grid,
    variant17_sensitivity_experiment,
)
from direct_problem import run_direct_problem


def make_point(
    alpha: float,
    *,
    pressure: float = 100.0,
    pressure_passed: bool = True,
    feasible: bool = True,
) -> MixturePoint:
    """Создать компактную синтетическую точку для проверки threshold-алгоритма."""
    flags = {
        "target_plus20": True,
        "target_plus50": True,
        "pressure": pressure_passed,
        "muzzle_pressure_hot": True,
        "length": True,
        "burn_position": True,
    }
    return MixturePoint(
        component_names=("probe", "base"),
        fractions=(alpha, 1.0 - alpha),
        masses_kg=(alpha * 8.712, (1.0 - alpha) * 8.712),
        metrics={
            "p_max_plus20_mpa": pressure,
            "p_muzzle_plus50_mpa": 50.0,
            "l_m_plus20_m": 3.0,
            "eta_e_plus20": 0.3,
            "W_pm_plus20_m3": 0.05,
        },
        margins={
            "pressure_mpa": 350.0 - pressure,
            "muzzle_pressure_hot_mpa": 50.0,
            "length_m": 4.62,
            "burn_position": 0.3,
        },
        constraint_flags=flags,
        feasible=feasible,
        status="feasible" if feasible else "infeasible",
    )


class InverseProblemTests(unittest.TestCase):
    """Проверки формализации состава и устойчивого определения порогов."""

    def test_alpha_grid_contains_required_engineering_points(self) -> None:
        grid = generate_alpha_grid()
        self.assertEqual(grid[:7], (0.0, 0.001, 0.002, 0.005, 0.01, 0.02, 0.05))
        self.assertEqual(grid[-1], 1.0)
        self.assertEqual(len(grid), len(set(grid)))

    def test_composition_grid_has_unit_sum(self) -> None:
        compositions = generate_composition_grid(3, 0.5)
        self.assertEqual(len(compositions), 6)
        self.assertTrue(all(len(row) == 3 for row in compositions))
        self.assertTrue(all(abs(sum(row) - 1.0) < 1e-12 for row in compositions))
        self.assertTrue(all(value >= 0 for row in compositions for value in row))

    def test_fixed_delta_ratio_temperature_and_charge_are_preserved(self) -> None:
        experiment = variant17_sensitivity_experiment()
        data = build_mixture_input(experiment, ("17/7", "22/1 тр"), (0.25, 0.75), 293.15)
        self.assertAlmostEqual(sum(powder.omega for powder in data.powders), experiment.total_charge_kg)
        self.assertAlmostEqual(data.W_0, experiment.total_charge_kg / experiment.delta_kg_m3)
        self.assertEqual(data.T_0, experiment.normal_temperature_k)
        self.assertEqual(data.meta_lagrange, {"n_cells": 300, "CFL": 0.9})
        self.assertEqual(data.meta_termo, {"dt": 1e-6, "method": "rk4"})
        self.assertEqual(experiment.fixed_parameters["Delta"], 800.0)
        self.assertEqual(experiment.fixed_parameters["omega/q"], 0.20)

    def test_engineering_physics_is_passed_to_inverse_input(self) -> None:
        experiment = variant17_sensitivity_experiment()
        data = build_mixture_input(experiment, ("17/7", "22/1 тр"), (0.25, 0.75), 293.15)

        self.assertEqual(data.windage["p_0a"], 101325.0)
        self.assertTrue(data.windage["shock_wave"])
        self.assertEqual(data.windage["k_air"], 1.4)
        self.assertEqual(data.windage["c_0a"], 340.0)
        self.assertTrue(data.heat["enabled"])
        self.assertTrue(data.heat["heat_barrel"])
        self.assertEqual(data.heat["lambda_g"], 0.2218)

    def test_engineering_physics_profile_is_explicit(self) -> None:
        self.assertTrue(InversePhysicsConfig.engineering().is_engineering)
        self.assertFalse(InversePhysicsConfig.legacy_validation().is_engineering)

    def test_legacy_physics_mode_remains_available(self) -> None:
        experiment = MixtureSensitivityExperiment(physics=InversePhysicsConfig.legacy_validation())
        data = build_mixture_input(experiment, ("17/7", "22/1 тр"), (0.25, 0.75), 293.15)

        self.assertEqual(data.windage["p_0a"], 0.0)
        self.assertFalse(data.windage["shock_wave"])
        self.assertFalse(data.heat["enabled"])
        self.assertFalse(data.heat["heat_barrel"])

    def test_physics_signature_and_metadata_are_explicit(self) -> None:
        legacy = InversePhysicsConfig.legacy_validation()
        engineering = InversePhysicsConfig.engineering()

        self.assertNotEqual(legacy.signature(), engineering.signature())
        self.assertEqual(engineering.to_dict()["windage"]["p_0a"], 101325.0)
        self.assertEqual(engineering.to_dict()["heat"]["lambda_b"], 40.0)
        self.assertIn("heat_F_0=auto:4*W_0/d", engineering.log_lines())

    def test_three_component_input_preserves_all_masses(self) -> None:
        experiment = variant17_sensitivity_experiment()
        data = build_mixture_input(
            experiment,
            ("17/7", "22/1 тр", "11/7"),
            (0.2, 0.3, 0.5),
            experiment.hot_temperature_k,
        )
        self.assertEqual(len(data.powders), 3)
        self.assertAlmostEqual(sum(powder.omega for powder in data.powders), experiment.total_charge_kg)

    def test_mixture_direct_calculation_is_repeatable(self) -> None:
        experiment = variant17_sensitivity_experiment()
        data = build_mixture_input(experiment, ("17/7", "22/1 тр"), (0.2, 0.8), 293.15)
        first = run_direct_problem(data)
        second = run_direct_problem(data)
        self.assertTrue(first.is_success)
        self.assertTrue(second.is_success)
        self.assertEqual(first.stop_reason, second.stop_reason)
        self.assertAlmostEqual(
            first.summary["final_velocity_m_s"], second.summary["final_velocity_m_s"], places=12
        )
        self.assertAlmostEqual(
            first.summary["max_mean_pressure_mpa"], second.summary["max_mean_pressure_mpa"], places=12
        )

    def test_mixture_point_contains_normal_and_hot_summary_metrics(self) -> None:
        experiment = variant17_sensitivity_experiment()
        point = evaluate_composition(experiment, ("17/7", "22/1 тр"), (0.2, 0.8))
        expected_keys = {
            "v_mz_minus50_m_s",
            "v_mz_plus20_m_s",
            "v_mz_plus50_m_s",
            "l_m_minus50_m",
            "l_m_plus20_m",
            "l_m_plus50_m",
            "p_m_max_minus50_mpa",
            "p_m_max_plus20_mpa",
            "p_m_max_plus50_mpa",
            "eta_e_plus20",
        }
        self.assertTrue(expected_keys.issubset(point.metrics))
        row = point.to_row()
        self.assertTrue(expected_keys.issubset(row))
        self.assertEqual(
            row["p_m_max_plus20_mpa"],
            row["p_max_plus20_mpa"],
        )

    def test_cold_pressure_is_diagnostic_only(self) -> None:
        experiment = variant17_sensitivity_experiment()

        def fake_run_case(experiment, component_names, fractions, temperature_k):
            pressure = 360.0 if temperature_k == experiment.cold_temperature_k else 200.0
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

        with patch("inverse_problem._run_case", side_effect=fake_run_case):
            point = evaluate_composition(experiment, ("A", "B"), (0.5, 0.5))

        self.assertTrue(point.feasible)
        self.assertTrue(point.constraint_flags["pressure"])
        self.assertFalse(point.constraint_flags["pressure_minus50"])
        self.assertTrue(point.constraint_flags["pressure_plus20"])
        self.assertTrue(point.constraint_flags["pressure_plus50"])
        self.assertEqual(point.metrics["p_m_max_minus50_mpa"], 360.0)
        self.assertEqual(point.margins["pressure_minus50_mpa"], -10.0)
        self.assertEqual(point.margins["pressure_mpa"], 150.0)

    def test_normal_pressure_is_a_feasibility_constraint(self) -> None:
        experiment = variant17_sensitivity_experiment()

        def fake_run_case(experiment, component_names, fractions, temperature_k):
            pressure = 360.0 if temperature_k == experiment.normal_temperature_k else 200.0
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

        with patch("inverse_problem._run_case", side_effect=fake_run_case):
            point = evaluate_composition(experiment, ("A", "B"), (0.5, 0.5))

        self.assertFalse(point.feasible)
        self.assertFalse(point.constraint_flags["pressure"])
        self.assertTrue(point.constraint_flags["pressure_minus50"])
        self.assertFalse(point.constraint_flags["pressure_plus20"])
        self.assertTrue(point.constraint_flags["pressure_plus50"])

    def test_invalid_fraction_sum_is_rejected(self) -> None:
        experiment = variant17_sensitivity_experiment()
        with self.assertRaises(SensitivityInputError):
            build_mixture_input(experiment, ("17/7", "22/1 тр"), (0.2, 0.2), 293.15)

    def test_threshold_requires_two_following_points(self) -> None:
        experiment = variant17_sensitivity_experiment(alpha_grid=(0.0, 0.1, 0.2, 0.3, 0.4))
        points = [make_point(0.0, pressure=100.0)]
        points.extend(make_point(alpha, pressure=120.0) for alpha in (0.1, 0.2, 0.3, 0.4))
        thresholds = determine_thresholds(points, experiment, "probe")
        pressure = next(row for row in thresholds if row["metric"] == "p_max_plus20_mpa")
        self.assertEqual(pressure["alpha_min"], 0.1)
        self.assertTrue(pressure["confirmed"])
        self.assertEqual(pressure["confirmation_points"], 3)
        self.assertEqual(pressure["direction"], "increase")
        self.assertAlmostEqual(pressure["absolute_threshold"], 17.5)

    def test_threshold_reports_absence_of_significant_influence(self) -> None:
        experiment = variant17_sensitivity_experiment(alpha_grid=(0.0, 0.1, 0.2, 0.3, 0.4))
        points = [make_point(alpha, pressure=100.0) for alpha in experiment.alpha_grid]
        thresholds = determine_thresholds(points, experiment, "probe")
        pressure = next(row for row in thresholds if row["metric"] == "p_max_plus20_mpa")
        self.assertIsNone(pressure["alpha_min"])
        self.assertFalse(pressure["confirmed"])
        self.assertEqual(pressure["reason"], "not_found")

    def test_relative_effects_are_available_for_every_grid_point(self) -> None:
        experiment = variant17_sensitivity_experiment(alpha_grid=(0.0, 0.1, 0.2))
        points = [make_point(0.0, pressure=100.0), make_point(0.1, pressure=120.0), make_point(0.2, pressure=130.0)]
        effects = calculate_relative_effects(points, experiment)
        self.assertEqual([row["alpha"] for row in effects], [0.0, 0.1, 0.2])
        self.assertAlmostEqual(effects[0]["R_p_max_plus20_mpa"], 0.0)
        self.assertAlmostEqual(effects[1]["R_p_max_plus20_mpa"], 20.0 / 350.0)

    def test_component_count_estimate_groups_metrics_by_component(self) -> None:
        estimate = estimate_max_effective_components(
            [
                {"component": "A", "confirmed": True, "alpha_min": 0.2},
                {"component": "A", "confirmed": True, "alpha_min": 0.3},
                {"component": "B", "confirmed": True, "alpha_min": 0.4},
            ]
        )
        self.assertEqual(estimate["alpha_min"], 0.2)
        self.assertEqual(estimate["individual_threshold_max_components"], 2)
        self.assertEqual(estimate["component_thresholds"], {"A": 0.2, "B": 0.4})

    def test_constraint_crossing_is_significant_even_below_five_percent(self) -> None:
        experiment = variant17_sensitivity_experiment(alpha_grid=(0.0, 0.1, 0.2, 0.3, 0.4))
        points = [make_point(0.0, pressure=340.0)]
        points.extend(
            make_point(alpha, pressure=351.0, pressure_passed=False, feasible=False)
            for alpha in (0.1, 0.2, 0.3, 0.4)
        )
        thresholds = determine_thresholds(points, experiment, "probe")
        pressure = next(row for row in thresholds if row["metric"] == "p_max_plus20_mpa")
        self.assertEqual(pressure["alpha_min"], 0.1)
        self.assertEqual(pressure["reason"], "confirmed_by_two_following_points")


if __name__ == "__main__":
    unittest.main()
