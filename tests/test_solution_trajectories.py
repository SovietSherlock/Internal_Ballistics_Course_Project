"""Проверки разбора лучших решений и характерных точек траекторий."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np

from solution_trajectories import (
    FULL_BURN_MARKERS,
    TRAJECTORY_FIGSIZE_INCHES,
    BestSolution,
    _pressure_curve_legend_kwargs,
    extract_characteristic_points,
    parse_best_solutions,
)


def _synthetic_layers() -> list[dict[str, object]]:
    """Сформировать небольшой детерминированный набор расчётных слоёв."""
    layers: list[dict[str, object]] = []
    for index in range(4):
        layers.append(
            {
                "t": index * 1e-3,
                "x": np.asarray([index * 0.5, index * 0.5]),
                "u": np.asarray([0.0, index * 250.0]),
                "p": np.asarray([100e6 + index * 10e6, 90e6 + index * 5e6]),
                "z_1": np.asarray([
                    min(1.0, index / 2.0),
                    min(1.0, index / 2.0),
                ]),
                "psi_1": np.asarray([0.0, min(1.0, index / 2.0)]),
            }
        )
    return layers


class SolutionTrajectoryTests(unittest.TestCase):
    """Проверить основные преобразования нового plot-only режима."""

    def test_parse_best_solutions_preserves_three_categories(self) -> None:
        rows = []
        for category, names, fractions in (
            ("single_component", ("A", "ДРП"), (1.0, 0.0)),
            ("two_component", ("A", "B"), (0.75, 0.25)),
            ("three_component", ("A", "B", "C"), (0.5, 0.25, 0.25)),
        ):
            row = {
                "summary_category": category,
                "Delta_kg_m3": 500.0,
                "omega_over_q": 0.2,
                "W_pm_plus20_m3": 0.1,
            }
            row.update(
                {
                    f"component_{index}": name
                    for index, name in enumerate(names, start=1)
                }
            )
            row.update(
                {
                    f"alpha_{index}": fraction
                    for index, fraction in enumerate(fractions, start=1)
                }
            )
            rows.append(row)

        solutions = parse_best_solutions({"final_summary": rows}, "W_pm")

        self.assertEqual([item.category for item in solutions], [
            "single_component",
            "two_component",
            "three_component",
        ])
        self.assertEqual(solutions[1].component_names, ("A", "B"))
        self.assertAlmostEqual(sum(solutions[2].fractions), 1.0)

    def test_characteristic_points_include_pressure_target_burn_and_final(self) -> None:
        points = extract_characteristic_points(_synthetic_layers(), ("A", "ДРП"))
        events = {point["event"] for point in points}

        self.assertIn("start_motion", events)
        self.assertIn("max_mean_pressure", events)
        self.assertIn("target_velocity", events)
        self.assertIn("grain_disintegration_projectile_1", events)
        self.assertIn("grain_disintegration_breech_1", events)
        self.assertIn("full_burn_component_1", events)
        self.assertIn("final", events)
        disintegration_labels = [
            point["label"]
            for point in points
            if str(point["event"]).startswith("grain_disintegration_")
        ]
        self.assertTrue(disintegration_labels)
        self.assertTrue(all("дно канала" not in label for label in disintegration_labels))
        self.assertTrue(all("дно снаряда" not in label for label in disintegration_labels))

    def test_characteristic_csv_path_is_not_required_for_extraction(self) -> None:
        # Проверка остаётся полностью файлово-независимой: plot-only режим не
        # требует повторного запуска оптимизатора и может работать с готовыми
        # слоями или с одним фиксированным прямым расчётом.
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            self.assertTrue(path.is_dir())
            self.assertGreater(len(extract_characteristic_points(_synthetic_layers())), 0)

    def test_full_burn_marker_mapping(self) -> None:
        self.assertEqual(FULL_BURN_MARKERS[1], "^")
        self.assertEqual(FULL_BURN_MARKERS[2], "D")
        self.assertEqual(FULL_BURN_MARKERS[3], "x")

    def test_trajectory_width_is_reduced_by_one_quarter(self) -> None:
        self.assertEqual(TRAJECTORY_FIGSIZE_INCHES, (10.5, 11))

    def test_zb5_mixture_pressure_legend_is_bottom_centered(self) -> None:
        solution = BestSolution(
            criterion="Z_B5",
            category="single_component",
            component_names=("A", "ДРП"),
            fractions=(1.0, 0.0),
            delta_kg_m3=500.0,
            charge_ratio=0.2,
            score=0.1,
            summary={},
        )
        self.assertEqual(
            _pressure_curve_legend_kwargs(solution),
            {"loc": "lower center", "bbox_to_anchor": (0.5, 0.02)},
        )

    def test_other_pressure_legends_remain_at_top_left(self) -> None:
        solution = BestSolution(
            criterion="W_pm",
            category="three_component",
            component_names=("A", "B", "C"),
            fractions=(0.5, 0.25, 0.25),
            delta_kg_m3=500.0,
            charge_ratio=0.2,
            score=0.1,
            summary={},
        )
        self.assertEqual(_pressure_curve_legend_kwargs(solution), {"loc": "upper left"})


if __name__ == "__main__":
    unittest.main()
