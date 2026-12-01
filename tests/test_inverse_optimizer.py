"""Проверки смешанной DE-оптимизации обратной задачи."""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from inverse_optimizer import (
    InverseJob,
    InverseSearchConfig,
    _decode_vector,
    _decode_triplet_vector,
    _evaluation_cache_key,
    _normalize_triplet_fractions,
    _format_final_summary_csv_rows,
    _score_point,
    build_mixture_progression,
    format_final_summary_table,
    run_inverse_optimization,
    run_all_compositions_optimization,
    run_pairwise_optimization,
    run_triplet_optimization,
    save_all_compositions_optimization,
    screen_powders,
)
from inverse_problem import InversePhysicsConfig, MixturePoint


def synthetic_point(alpha: float, W_pm: float, feasible: bool = True) -> MixturePoint:
    """Сформировать дешёвую точку для тестирования оптимизатора."""
    return MixturePoint(
        component_names=("A", "B"),
        fractions=(alpha, 1.0 - alpha),
        masses_kg=(alpha, 1.0 - alpha),
        metrics={
            "p_m_max_minus50_mpa": 190.0,
            "p_max_plus20_mpa": 200.0,
            "p_muzzle_plus50_mpa": 50.0,
            "v_mz_plus20_m_s": 700.0,
            "v_mz_plus50_m_s": 710.0,
            "l_m_plus20_m": 3.0,
            "l_m_plus50_m": 3.1,
            "p_m_max_plus20_mpa": 200.0,
            "p_m_max_plus50_mpa": 210.0,
            "eta_e_plus20": 0.3,
            "W_pm_plus20_m3": W_pm,
        },
        margins={
            "pressure_mpa": 150.0,
            "pressure_minus50_mpa": 160.0,
            "pressure_plus20_mpa": 150.0,
            "pressure_plus50_mpa": 140.0,
            "muzzle_pressure_hot_mpa": 50.0,
            "length_m": 4.62,
            "burn_position": 0.3,
        },
        constraint_flags={
            "target_plus20": feasible,
            "target_plus50": feasible,
            "pressure": feasible,
            "pressure_minus50": feasible,
            "pressure_plus20": feasible,
            "pressure_plus50": feasible,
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
        self.assertEqual(len(config.delta_values), 27)
        self.assertEqual(config.charge_ratio_values[0], 0.075)
        self.assertEqual(config.charge_ratio_values[-1], 0.425)
        self.assertEqual(len(config.charge_ratio_values), 15)
        self.assertEqual(config.temperatures_k, (223.15, 293.15, 323.15))
        config.validate()

    def test_discrete_vector_decoding_and_alpha_rounding(self) -> None:
        config = InverseSearchConfig()
        self.assertEqual(_decode_vector((0.1, 0.2, 0.123), config), (200.0, 0.075, 0.124))
        self.assertEqual(_decode_vector((99.0, 99.0, 2.0), config), (850.0, 0.425, 1.0))

    def test_feasible_solution_beats_infeasible_solution(self) -> None:
        feasible_score, feasible_violation = _score_point(synthetic_point(0.5, 0.1, True))
        infeasible_score, infeasible_violation = _score_point(synthetic_point(0.5, 0.01, False))
        self.assertEqual(feasible_violation, 0.0)
        self.assertGreater(infeasible_violation, 0.0)
        self.assertLess(feasible_score, infeasible_score)

    def test_only_normal_mean_pressure_is_scored(self) -> None:
        point = synthetic_point(0.5, 0.1, True)
        point.metrics["p_m_max_minus50_mpa"] = 500.0
        point.metrics["p_m_max_plus50_mpa"] = 500.0
        score, violation = _score_point(point)
        self.assertEqual(violation, 0.0)
        self.assertEqual(score, 0.1)

        point.metrics["p_m_max_plus20_mpa"] = 400.0
        _, violation = _score_point(point)
        self.assertGreater(violation, 0.0)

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

    def test_cache_key_is_invariant_for_swapped_pure_and_mixed_pairs(self) -> None:
        config = InverseSearchConfig(workers=1)
        self.assertEqual(
            _evaluation_cache_key("A", "B", (5.0, 1.0, 1.0), config),
            _evaluation_cache_key("B", "A", (5.0, 1.0, 0.0), config),
        )
        self.assertEqual(
            _evaluation_cache_key("A", "B", (5.0, 1.0, 0.25), config),
            _evaluation_cache_key("B", "A", (5.0, 1.0, 0.75), config),
        )

    def test_cache_key_contains_physical_model(self) -> None:
        engineering = InverseSearchConfig(workers=1)
        legacy = replace(
            engineering,
            physics=InversePhysicsConfig.legacy_validation(),
        )

        self.assertNotEqual(
            _evaluation_cache_key("A", "B", (5.0, 1.0, 0.5), engineering),
            _evaluation_cache_key("A", "B", (5.0, 1.0, 0.5), legacy),
        )

    def test_screening_keeps_requested_number_of_powders_and_fast_solver_settings(self) -> None:
        jobs: list[InverseJob] = []

        def fake_worker(job: InverseJob) -> MixturePoint:
            jobs.append(job)
            return synthetic_point(job.alpha, 0.1 + len(job.powder_a) / 100.0, True)

        config = InverseSearchConfig(workers=1)
        with patch("inverse_optimizer._evaluate_inverse_job", side_effect=fake_worker):
            screening = screen_powders(("A", "BB", "CCC"), config, top_n=2)
        self.assertEqual(len(screening.results), 3)
        self.assertEqual(len(screening.top_powders), 2)
        self.assertEqual(screening.results[0].probes_count, 12)
        self.assertTrue(jobs)
        self.assertTrue(all(job.n_cells == 120 for job in jobs))
        self.assertTrue(all(job.dt_s == 2e-6 for job in jobs))

    def test_pairwise_run_reuses_external_cache_between_repeated_runs(self) -> None:
        calls: list[InverseJob] = []

        def fake_worker(job: InverseJob) -> MixturePoint:
            calls.append(job)
            objective = abs(job.alpha - 0.5) + abs(job.delta_kg_m3 - 500.0) / 1000.0
            return synthetic_point(job.alpha, objective, True)

        config = InverseSearchConfig(
            workers=1,
            population_size=4,
            generations=1,
            stall_generations=2,
        )
        cache: dict[tuple[object, ...], MixturePoint] = {}
        with patch("inverse_optimizer._evaluate_inverse_job", side_effect=fake_worker):
            first = run_inverse_optimization("A", "B", config, cache=cache)
            calls_after_first = len(calls)
            second = run_inverse_optimization("A", "B", config, cache=cache)
        self.assertGreater(calls_after_first, 0)
        self.assertEqual(len(calls), calls_after_first)
        self.assertEqual(
            first.best_evaluation.point.metrics,
            second.best_evaluation.point.metrics,
        )

    def test_pairwise_pipeline_runs_screening_fast_and_final_stages(self) -> None:
        def fake_worker(job: InverseJob) -> MixturePoint:
            objective = abs(job.alpha - 0.5) + abs(job.delta_kg_m3 - 500.0) / 1000.0
            return synthetic_point(job.alpha, objective, True)

        config = InverseSearchConfig(
            workers=1,
            population_size=4,
            generations=1,
            stall_generations=2,
        )
        progress_events: list[tuple[str, int, int]] = []

        def progress(stage: str, current: int, total: int, details: dict[str, object]) -> None:
            progress_events.append((stage, current, total))

        with patch("inverse_optimizer._evaluate_inverse_job", side_effect=fake_worker):
            batch = run_pairwise_optimization(
                ("A", "B", "C"),
                config,
                screen_top_n=2,
                fast_pair_limit=1,
                final_pair_limit=1,
                progress_callback=progress,
            )
        self.assertEqual(len(batch.screening.results), 3)
        self.assertEqual(len(batch.fast_results), 1)
        self.assertEqual(len(batch.final_results), 1)
        self.assertGreater(batch.cache_size, 0)
        self.assertEqual(
            {event[0] for event in progress_events},
            {"screening", "fast_de", "final_de"},
        )
        self.assertIn(("screening", 3, 3), progress_events)
        self.assertIn(("fast_de", 1, 1), progress_events)
        self.assertIn(("final_de", 1, 1), progress_events)

    def test_mixture_progression_contains_three_maps_and_criterion_values(self) -> None:
        def fake_worker(job: InverseJob) -> MixturePoint:
            objective = (
                abs(job.delta_kg_m3 - 500.0) / 1000.0
                + abs(job.charge_ratio - 0.30)
                + abs(job.alpha - 0.4)
            )
            return synthetic_point(job.alpha, objective, True)

        config = InverseSearchConfig(workers=1, population_size=4, generations=2)
        with patch("inverse_optimizer._evaluate_inverse_job", side_effect=fake_worker):
            result = run_inverse_optimization("A", "B", config)
            progression = build_mixture_progression(result)
        self.assertEqual(progression.target_kind, "best_two_component")
        self.assertEqual(len(progression.snapshots), 3)
        self.assertTrue(all(len(snapshot.rows) == 27 * 15 for snapshot in progression.snapshots))
        self.assertTrue(
            all("criterion_W_pm_plus20_m3" in row for row in progression.table_rows())
        )
        self.assertEqual(progression.component_2, "A")

    def test_triplet_vector_decode_and_optimization(self) -> None:
        def fake_worker(job: InverseJob) -> MixturePoint:
            fractions = (job.alpha, job.beta, 1.0 - job.alpha - job.beta)
            objective = (
                abs(job.delta_kg_m3 - 500.0) / 1000.0
                + abs(job.charge_ratio - 0.30)
                + abs(fractions[0] - 0.2)
                + abs(fractions[1] - 0.3)
            )
            return MixturePoint(
                component_names=("A", "B", "C"),
                fractions=fractions,
                masses_kg=fractions,
                metrics={
                    "p_max_plus20_mpa": 200.0,
                    "p_muzzle_plus50_mpa": 50.0,
                    "l_m_plus20_m": 3.0,
                    "eta_e_plus20": 0.3,
                    "W_pm_plus20_m3": objective,
                },
                margins=synthetic_point(0.5, objective).margins,
                constraint_flags=synthetic_point(0.5, objective).constraint_flags,
                feasible=True,
                status="feasible",
            )

        config = InverseSearchConfig(workers=1, population_size=4, generations=2)
        delta, ratio, fractions = _decode_triplet_vector((0.0, 0.0, 0.2, 0.3), config)
        self.assertEqual((delta, ratio), (200.0, 0.075))
        self.assertAlmostEqual(sum(fractions), 1.0)
        self.assertEqual(len(fractions), 3)
        with patch("inverse_optimizer._evaluate_inverse_job", side_effect=fake_worker):
            result = run_triplet_optimization("A", "B", "C", config)
        self.assertEqual(result.powder_names, ("A", "B", "C"))
        self.assertTrue(all(abs(sum(item.point.fractions) - 1.0) < 1e-12 for item in result.evaluations))
        self.assertIsNotNone(result.best_three_component_example)

    def test_triplet_fraction_normalization_handles_de_boundary_rounding(self) -> None:
        fractions = _normalize_triplet_fractions(1.0000000000000002, -1e-15)
        self.assertEqual(fractions, (1.0, 0.0, 0.0))
        self.assertAlmostEqual(sum(fractions), 1.0)
        self.assertTrue(all(0.0 <= value <= 1.0 for value in fractions))

    def test_all_compositions_batch_runs_single_pair_and_triplet_stages(self) -> None:
        def fake_worker(job: InverseJob) -> MixturePoint:
            if job.powder_c is None:
                fractions = (job.alpha, 1.0 - job.alpha)
                names = (job.powder_a, job.powder_b)
            else:
                fractions = (job.alpha, job.beta, 1.0 - job.alpha - job.beta)
                names = (job.powder_a, job.powder_b, job.powder_c)
            objective = (
                abs(job.delta_kg_m3 - 500.0) / 1000.0
                + abs(job.charge_ratio - 0.30)
                + sum(abs(value - 1.0 / len(fractions)) for value in fractions)
            )
            base = synthetic_point(0.5, objective, True)
            return MixturePoint(
                component_names=names,
                fractions=fractions,
                masses_kg=fractions,
                metrics=base.metrics,
                margins=base.margins,
                constraint_flags=base.constraint_flags,
                feasible=True,
                status="feasible",
            )

        config = InverseSearchConfig(workers=1, population_size=4, generations=1)
        progress_events: list[str] = []

        def progress(stage: str, current: int, total: int, details: dict[str, object]) -> None:
            progress_events.append(stage)

        with patch("inverse_optimizer._evaluate_inverse_job", side_effect=fake_worker):
            result = run_all_compositions_optimization(
                ("A", "B", "C", "D"),
                config,
                screen_top_n=3,
                single_fast_limit=3,
                fast_pair_limit=1,
                fast_triplet_limit=1,
                final_pair_limit=1,
                final_triplet_limit=1,
                progress_callback=progress,
            )
        self.assertEqual(len(result.single_results), 3)
        self.assertEqual(len(result.final_single_results), 3)
        self.assertTrue(all(len(item.evaluations) == 27 * 15 for item in result.single_results))
        self.assertEqual(len(result.precision_single_results), 3)
        self.assertTrue(all(item.category == "single" for item in result.precision_single_results))
        self.assertEqual(len(result.pair_screening_results), 1)
        self.assertEqual(len(result.triplet_screening_results), 1)
        self.assertEqual(len(result.candidate_pairs), 1)
        self.assertEqual(len(result.candidate_triplets), 1)
        self.assertEqual(len(result.fast_pair_results), 1)
        self.assertEqual(len(result.final_pair_results), 1)
        self.assertEqual(len(result.fast_triplet_results), 1)
        self.assertEqual(len(result.final_triplet_results), 1)
        self.assertEqual(len(result.precision_single_results), 3)
        self.assertEqual(len(result.precision_pair_results), 1)
        self.assertEqual(len(result.precision_triplet_results), 1)
        self.assertIsNotNone(result.best_single_candidate)
        self.assertIsNotNone(result.best_two_candidate)
        self.assertIsNotNone(result.best_three_candidate)
        self.assertTrue(
                {
                    "single_full_grid",
                    "single_precision_grid",
                    "fast_pairs",
                    "final_pairs",
                    "fast_triplets",
                    "final_triplets",
                    "precision_pair",
                    "precision_triplet",
                }.issubset(progress_events)
            )
        summary_rows = result.final_summary_rows()
        self.assertEqual(
            {row["summary_category"] for row in summary_rows},
            {"single_component", "two_component", "three_component"},
        )
        summary_table = format_final_summary_table(summary_rows)
        self.assertIn("Финальная сводная таблица", summary_table)
        self.assertIn("v_mz +20, м/с", summary_table)
        self.assertIn("p_m_max +50, МПа", summary_table)
        self.assertIn("W_pm, м³", summary_table)

    def test_final_summary_csv_rounding_uses_requested_precision(self) -> None:
        rows = _format_final_summary_csv_rows(
            [
                {
                    "p_max_plus20_mpa": 123.45678,
                    "p_m_max_minus50_mpa": 321.98765,
                    "pressure_margin_plus50_mpa": -1.23456,
                    "W_pm_plus20_m3": 0.123456789,
                    "v_mz_plus20_m_s": 700.1234,
                    "mass_percentages": [37.654, 62.346],
                    "component_count": 2,
                }
            ]
        )
        self.assertEqual(rows[0]["p_max_plus20_mpa"], "123.457")
        self.assertEqual(rows[0]["p_m_max_minus50_mpa"], "321.988")
        self.assertEqual(rows[0]["pressure_margin_plus50_mpa"], "-1.235")
        self.assertEqual(rows[0]["W_pm_plus20_m3"], "0.123457")
        self.assertEqual(rows[0]["v_mz_plus20_m_s"], "700.12")
        self.assertEqual(rows[0]["mass_percentages"], "[37.65, 62.35]")
        self.assertEqual(rows[0]["component_count"], 2)

    def test_all_compositions_save_keeps_three_final_maps(self) -> None:
        def fake_worker(job: InverseJob) -> MixturePoint:
            if job.powder_c is None:
                fractions = (job.alpha, 1.0 - job.alpha)
                names = (job.powder_a, job.powder_b)
            else:
                fractions = (job.alpha, job.beta, 1.0 - job.alpha - job.beta)
                names = (job.powder_a, job.powder_b, job.powder_c)
            objective = (
                abs(job.delta_kg_m3 - 500.0) / 1000.0
                + abs(job.charge_ratio - 0.30)
                + sum(abs(value - 1.0 / len(fractions)) for value in fractions)
            )
            base = synthetic_point(0.5, objective, True)
            return MixturePoint(
                component_names=names,
                fractions=fractions,
                masses_kg=fractions,
                metrics=base.metrics,
                margins=base.margins,
                constraint_flags=base.constraint_flags,
                feasible=True,
                status="feasible",
            )

        config = InverseSearchConfig(workers=1, population_size=4, generations=1)
        with patch("inverse_optimizer._evaluate_inverse_job", side_effect=fake_worker):
            result = run_all_compositions_optimization(
                ("A", "B", "C", "D"),
                config,
                screen_top_n=3,
                single_fast_limit=3,
                fast_pair_limit=1,
                fast_triplet_limit=1,
                final_pair_limit=1,
                final_triplet_limit=1,
            )
            with TemporaryDirectory() as directory:
                output = save_all_compositions_optimization(result, Path(directory))
                graph_names = (
                    "best_single_component_de_map.png",
                    "best_two_component_de_map.png",
                    "best_three_component_de_map.png",
                    "best_single_component_precision_map.png",
                    "best_two_component_precision_map.png",
                    "best_three_component_precision_map.png",
                )
                for name in graph_names:
                    self.assertTrue((output / "Graphs" / name).is_file(), name)
                self.assertEqual(len(list((output / "Graphs").glob("best_*_map.png"))), 6)
                summary = (output / "Tables" / "final_summary.csv").read_text(encoding="utf-8")
                self.assertIn("0.", summary)
                run_log = (output / "Other" / "all_compositions_run.log").read_text(encoding="utf-8")
                self.assertIn("calculation_mode=inverse_engineering", run_log)
                self.assertIn("p_0a=101325.0", run_log)
                self.assertIn("heat_barrel=True", run_log)


if __name__ == "__main__":
    unittest.main()
