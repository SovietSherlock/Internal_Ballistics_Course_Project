"""Точка запуска курсового проекта по внутренней баллистике."""

from __future__ import annotations

import argparse
import importlib.metadata
from pathlib import Path

from direct_problem import reference_test_input, run_direct_problem, save_direct_result


def build_parser() -> argparse.ArgumentParser:
    """Создать CLI для прямой задачи и анализа чувствительности смеси."""
    parser = argparse.ArgumentParser(
        description="Расчёт прямой задачи и чувствительности многокомпонентной смеси"
    )
    parser.add_argument(
        "--mode",
        choices=("direct", "sensitivity", "inverse"),
        default="direct",
        help="сценарий запуска (по умолчанию: direct)",
    )
    parser.add_argument(
        "--base-powder",
        default="17/7",
        help="базовая марка пороха для sensitivity",
    )
    parser.add_argument(
        "--probe-powder",
        default="22/1 тр",
        help="исследуемая марка пороха для sensitivity",
    )
    parser.add_argument(
        "--powder-a",
        default=None,
        help="первый компонент для inverse (по умолчанию: --base-powder)",
    )
    parser.add_argument(
        "--powder-b",
        default=None,
        help="второй компонент для inverse (по умолчанию: --probe-powder)",
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="запустить screening и пакетную оптимизацию всех пар inverse",
    )
    parser.add_argument(
        "--pair-file",
        type=Path,
        default=None,
        help="файл пар порохов: одна пара в строке, марки разделены запятой",
    )
    parser.add_argument(
        "--delta",
        type=float,
        default=800.0,
        help="фиксированная плотность заряжания Delta, кг/м^3",
    )
    parser.add_argument(
        "--charge-ratio",
        type=float,
        default=0.20,
        help="фиксированное отношение omega/q",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=None,
        help="каталог для результатов sensitivity/inverse",
    )
    parser.add_argument(
        "--verify-best",
        action="store_true",
        help="повторить лучшее допустимое решение с повышенной точностью",
    )
    parser.add_argument("--workers", type=int, default=16, help="число рабочих процессов inverse")
    parser.add_argument("--seed", type=int, default=17, help="seed воспроизводимого inverse-запуска")
    parser.add_argument("--population", type=int, default=16, help="размер популяции DE")
    parser.add_argument("--generations", type=int, default=40, help="максимальное число поколений DE")
    parser.add_argument("--de-f", type=float, default=0.6, help="масштаб разности F алгоритма DE")
    parser.add_argument("--de-cr", type=float, default=0.8, help="вероятность скрещивания CR алгоритма DE")
    parser.add_argument(
        "--screen-top-n",
        type=int,
        default=25,
        help="сколько лучших чистых порохов оставить после screening",
    )
    parser.add_argument(
        "--fast-pair-limit",
        type=int,
        default=50,
        help="максимальное число пар для сокращённого DE",
    )
    parser.add_argument(
        "--final-pair-limit",
        type=int,
        default=10,
        help="максимальное число пар для точного DE",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="не сохранять таблицы, графики и диагностические файлы",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Запустить выбранную воспроизводимую постановку."""
    args = build_parser().parse_args(argv)
    if args.mode == "inverse":
        from inverse_optimizer import (
            InverseSearchConfig,
            read_pair_file,
            run_inverse_optimization,
            run_pairwise_optimization,
            save_inverse_optimization,
            save_pairwise_optimization,
            save_inverse_verification,
            verify_inverse_best,
        )

        powder_a = args.powder_a or args.base_powder
        powder_b = args.powder_b or args.probe_powder
        config = InverseSearchConfig(
            workers=args.workers,
            seed=args.seed,
            population_size=args.population,
            generations=args.generations,
            differential_weight=args.de_f,
            crossover_probability=args.de_cr,
        )
        if args.all_pairs or args.pair_file is not None:
            candidate_pairs = read_pair_file(args.pair_file) if args.pair_file else None
            print("Сценарий: пакетная обратная задача")
            print(
                "Режим: "
                + (f"пары из {args.pair_file}" if args.pair_file else "все доступные пары")
            )
            print(
                f"Screening: top-{args.screen_top_n}; "
                f"fast pairs <= {args.fast_pair_limit}; "
                f"final pairs <= {args.final_pair_limit}"
            )
            batch = run_pairwise_optimization(
                config=config,
                candidate_pairs=candidate_pairs,
                screen_top_n=args.screen_top_n,
                fast_pair_limit=args.fast_pair_limit,
                final_pair_limit=args.final_pair_limit,
            )
            print(
                f"Screening: {len(batch.screening.results)} порохов, "
                f"оставлено {len(batch.screening.top_powders)}"
            )
            print(
                f"Пары: fast={len(batch.fast_results)}, "
                f"final={len(batch.final_results)}, cache={batch.cache_size}"
            )
            print(f"Общее время: {batch.execution_time_s:.3f} с")
            best_result = batch.best_final_result
            verification = verify_inverse_best(best_result) if args.verify_best and best_result else None
            if best_result is not None:
                best = best_result.best_feasible or best_result.best_evaluation
                print(
                    "Лучший финальный кандидат: "
                    f"{best_result.powder_a} + {best_result.powder_b}, "
                    f"Delta={best.delta_kg_m3:g}, omega/q={best.charge_ratio:g}, "
                    f"alpha={best.alpha:g}, W_pm={best.point.metrics.get('W_pm_plus20_m3')}"
                )
            if batch.best_two_component_result is not None:
                mixture = batch.best_two_component_result.best_two_component_example
                print(
                    "Лучшая расчётная двухкомпонентная точка: "
                    f"{batch.best_two_component_result.powder_a} + "
                    f"{batch.best_two_component_result.powder_b}, "
                    f"alpha={mixture.alpha:g}, "
                    f"W_pm={mixture.point.metrics.get('W_pm_plus20_m3')}"
                )
            if not args.no_save:
                from inverse_problem import DEFAULT_INVERSE_RESULTS_ROOT

                output_root = args.output_root or DEFAULT_INVERSE_RESULTS_ROOT
                print(f"Пакетные результаты сохранены: {save_pairwise_optimization(batch, output_root)}")
                if verification is not None:
                    print(f"Проверка сохранена: {save_inverse_verification(verification, output_root)}")
            return 0

        print("Сценарий: обратная задача DE/rand/1/bin")
        print(f"Компоненты: {powder_a} + {powder_b}")
        print(
            "Диапазон Delta: "
            f"{config.delta_min_kg_m3:g}..{config.delta_max_kg_m3:g} "
            f"кг/м^3, шаг {config.delta_step_kg_m3:g}"
        )
        print(
            "Диапазон omega/q: "
            f"{config.charge_ratio_min:g}..{config.charge_ratio_max:g}, "
            f"шаг {config.charge_ratio_step:g}"
        )
        print(
            "Диапазон alpha: "
            f"{config.alpha_min:g}..{config.alpha_max:g}, "
            f"финальный шаг {config.alpha_step:g}"
        )
        print(f"T0: {config.temperatures_k[0]:g} K / {config.temperatures_k[1]:g} K")
        print(f"DE: population={config.population_size}, generations={config.generations}, workers={config.workers}")
        result = run_inverse_optimization(powder_a, powder_b, config)
        best = result.best_feasible or result.best_evaluation
        print(f"Останов: {result.stop_reason}")
        print(f"Оценок: {len(result.evaluations)}; время: {result.execution_time_s:.3f} с")
        print(
            "Лучший кандидат: "
            f"Delta={best.delta_kg_m3:g}, omega/q={best.charge_ratio:g}, "
            f"alpha={best.alpha:g}, feasible={best.point.feasible}"
        )
        if best.point.metrics.get("W_pm_plus20_m3") is not None:
            print(f"W_pm: {best.point.metrics['W_pm_plus20_m3']:.8g} м^3")
        if result.best_two_component_example is not None:
            mixture = result.best_two_component_example
            label = (
                "Лучшая допустимая двухкомпонентная смесь"
                if mixture.point.feasible
                else "Лучшая расчётная двухкомпонентная точка (недопустима)"
            )
            print(
                f"{label}: "
                f"alpha={mixture.alpha:g}, "
                f"W_pm={mixture.point.metrics.get('W_pm_plus20_m3'):.8g} м^3"
            )
        verification = verify_inverse_best(result) if args.verify_best else None
        if args.verify_best:
            print("Проверка повышенной точности: выполнена")
        if not args.no_save:
            from inverse_problem import DEFAULT_INVERSE_RESULTS_ROOT

            output_root = args.output_root or DEFAULT_INVERSE_RESULTS_ROOT
            print(f"Результаты сохранены: {save_inverse_optimization(result, output_root)}")
            if verification is not None:
                print(f"Проверка сохранена: {save_inverse_verification(verification, output_root)}")
        return 0

    if args.mode == "sensitivity":
        from inverse_problem import (
            DEFAULT_INVERSE_RESULTS_ROOT,
            run_sensitivity_study,
            save_sensitivity_result,
            save_high_accuracy_verification,
            variant17_sensitivity_experiment,
            verify_best_point,
        )

        experiment = variant17_sensitivity_experiment(
            delta_kg_m3=args.delta,
            charge_ratio=args.charge_ratio,
        )
        study = run_sensitivity_study(args.base_powder, args.probe_powder, experiment)
        print("Сценарий: анализ чувствительности смеси")
        print(f"Компоненты: {args.probe_powder} + {args.base_powder}")
        print(f"Фиксированные Delta, omega/q: {experiment.delta_kg_m3:g}, {experiment.charge_ratio:g}")
        print(
            "Фиксированные T0: "
            f"{experiment.normal_temperature_k:g} K / {experiment.hot_temperature_k:g} K"
        )
        print(f"Точек состава: {len(study.points)}")
        print(f"Рекомендуемый шаг alpha: {study.recommended_step}")
        if study.best_point is None:
            print("Допустимое решение в заданной фиксированной точке не найдено")
        else:
            print(
                "Лучший состав: "
                f"alpha={study.best_point.fractions[0]:g}, "
                f"W_pm={study.best_point.metrics['W_pm_plus20_m3']:.8g} м^3"
            )
        verification = verify_best_point(study) if args.verify_best else None
        if args.verify_best:
            print("Проверка повышенной точности: " + ("выполнена" if verification else "пропущена"))
        if not args.no_save:
            output_root = args.output_root or DEFAULT_INVERSE_RESULTS_ROOT
            print(f"Результаты сохранены: {save_sensitivity_result(study, output_root)}")
            if verification is not None:
                print(f"Проверка сохранена: {save_high_accuracy_verification(verification, output_root)}")
        return 0

    version = importlib.metadata.version("pyballistics")
    data = reference_test_input()
    result = run_direct_problem(data)

    print(f"pyballistics: {version}")
    print(f"Сценарий: {data.label}")
    print(f"Статус: {result.status}")
    print(f"Причина остановки: {result.stop_reason}")
    if result.error_message:
        print(f"Диагностика: {result.error_message}")
    if result.is_success:
        summary = result.summary
        print(f"Дульная скорость: {summary['final_velocity_m_s']:.3f} м/с")
        print(f"Дульное среднебаллистическое давление: {summary['muzzle_mean_pressure_mpa']:.3f} МПа")
        print(f"Максимальное среднебаллистическое давление: {summary['max_mean_pressure_mpa']:.3f} МПа")
        if not args.no_save:
            output_root = save_direct_result(result, data)
            print(f"Результаты сохранены: {output_root}")
    return 0 if result.is_success else 1


if __name__ == "__main__":
    main()
