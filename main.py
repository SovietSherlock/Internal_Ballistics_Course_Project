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
        choices=("direct", "sensitivity"),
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
        help="каталог для результатов sensitivity",
    )
    parser.add_argument(
        "--verify-best",
        action="store_true",
        help="повторить лучшее допустимое решение с повышенной точностью",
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
