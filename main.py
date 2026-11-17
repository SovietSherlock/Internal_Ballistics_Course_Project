"""Точка запуска курсового проекта по внутренней баллистике."""

from __future__ import annotations

import argparse
import importlib.metadata

from direct_problem import reference_test_input, run_direct_problem, save_direct_result


def build_parser() -> argparse.ArgumentParser:
    """Создать CLI без помещения расчётной логики в точку запуска."""
    parser = argparse.ArgumentParser(description="Расчёт прямой задачи внутренней баллистики")
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="не сохранять таблицы, графики и диагностические файлы",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Запустить воспроизводимую тестовую постановку прямой задачи."""
    args = build_parser().parse_args(argv)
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
