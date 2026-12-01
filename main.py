"""Точка запуска курсового проекта по внутренней баллистике."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from functools import wraps
import importlib.metadata
import sys
import time
from pathlib import Path

from direct_problem import reference_test_input, run_direct_problem, save_direct_result


class _TerminalLogStream:
    """Дублировать stdout/stderr в файл, сохраняя подключение к TTY.

    PowerShell ``Tee-Object`` превращает вывод дочернего процесса в
    построчный pipe, из-за чего ``\r`` не обновляет progressbar. Этот адаптер
    работает внутри Python: терминальный поток остаётся TTY, а копия вывода
    записывается в отдельный файл.
    """

    def __init__(self, terminal: object, log_file: object) -> None:
        self.terminal = terminal
        self.log_file = log_file

    def write(self, data: str) -> int:
        """Записать данные в терминал и нормализованную копию в лог."""
        written = self.terminal.write(data)
        # В логах progressbar каждая перерисовка начинается с новой строки,
        # чтобы файл оставался читаемым, хотя в терминале используется ``\r``.
        self.log_file.write(data.replace("\r", "\n"))
        if "\r" in data or "\n" in data:
            self.flush()
        return written

    def flush(self) -> None:
        """Синхронно сбросить терминальный и файловый буферы."""
        self.terminal.flush()
        self.log_file.flush()

    def isatty(self) -> bool:
        """Сообщить progressbar, что вывод по-прежнему идёт в терминал."""
        return bool(getattr(self.terminal, "isatty", lambda: False)())

    def __getattr__(self, name: str) -> object:
        """Передать прочие атрибуты исходного терминального потока."""
        return getattr(self.terminal, name)


@contextmanager
def _terminal_log(path: Path):
    """Временно дублировать stdout и stderr в ``path`` без PowerShell pipe."""
    path.parent.mkdir(parents=True, exist_ok=True)
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    with path.open("w", encoding="utf-8") as log_file:
        sys.stdout = _TerminalLogStream(original_stdout, log_file)  # type: ignore[assignment]
        sys.stderr = _TerminalLogStream(original_stderr, log_file)  # type: ignore[assignment]
        try:
            yield
        finally:
            sys.stdout = original_stdout
            sys.stderr = original_stderr


def _with_terminal_log(function):
    """Оборачивать CLI-вызов логированием, если задан ``--terminal-log``."""
    @wraps(function)
    def wrapped(argv: list[str] | None = None) -> int:
        parsed_args = build_parser().parse_args(argv)
        if parsed_args.terminal_log is None:
            return function(argv)
        with _terminal_log(parsed_args.terminal_log):
            return function(argv)

    return wrapped


class ConsoleProgressReporter:
    """Потокобезопасный по смыслу обработчик событий прогресса CLI."""

    _STAGE_LABELS = {
        "screening": "Screening порохов",
        "pair_screening": "Screening пар",
        "triplet_screening": "Screening троек",
        "single_de": "Fast DE по чистым порошкам",
        "single_fast": "Fast DE по чистым порошкам",
        "single_final": "Подробная DE по чистым порошкам",
        "single_full_grid": "Полный перебор сетки чистых порошков",
        "single_precision_grid": "Точный полный перебор пяти чистых порошков",
        "fast_de": "Fast DE по парам",
        "fast_pairs": "Fast DE по парам",
        "fast_triplets": "Fast DE по тройкам",
        "final_de": "Финальный DE",
        "final_pairs": "Финальный DE по парам",
        "final_triplets": "Финальный DE по тройкам",
        "precision_single": "Точное уточнение чистых порошков",
        "precision_pair": "Точное уточнение пар",
        "precision_triplet": "Точное уточнение троек",
        "de": "DE поколения",
        "maps": "Карты смеси",
        "final_maps": "Итоговые карты состава",
        "saving": "Сохранение результатов",
        "zb5_screening": "Z_B5 предварительная оценка порошков",
        "zb5_single": "Z_B5 уточнение одиночных",
        "zb5_single_de": "Z_B5 предварительная оценка одиночных составов",
        "zb5_single_final": "Z_B5 эволюционный поиск одиночных составов",
        "zb5_single_full_grid": "Z_B5 полный перебор сетки чистых составов",
        "zb5_single_precision_grid": "Z_B5 точный полный перебор пяти чистых составов",
        "zb5_pair_screening": "Z_B5 предварительная оценка пар",
        "zb5_triplet_screening": "Z_B5 предварительная оценка троек",
        "zb5_fast_pairs": "Z_B5 предварительная оценка пар",
        "zb5_fast_triplets": "Z_B5 предварительная оценка троек",
        "zb5_final_pairs": "Z_B5 эволюционный поиск пар",
        "zb5_final_triplets": "Z_B5 эволюционный поиск троек",
        "zb5_precision_single": "Z_B5 локальное уточнение одиночных составов",
        "zb5_precision_pair": "Z_B5 локальное уточнение пар",
        "zb5_precision_triplet": "Z_B5 локальное уточнение троек",
        "zb5_de": "Z_B5 DE поколения",
        "zb5_maps": "Z_B5 итоговые карты",
        "zb5_saving": "Z_B5 сохранение",
    }

    def __init__(self, width: int = 28) -> None:
        self.width = width
        self.stage: str | None = None
        self.active = False
        self.stage_started = time.perf_counter()
        self.last_render_length = 0
        # При выводе в pipe progressbar не может надёжно перерисовывать строку:
        # построчные оболочки обрабатывают ``\r`` как обычный символ. Поэтому
        # pipe-режим является читаемым fallback с отдельной строкой, а для
        # однострочного progressbar с логированием используется ``--terminal-log``.
        self.line_mode = not bool(getattr(sys.stdout, "isatty", lambda: False)())

    def __call__(
        self,
        stage: str,
        current: int,
        total: int,
        details: dict[str, object] | None = None,
    ) -> None:
        """Перерисовать одну строку прогресса."""
        if stage != self.stage:
            self.finish()
            self.stage = stage
            self.stage_started = time.perf_counter()
        self.active = True
        details = details or {}
        total_safe = max(total, 0)
        current_safe = max(0, min(current, total_safe)) if total_safe else max(current, 0)
        fraction = current_safe / total_safe if total_safe else 0.0
        filled = int(self.width * fraction)
        bar = "#" * filled + "-" * (self.width - filled)
        elapsed = time.perf_counter() - self.stage_started
        eta = "--:--"
        if current_safe > 0 and total_safe > current_safe:
            remaining = elapsed * (total_safe - current_safe) / current_safe
            eta = time.strftime("%M:%S", time.gmtime(max(0.0, remaining)))
        label = self._STAGE_LABELS.get(stage, stage)
        progress = f"{current_safe}/{total_safe}" if total_safe else str(current_safe)
        suffix: list[str] = [f"ETA {eta}"]
        if details.get("pair"):
            suffix.append(f"pair={details['pair'][0]} + {details['pair'][1]}")
        if details.get("components"):
            suffix.append(" + ".join(str(component) for component in details["components"]))
        if details.get("powder"):
            suffix.append(f"powder={details['powder']}")
        if details.get("best_score") is not None:
            suffix.append(f"best={float(details['best_score']):.6g}")
        if details.get("best_w_pm") is not None:
            suffix.append(f"W_pm={float(details['best_w_pm']):.6g}")
        if details.get("best_z_b5") is not None:
            suffix.append(f"Z_B5={float(details['best_z_b5']):.6g}")
        elif details.get("best_j_t_length") is not None:
            suffix.append(f"J_T^(L)={float(details['best_j_t_length']):.6g}")
        if details.get("component_2_percent") is not None:
            suffix.append(f"component_2={float(details['component_2_percent']):.2f}%")
        if details.get("mass_percentages") is not None:
            percentages = details["mass_percentages"]
            suffix.append(
                "mass=" + "/".join(f"{float(value):.1f}%" for value in percentages)
            )
        line = (
            f"{label}: [{bar}] {progress} ({fraction * 100:5.1f}%) "
            + " | ".join(suffix)
        )
        if self.line_mode:
            print(line, flush=True)
        else:
            padding = " " * max(0, self.last_render_length - len(line))
            print(
                "\r" + line + padding,
                end="",
                flush=True,
            )
            self.last_render_length = len(line)

    def finish(self) -> None:
        """Перейти на новую строку после текущего progressbar."""
        if self.active and not self.line_mode:
            print()
        self.active = False
        self.last_render_length = 0


def build_parser() -> argparse.ArgumentParser:
    """Создать CLI для прямой задачи и анализа чувствительности смеси."""
    parser = argparse.ArgumentParser(
        description="Расчёт прямой задачи и чувствительности многокомпонентной смеси"
    )
    parser.add_argument(
        "--mode",
        choices=("direct", "sensitivity", "inverse", "inverse-z-b5", "plot-solutions"),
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
        "--powder-c",
        default=None,
        help="третий компонент для трёхкомпонентного inverse-запуска",
    )
    parser.add_argument(
        "--all-pairs",
        action="store_true",
        help="запустить screening и пакетную оптимизацию всех пар inverse",
    )
    parser.add_argument(
        "--all-compositions",
        action="store_true",
        help="запустить общий batch для чистых составов, пар и троек inverse",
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
        "--trajectory-root",
        type=Path,
        default=None,
        help="корень Results/Inverse problem для графиков готовых решений",
    )
    parser.add_argument(
        "--terminal-log",
        type=Path,
        default=None,
        help=(
            "дублировать stdout/stderr в файл, сохраняя однострочный progressbar; "
            "используется вместо PowerShell Tee-Object"
        ),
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
        help="сколько порошков оставить для формирования пар и троек",
    )
    parser.add_argument(
        "--single-fast-limit",
        type=int,
        default=102,
        help="сколько чистых порошков направить на полный перебор сетки 27x15",
    )
    parser.add_argument(
        "--fast-pair-limit",
        type=int,
        default=300,
        help="максимальное число пар для предварительной оценки",
    )
    parser.add_argument(
        "--final-pair-limit",
        type=int,
        default=60,
        help="максимальное число пар для эволюционного поиска",
    )
    parser.add_argument(
        "--fast-triplet-limit",
        type=int,
        default=2300,
        help="максимальное число троек для предварительной оценки",
    )
    parser.add_argument(
        "--pair-screen-ranked-limit",
        type=int,
        default=40,
        help="устаревший параметр автономной предварительной оценки пар",
    )
    parser.add_argument(
        "--pair-screen-random-limit",
        type=int,
        default=10,
        help="устаревший параметр случайного отбора пар",
    )
    parser.add_argument(
        "--triplet-screen-ranked-limit",
        type=int,
        default=80,
        help="устаревший параметр автономной предварительной оценки троек",
    )
    parser.add_argument(
        "--triplet-screen-random-limit",
        type=int,
        default=20,
        help="устаревший параметр случайного отбора троек",
    )
    parser.add_argument(
        "--final-triplet-limit",
        type=int,
        default=200,
        help="максимальное число троек для эволюционного поиска",
    )
    parser.add_argument(
        "--single-final-top",
        type=int,
        default=5,
        help="число лучших чистых составов для полного точного перебора",
    )
    parser.add_argument(
        "--single-final-stride",
        type=int,
        default=17,
        help="сохранённый параметр совместимости; для singles не используется",
    )
    parser.add_argument(
        "--pair-powder-stride",
        type=int,
        default=4,
        help="шаг выбора марок для списка пар и троек",
    )
    parser.add_argument(
        "--pair-final-top",
        type=int,
        default=45,
        help="число лучших пар для эволюционного поиска",
    )
    parser.add_argument(
        "--pair-final-stride",
        type=int,
        default=17,
        help="шаг отбора оставшихся пар для эволюционного поиска",
    )
    parser.add_argument(
        "--triplet-final-top",
        type=int,
        default=135,
        help="число лучших троек для эволюционного поиска",
    )
    parser.add_argument(
        "--triplet-final-stride",
        type=int,
        default=33,
        help="шаг отбора оставшихся троек для эволюционного поиска",
    )
    parser.add_argument(
        "--precision-top-per-category",
        type=int,
        default=3,
        help="число лучших кандидатов каждой категории для локального уточнения",
    )
    parser.add_argument(
        "--no-save",
        action="store_true",
        help="не сохранять таблицы, графики и диагностические файлы",
    )
    return parser


@_with_terminal_log
def main(argv: list[str] | None = None) -> int:
    """Запустить выбранную воспроизводимую постановку."""
    args = build_parser().parse_args(argv)
    if args.mode == "plot-solutions":
        from solution_trajectories import (
            DEFAULT_INVERSE_RESULTS_ROOT,
            plot_best_solutions,
        )

        output_root = args.trajectory_root or DEFAULT_INVERSE_RESULTS_ROOT
        print("Сценарий: графики прямой задачи для лучших решений")
        saved_graphs = plot_best_solutions(output_root)
        for graph_path in saved_graphs:
            print(f"График сохранён: {graph_path}")
        return 0
    if args.mode == "inverse-z-b5":
        from inverse_optimizer_Z_B5 import run_zb5_cli

        return run_zb5_cli(args)
    if args.mode == "inverse":
        from inverse_optimizer import (
            InverseSearchConfig,
            read_pair_file,
            run_all_compositions_optimization,
            run_inverse_optimization,
            run_triplet_optimization,
            run_pairwise_optimization,
            save_inverse_optimization,
            save_all_compositions_optimization,
            save_triplet_optimization,
            save_pairwise_optimization,
            save_inverse_verification,
            format_final_summary_table,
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
        progress = ConsoleProgressReporter()
        if args.all_compositions:
            if args.powder_c is not None or args.all_pairs or args.pair_file is not None:
                raise SystemExit(
                    "--all-compositions нельзя совмещать с --powder-c, --all-pairs или --pair-file"
                )
            print("Сценарий: полный batch для 1-, 2- и 3-компонентных составов")
            print(
                f"Полный перебор singles={args.single_fast_limit} (27x15); "
                f"Fast DE: pairs={args.fast_pair_limit}, triplets={args.fast_triplet_limit}; "
                f"Точный перебор singles top={args.single_final_top}; "
                f"Final DE: pairs top/stride={args.pair_final_top}/{args.pair_final_stride}, "
                f"triplets top/stride={args.triplet_final_top}/{args.triplet_final_stride}; "
                f"limits pairs/triplets={args.final_pair_limit}/{args.final_triplet_limit}; "
                f"precision top/category={args.precision_top_per_category}"
            )
            batch = run_all_compositions_optimization(
                config=config,
                screen_top_n=args.screen_top_n,
                single_fast_limit=args.single_fast_limit,
                fast_pair_limit=args.fast_pair_limit,
                fast_triplet_limit=args.fast_triplet_limit,
                pair_screen_ranked_limit=args.pair_screen_ranked_limit,
                pair_screen_random_limit=args.pair_screen_random_limit,
                triplet_screen_ranked_limit=args.triplet_screen_ranked_limit,
                triplet_screen_random_limit=args.triplet_screen_random_limit,
                final_pair_limit=args.final_pair_limit,
                final_triplet_limit=args.final_triplet_limit,
                single_final_top=args.single_final_top,
                single_final_stride=args.single_final_stride,
                pair_powder_stride=args.pair_powder_stride,
                pair_final_top=args.pair_final_top,
                pair_final_stride=args.pair_final_stride,
                triplet_final_top=args.triplet_final_top,
                triplet_final_stride=args.triplet_final_stride,
                precision_top_per_category=args.precision_top_per_category,
                progress_callback=progress,
            )
            progress.finish()
            print(
                f"Полный перебор: {len(batch.single_results)} порошков (27x15 на каждый), "
                f"{len(batch.fast_pair_results)} пар, {len(batch.fast_triplet_results)} троек; "
                f"выбрано порошков для комбинаций: {len(batch.screening.top_powders)}"
            )
            print(
                f"Точный перебор singles={len(batch.precision_single_results)}, "
                f"Final DE: pairs={len(batch.final_pair_results)}, "
                f"triplets={len(batch.final_triplet_results)}; "
                f"precision pairs/triplets="
                f"{len(batch.precision_pair_results)}/"
                f"{len(batch.precision_triplet_results)}; "
                f"cache={batch.cache_size}"
            )
            print(f"Общее время: {batch.execution_time_s:.3f} с")
            for candidate, label in (
                (batch.best_single_candidate, "Лучшая однокомпонентная точка"),
                (batch.best_two_candidate, "Лучшая двухкомпонентная точка"),
                (batch.best_three_candidate, "Лучшая трёхкомпонентная точка"),
            ):
                if candidate is None:
                    continue
                result, evaluation = candidate
                names = tuple(result.powder_names) if hasattr(result, "powder_names") else (
                    result.powder_a,
                    result.powder_b,
                )
                fractions = evaluation.fractions or evaluation.point.fractions
                print(
                    f"{label}: "
                    + ", ".join(
                        f"{name}={100.0 * fraction:.2f}%"
                        for name, fraction in zip(names, fractions)
                        if fraction > 1e-12
                    )
                    + f", W_pm={evaluation.point.metrics.get('W_pm_plus20_m3')}"
                )
            print(format_final_summary_table(batch.final_summary_rows()))
            verification = None
            if args.verify_best and batch.best_overall_candidate is not None:
                verification = verify_inverse_best(batch.best_overall_candidate[0])
                print("Проверка повышенной точности: выполнена")
            if not args.no_save:
                from inverse_problem import DEFAULT_INVERSE_RESULTS_ROOT

                output_root = args.output_root or DEFAULT_INVERSE_RESULTS_ROOT
                saved_root = save_all_compositions_optimization(
                    batch,
                    output_root,
                    progress_callback=progress,
                )
                progress.finish()
                print(f"Результаты сохранены: {saved_root}")
                if verification is not None:
                    print(f"Проверка сохранена: {save_inverse_verification(verification, output_root)}")
            return 0
        if args.powder_c is not None:
            if args.all_pairs or args.pair_file is not None:
                raise SystemExit("--powder-c нельзя совмещать с --all-pairs или --pair-file")
            print("Сценарий: трёхкомпонентная обратная задача DE/rand/1/bin")
            print(f"Компоненты: {powder_a} + {powder_b} + {args.powder_c}")
            print(
                "Сетка: "
                f"Delta шаг {config.delta_step_kg_m3:g} кг/м^3, "
                f"omega/q шаг {config.charge_ratio_step:g}, "
                f"массовые доли шаг {config.alpha_step:g}"
            )
            print(
                f"DE: population={config.population_size}, "
                f"generations={config.generations}, workers={config.workers}"
            )
            triplet = run_triplet_optimization(
                powder_a,
                powder_b,
                args.powder_c,
                config,
                progress_callback=progress,
            )
            progress.finish()
            best = triplet.best_feasible or triplet.best_evaluation
            print(f"Останов: {triplet.stop_reason}")
            print(f"Оценок: {len(triplet.evaluations)}; время: {triplet.execution_time_s:.3f} с")
            print(
                "Лучший кандидат: "
                f"Delta={best.delta_kg_m3:g}, omega/q={best.charge_ratio:g}, "
                f"feasible={best.point.feasible}"
            )
            fractions = best.fractions or best.point.fractions
            print(
                "Массовые доли: "
                + ", ".join(
                    f"{name}={100.0 * fraction:.2f}%"
                    for name, fraction in zip(triplet.powder_names, fractions)
                )
            )
            for count, label in (
                (1, "Лучшая однокомпонентная точка"),
                (2, "Лучшая двухкомпонентная точка"),
                (3, "Лучшая трёхкомпонентная точка"),
            ):
                item = {
                    1: triplet.best_single_component_example,
                    2: triplet.best_two_component_example,
                    3: triplet.best_three_component_example,
                }[count]
                if item is not None:
                    item_fractions = item.fractions or item.point.fractions
                    print(
                        f"{label}: "
                        + ", ".join(
                            f"{name}={100.0 * fraction:.2f}%"
                            for name, fraction in zip(triplet.powder_names, item_fractions)
                            if fraction > 1e-12
                        )
                        + f", W_pm={item.point.metrics.get('W_pm_plus20_m3')}"
                    )
            verification = verify_inverse_best(triplet) if args.verify_best else None
            if args.verify_best:
                print("Проверка повышенной точности: выполнена")
            if not args.no_save:
                from inverse_problem import DEFAULT_INVERSE_RESULTS_ROOT

                output_root = args.output_root or DEFAULT_INVERSE_RESULTS_ROOT
                saved_root = save_triplet_optimization(
                    triplet,
                    output_root,
                    progress_callback=progress,
                )
                progress.finish()
                print(f"Результаты сохранены: {saved_root}")
                if verification is not None:
                    print(f"Проверка сохранена: {save_inverse_verification(verification, output_root)}")
            return 0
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
                progress_callback=progress,
            )
            progress.finish()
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
                saved_root = save_pairwise_optimization(
                    batch,
                    output_root,
                    progress_callback=progress,
                )
                progress.finish()
                print(f"Пакетные результаты сохранены: {saved_root}")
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
        result = run_inverse_optimization(
            powder_a,
            powder_b,
            config,
            progress_callback=progress,
        )
        progress.finish()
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
            saved_root = save_inverse_optimization(
                result,
                output_root,
                progress_callback=progress,
            )
            progress.finish()
            print(f"Результаты сохранены: {saved_root}")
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
