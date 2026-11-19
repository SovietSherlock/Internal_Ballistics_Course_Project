"""Прямая обратная задача с дифференциальной эволюцией.

Модуль использует ``DE/rand/1/bin`` из лекции по алгоритмам оптимизации для
поиска состава двухкомпонентного заряда. Дорогая функция цели рассчитывается
через существующий ``run_direct_problem`` сразу в нормальном и горячем
режимах. Дискретные параметры плотности заряжания и относительной массы
заряда декодируются из индексов сетки, а массовая доля компонента оптимизируется
в интервале [0, 1].
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import platform
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

from direct_problem import run_direct_problem
from inverse_problem import (
    DEFAULT_INVERSE_RESULTS_ROOT,
    MixturePoint,
    MixtureSensitivityExperiment,
    SensitivityInputError,
    build_mixture_input,
    evaluate_composition,
)


# ================= НАСТРОЙКИ ОБРАТНОЙ ЗАДАЧИ =================
# Эти значения намеренно находятся в начале модуля: пользователь может
# изменить рабочий диапазон до ручного запуска без поиска параметров в коде.
DELTA_MIN_KG_M3 = 200.0
DELTA_MAX_KG_M3 = 850.0
DELTA_STEP_KG_M3 = 50.0

OMEGA_OVER_Q_MIN = 0.15
OMEGA_OVER_Q_MAX = 0.50
OMEGA_OVER_Q_STEP = 0.05

ALPHA_MIN = 0.0
ALPHA_MAX = 1.0
ALPHA_FINAL_STEP = 0.002

TEMPERATURES_K = (293.15, 323.15)
DEFAULT_WORKERS = 16
DEFAULT_RANDOM_SEED = 17
DEFAULT_DE_POPULATION = 16
DEFAULT_DE_GENERATIONS = 40
DEFAULT_DE_F = 0.6
DEFAULT_DE_CR = 0.8
DEFAULT_DE_STALL_GENERATIONS = 8

TARGET_VELOCITY_M_S = 700.0
MAX_BARREL_LENGTH_M = 7.62
MAX_PRESSURE_MPA = 350.0
MAX_HOT_MUZZLE_PRESSURE_MPA = 100.0
MAX_BURN_POSITION_RATIO = 0.6


def _grid_values(start: float, stop: float, step: float) -> tuple[float, ...]:
    """Сформировать включающую сетку без накопления ошибки float."""
    count = round((stop - start) / step)
    values = tuple(round(start + index * step, 12) for index in range(count + 1))
    if not values or not math.isclose(values[-1], stop, abs_tol=1e-9):
        raise SensitivityInputError("Границы диапазона не согласуются с шагом")
    return values


DEFAULT_DELTA_VALUES = _grid_values(
    DELTA_MIN_KG_M3, DELTA_MAX_KG_M3, DELTA_STEP_KG_M3
)
DEFAULT_CHARGE_RATIO_VALUES = _grid_values(
    OMEGA_OVER_Q_MIN, OMEGA_OVER_Q_MAX, OMEGA_OVER_Q_STEP
)


@dataclass(frozen=True)
class InverseSearchConfig:
    """Параметры ручного запуска оптимизации."""

    delta_min_kg_m3: float = DELTA_MIN_KG_M3
    delta_max_kg_m3: float = DELTA_MAX_KG_M3
    delta_step_kg_m3: float = DELTA_STEP_KG_M3
    charge_ratio_min: float = OMEGA_OVER_Q_MIN
    charge_ratio_max: float = OMEGA_OVER_Q_MAX
    charge_ratio_step: float = OMEGA_OVER_Q_STEP
    alpha_min: float = ALPHA_MIN
    alpha_max: float = ALPHA_MAX
    alpha_step: float = ALPHA_FINAL_STEP
    temperatures_k: tuple[float, ...] = TEMPERATURES_K
    workers: int = DEFAULT_WORKERS
    seed: int = DEFAULT_RANDOM_SEED
    population_size: int = DEFAULT_DE_POPULATION
    generations: int = DEFAULT_DE_GENERATIONS
    differential_weight: float = DEFAULT_DE_F
    crossover_probability: float = DEFAULT_DE_CR
    stall_generations: int = DEFAULT_DE_STALL_GENERATIONS
    n_cells: int = 300
    cfl: float = 0.9
    dt_s: float = 1e-6
    integration_method: str = "rk4"
    steps_max: int = 100_000

    @property
    def delta_values(self) -> tuple[float, ...]:
        """Разрешённые значения Delta."""
        return _grid_values(self.delta_min_kg_m3, self.delta_max_kg_m3, self.delta_step_kg_m3)

    @property
    def charge_ratio_values(self) -> tuple[float, ...]:
        """Разрешённые значения omega/q."""
        return _grid_values(self.charge_ratio_min, self.charge_ratio_max, self.charge_ratio_step)

    def validate(self) -> None:
        """Проверить диапазоны до запуска рабочих процессов."""
        if self.alpha_min < 0 or self.alpha_max > 1 or self.alpha_min >= self.alpha_max:
            raise SensitivityInputError("Диапазон alpha должен находиться внутри [0, 1]")
        if self.alpha_step <= 0 or self.alpha_step > self.alpha_max - self.alpha_min:
            raise SensitivityInputError("Некорректный шаг alpha")
        if not isinstance(self.workers, int) or self.workers <= 0:
            raise SensitivityInputError("workers должен быть положительным целым числом")
        if not isinstance(self.population_size, int) or self.population_size < 4:
            raise SensitivityInputError("population_size должен быть не меньше 4")
        if self.generations <= 0 or self.stall_generations <= 0:
            raise SensitivityInputError("Число поколений должно быть положительным")
        if not 0 < self.differential_weight <= 2:
            raise SensitivityInputError("DE F должен находиться в интервале (0, 2]")
        if not 0 <= self.crossover_probability <= 1:
            raise SensitivityInputError("DE CR должен находиться в интервале [0, 1]")
        if self.temperatures_k != TEMPERATURES_K:
            raise SensitivityInputError("Обратная задача должна использовать два режима T0")
        _ = self.delta_values
        _ = self.charge_ratio_values

    def to_dict(self) -> dict[str, Any]:
        """Сформировать JSON-совместимую конфигурацию запуска."""
        return {
            "Delta_range_kg_m3": [self.delta_min_kg_m3, self.delta_max_kg_m3],
            "Delta_step_kg_m3": self.delta_step_kg_m3,
            "Delta_values_kg_m3": list(self.delta_values),
            "omega_over_q_range": [self.charge_ratio_min, self.charge_ratio_max],
            "omega_over_q_step": self.charge_ratio_step,
            "omega_over_q_values": list(self.charge_ratio_values),
            "alpha_range": [self.alpha_min, self.alpha_max],
            "alpha_final_step": self.alpha_step,
            "temperatures_K": list(self.temperatures_k),
            "workers": self.workers,
            "seed": self.seed,
            "population_size": self.population_size,
            "generations": self.generations,
            "DE_F": self.differential_weight,
            "DE_CR": self.crossover_probability,
            "stall_generations": self.stall_generations,
            "n_cells": self.n_cells,
            "CFL": self.cfl,
            "dt_s": self.dt_s,
            "integration_method": self.integration_method,
        }


@dataclass(frozen=True)
class InverseJob:
    """Сериализуемое задание для одного рабочего процесса."""

    powder_a: str
    powder_b: str
    delta_kg_m3: float
    charge_ratio: float
    alpha: float
    n_cells: int
    cfl: float
    dt_s: float
    integration_method: str
    steps_max: int


def _evaluate_inverse_job(job: InverseJob) -> MixturePoint:
    """Рассчитать одну особь DE в отдельном процессе."""
    experiment = MixtureSensitivityExperiment(
        delta_kg_m3=job.delta_kg_m3,
        charge_ratio=job.charge_ratio,
        n_cells=job.n_cells,
        cfl=job.cfl,
        dt_s=job.dt_s,
        integration_method=job.integration_method,
        steps_max=job.steps_max,
        normal_temperature_k=TEMPERATURES_K[0],
        hot_temperature_k=TEMPERATURES_K[1],
        target_velocity_m_s=TARGET_VELOCITY_M_S,
        max_barrel_length_m=MAX_BARREL_LENGTH_M,
        max_pressure_mpa=MAX_PRESSURE_MPA,
        max_muzzle_pressure_hot_mpa=MAX_HOT_MUZZLE_PRESSURE_MPA,
        max_burn_position_ratio=MAX_BURN_POSITION_RATIO,
        label="inverse_optimization",
    )
    return evaluate_composition(experiment, (job.powder_a, job.powder_b), (job.alpha, 1.0 - job.alpha))


@dataclass
class InverseEvaluation:
    """Оценка одной точки поиска."""

    delta_kg_m3: float
    charge_ratio: float
    alpha: float
    score: float
    violation: float
    point: MixturePoint
    generation: int
    source: str

    def to_row(self, powder_a: str, powder_b: str, best: bool = False) -> dict[str, Any]:
        """Преобразовать оценку в строку таблицы."""
        row = self.point.to_row()
        row.update(
            {
                "powder_a": powder_a,
                "powder_b": powder_b,
                "Delta_kg_m3": self.delta_kg_m3,
                "omega_over_q": self.charge_ratio,
                "alpha": self.alpha,
                "score": self.score,
                "constraint_violation": self.violation,
                "generation": self.generation,
                "source": self.source,
                "best": best,
            }
        )
        return row


@dataclass
class InverseOptimizationResult:
    """Результат DE и последующего локального уточнения."""

    powder_a: str
    powder_b: str
    config: InverseSearchConfig
    evaluations: list[InverseEvaluation]
    history: list[dict[str, Any]]
    best_evaluation: InverseEvaluation
    best_feasible: InverseEvaluation | None
    stop_reason: str
    execution_time_s: float

    def summary(self) -> dict[str, Any]:
        """Краткая сериализуемая сводка."""
        return {
            "powder_a": self.powder_a,
            "powder_b": self.powder_b,
            "config": self.config.to_dict(),
            "stop_reason": self.stop_reason,
            "execution_time_s": self.execution_time_s,
            "evaluations_count": len(self.evaluations),
            "best_evaluation": self.best_evaluation.to_row(self.powder_a, self.powder_b, True),
            "best_feasible": (
                self.best_feasible.to_row(self.powder_a, self.powder_b, True)
                if self.best_feasible
                else None
            ),
        }


def _decode_vector(vector: Sequence[float], config: InverseSearchConfig) -> tuple[float, float, float]:
    """Декодировать вектор DE с дискретными Delta и omega/q."""
    delta_index = min(max(int(round(vector[0])), 0), len(config.delta_values) - 1)
    ratio_index = min(max(int(round(vector[1])), 0), len(config.charge_ratio_values) - 1)
    alpha = min(max(float(vector[2]), config.alpha_min), config.alpha_max)
    alpha = round(round(alpha / config.alpha_step) * config.alpha_step, 12)
    alpha = min(max(alpha, config.alpha_min), config.alpha_max)
    return config.delta_values[delta_index], config.charge_ratio_values[ratio_index], alpha


def _vector_key(decoded: Sequence[float]) -> tuple[float, float, float]:
    """Получить стабильный ключ кэша."""
    return (round(decoded[0], 9), round(decoded[1], 9), round(decoded[2], 9))


def _make_job(
    powder_a: str,
    powder_b: str,
    decoded: Sequence[float],
    config: InverseSearchConfig,
) -> InverseJob:
    return InverseJob(
        powder_a=powder_a,
        powder_b=powder_b,
        delta_kg_m3=decoded[0],
        charge_ratio=decoded[1],
        alpha=decoded[2],
        n_cells=config.n_cells,
        cfl=config.cfl,
        dt_s=config.dt_s,
        integration_method=config.integration_method,
        steps_max=config.steps_max,
    )


def _score_point(point: MixturePoint) -> tuple[float, float]:
    """Рассчитать штрафную функцию и суммарное нарушение ограничений."""
    violations: list[float] = []
    metrics = point.metrics
    limits = (
        (metrics.get("p_max_plus20_mpa"), MAX_PRESSURE_MPA),
        (metrics.get("p_muzzle_plus50_mpa"), MAX_HOT_MUZZLE_PRESSURE_MPA),
        (metrics.get("l_m_plus20_m"), MAX_BARREL_LENGTH_M),
        (metrics.get("eta_e_plus20"), MAX_BURN_POSITION_RATIO),
    )
    for value, limit in limits:
        violations.append(1.0 if value is None else max(0.0, value / limit - 1.0))
    if not point.constraint_flags.get("target_plus20", False):
        violations.append(1.0)
    if not point.constraint_flags.get("target_plus50", False):
        violations.append(1.0)
    violation = sum(value * value for value in violations)
    if point.feasible and metrics.get("W_pm_plus20_m3") is not None:
        return float(metrics["W_pm_plus20_m3"]), violation
    # Большая константа гарантирует приоритет любого допустимого решения над
    # недопустимым, а сумма нарушений помогает DE двигаться к границе области.
    score = 1_000.0 + 100.0 * violation
    if metrics.get("W_pm_plus20_m3") is not None:
        score += float(metrics["W_pm_plus20_m3"])
    return score, violation


def _initial_population(config: InverseSearchConfig) -> list[tuple[float, float, float]]:
    """Создать воспроизводимую начальную популяцию DE."""
    rng = random.Random(config.seed)
    delta_last = len(config.delta_values) - 1
    ratio_last = len(config.charge_ratio_values) - 1
    anchors = [
        (0.0, 0.0, 0.0),
        (float(delta_last), float(ratio_last), 1.0),
        (float(delta_last // 2), float(ratio_last // 2), 0.5),
    ]
    population = anchors[: config.population_size]
    while len(population) < config.population_size:
        population.append(
            (
                rng.uniform(0.0, float(delta_last)),
                rng.uniform(0.0, float(ratio_last)),
                rng.uniform(config.alpha_min, config.alpha_max),
            )
        )
    return population


def _mutate_and_crossover(
    population: Sequence[Sequence[float]],
    target_index: int,
    rng: random.Random,
    config: InverseSearchConfig,
) -> tuple[float, float, float]:
    """Сформировать пробу DE/rand/1/bin."""
    candidates = [index for index in range(len(population)) if index != target_index]
    a_index, b_index, c_index = rng.sample(candidates, 3)
    a, b, c = population[a_index], population[b_index], population[c_index]
    donor = tuple(
        a[index] + config.differential_weight * (b[index] - c[index])
        for index in range(3)
    )
    target = population[target_index]
    forced_index = rng.randrange(3)
    trial = []
    bounds = (
        (0.0, float(len(config.delta_values) - 1)),
        (0.0, float(len(config.charge_ratio_values) - 1)),
        (config.alpha_min, config.alpha_max),
    )
    for index, (low, high) in enumerate(bounds):
        value = donor[index] if index == forced_index or rng.random() < config.crossover_probability else target[index]
        trial.append(min(max(value, low), high))
    return tuple(trial)  # type: ignore[return-value]


def _evaluate_vectors(
    vectors: Sequence[Sequence[float]],
    powder_a: str,
    powder_b: str,
    config: InverseSearchConfig,
    cache: dict[tuple[float, float, float], MixturePoint],
    executor: ProcessPoolExecutor | None,
    generation: int,
    source: str,
) -> list[InverseEvaluation]:
    """Рассчитать пакет проб с устранением дублей и кэшем."""
    decoded = [_decode_vector(vector, config) for vector in vectors]
    missing: dict[tuple[float, float, float], tuple[float, float, float]] = {}
    for item in decoded:
        key = _vector_key(item)
        if key not in cache:
            missing[key] = item

    if missing:
        jobs = [_make_job(powder_a, powder_b, item, config) for item in missing.values()]
        points = list(executor.map(_evaluate_inverse_job, jobs)) if executor else [
            _evaluate_inverse_job(job) for job in jobs
        ]
        cache.update(zip(missing, points))

    evaluations: list[InverseEvaluation] = []
    for item in decoded:
        key = _vector_key(item)
        point = cache[key]
        score, violation = _score_point(point)
        evaluations.append(
            InverseEvaluation(
                delta_kg_m3=item[0],
                charge_ratio=item[1],
                alpha=item[2],
                score=score,
                violation=violation,
                point=point,
                generation=generation,
                source=source,
            )
        )
    return evaluations


def _better(left: InverseEvaluation, right: InverseEvaluation) -> bool:
    """Сравнить две оценки с учётом штрафной функции."""
    return left.score < right.score - 1e-14


def _local_refinement(
    start: InverseEvaluation,
    powder_a: str,
    powder_b: str,
    config: InverseSearchConfig,
    cache: dict[tuple[float, float, float], MixturePoint],
    executor: ProcessPoolExecutor | None,
    evaluations: list[InverseEvaluation],
) -> InverseEvaluation:
    """Выполнить локальное координатное уточнение Хука—Дживса."""
    current = start
    for iteration in range(12):
        delta_index = config.delta_values.index(current.delta_kg_m3)
        ratio_index = config.charge_ratio_values.index(current.charge_ratio)
        candidates: list[tuple[float, float, float]] = []
        for index in (delta_index - 1, delta_index + 1):
            if 0 <= index < len(config.delta_values):
                candidates.append((float(index), float(ratio_index), current.alpha))
        for index in (ratio_index - 1, ratio_index + 1):
            if 0 <= index < len(config.charge_ratio_values):
                candidates.append((float(delta_index), float(index), current.alpha))
        for alpha in (current.alpha - config.alpha_step, current.alpha + config.alpha_step):
            if config.alpha_min <= alpha <= config.alpha_max:
                candidates.append((float(delta_index), float(ratio_index), alpha))
        if not candidates:
            break
        probes = _evaluate_vectors(
            candidates,
            powder_a,
            powder_b,
            config,
            cache,
            executor,
            generation=iteration,
            source="hooke_jeeves",
        )
        evaluations.extend(probes)
        candidate = min(probes, key=lambda item: item.score)
        if _better(candidate, current):
            current = candidate
        else:
            break
    return current


def run_inverse_optimization(
    powder_a: str,
    powder_b: str,
    config: InverseSearchConfig | None = None,
) -> InverseOptimizationResult:
    """Запустить DE/rand/1/bin и локальное уточнение для пары порохов."""
    config = config or InverseSearchConfig()
    config.validate()
    if not powder_a or not powder_b or powder_a == powder_b:
        raise SensitivityInputError("Нужно указать две разные марки пороха")

    started = time.perf_counter()
    cache: dict[tuple[float, float, float], MixturePoint] = {}
    evaluations: list[InverseEvaluation] = []
    history: list[dict[str, Any]] = []
    population = _initial_population(config)
    rng = random.Random(config.seed)
    executor: ProcessPoolExecutor | None = None
    if config.workers > 1:
        executor = ProcessPoolExecutor(max_workers=config.workers)

    try:
        current = _evaluate_vectors(
            population,
            powder_a,
            powder_b,
            config,
            cache,
            executor,
            generation=0,
            source="initial_population",
        )
        evaluations.extend(current)
        global_best = min(current, key=lambda item: item.score)
        best_feasible = min(
            (item for item in current if item.point.feasible),
            key=lambda item: item.score,
            default=None,
        )
        stall = 0

        for generation in range(1, config.generations + 1):
            trials = [
                _mutate_and_crossover(population, index, rng, config)
                for index in range(config.population_size)
            ]
            trial_evaluations = _evaluate_vectors(
                trials,
                powder_a,
                powder_b,
                config,
                cache,
                executor,
                generation=generation,
                source="de_trial",
            )
            evaluations.extend(trial_evaluations)
            next_population: list[tuple[float, float, float]] = []
            next_evaluations: list[InverseEvaluation] = []
            for parent, trial, trial_vector in zip(current, trial_evaluations, trials):
                if _better(trial, parent) or math.isclose(trial.score, parent.score):
                    next_population.append(tuple(trial_vector))
                    next_evaluations.append(trial)
                else:
                    next_population.append(tuple(_encode_evaluation(parent, config)))
                    next_evaluations.append(parent)
            current = next_evaluations
            population = next_population

            generation_best = min(current, key=lambda item: item.score)
            improved = _better(generation_best, global_best)
            if improved:
                global_best = generation_best
                stall = 0
            else:
                stall += 1
            generation_feasible = min(
                (item for item in current if item.point.feasible),
                key=lambda item: item.score,
                default=None,
            )
            if generation_feasible and (
                best_feasible is None or _better(generation_feasible, best_feasible)
            ):
                best_feasible = generation_feasible
            history.append(
                {
                    "generation": generation,
                    "generation_best_score": generation_best.score,
                    "global_best_score": global_best.score,
                    "global_best_feasible": global_best.point.feasible,
                    "best_Delta_kg_m3": global_best.delta_kg_m3,
                    "best_omega_over_q": global_best.charge_ratio,
                    "best_alpha": global_best.alpha,
                    "cache_size": len(cache),
                    "stall_generations": stall,
                }
            )
            if stall >= config.stall_generations:
                break

        global_best = _local_refinement(
            global_best,
            powder_a,
            powder_b,
            config,
            cache,
            executor,
            evaluations,
        )
        if global_best.point.feasible and (
            best_feasible is None or _better(global_best, best_feasible)
        ):
            best_feasible = global_best
        stop_reason = "stall" if history and history[-1]["stall_generations"] >= config.stall_generations else "generations_max"
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    return InverseOptimizationResult(
        powder_a=powder_a,
        powder_b=powder_b,
        config=config,
        evaluations=evaluations,
        history=history,
        best_evaluation=global_best,
        best_feasible=best_feasible,
        stop_reason=stop_reason,
        execution_time_s=time.perf_counter() - started,
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Сохранить строки CSV с объединённым набором полей."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for name in row:
            if name not in fields:
                fields.append(name)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False, default=str),
        encoding="utf-8",
    )


def _write_json_gzip(path: Path, value: Any) -> None:
    with gzip.open(path, "wb", compresslevel=6) as stream:
        stream.write(json.dumps(value, ensure_ascii=False, allow_nan=False, default=str).encode("utf-8"))


def _encode_evaluation(
    evaluation: InverseEvaluation,
    config: InverseSearchConfig,
) -> tuple[float, float, float]:
    """Перевести дискретную оценку обратно в координаты DE."""
    return (
        float(config.delta_values.index(evaluation.delta_kg_m3)),
        float(config.charge_ratio_values.index(evaluation.charge_ratio)),
        evaluation.alpha,
    )


def _save_optimizer_graphs(graphs_dir: Path, result: InverseOptimizationResult) -> None:
    """Сохранить график сходимости DE и расположение найденных решений."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if result.history:
        generations = [row["generation"] for row in result.history]
        scores = [row["global_best_score"] for row in result.history]
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.plot(generations, scores, "o-", color="#2f5393")
        axis.set_xlabel("Поколение DE")
        axis.set_ylabel("Штрафная целевая функция")
        axis.grid(True, linestyle=":")
        figure.tight_layout()
        figure.savefig(graphs_dir / "convergence.png", dpi=160)
        plt.close(figure)

    points = [item for item in result.evaluations if item.point.feasible]
    if points:
        figure, axis = plt.subplots(figsize=(8, 5))
        axis.scatter(
            [item.alpha * 100 for item in points],
            [item.point.metrics["W_pm_plus20_m3"] for item in points],
            c=[item.delta_kg_m3 for item in points],
            cmap="viridis",
        )
        axis.set_xlabel("Доля компонента A, %")
        axis.set_ylabel("W_pm, м³")
        axis.grid(True, linestyle=":")
        figure.tight_layout()
        figure.savefig(graphs_dir / "feasible_solutions.png", dpi=160)
        plt.close(figure)


def save_inverse_optimization(
    result: InverseOptimizationResult,
    output_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
) -> Path:
    """Сохранить таблицы, историю, графики и полные слои лучшего решения."""
    tables_dir = output_root / "Tables"
    graphs_dir = output_root / "Graphs"
    other_dir = output_root / "Other"
    for directory in (tables_dir, graphs_dir, other_dir):
        directory.mkdir(parents=True, exist_ok=True)

    best_id = id(result.best_evaluation)
    rows = [
        evaluation.to_row(
            result.powder_a,
            result.powder_b,
            best=id(evaluation) == best_id,
        )
        for evaluation in result.evaluations
    ]
    _write_csv(tables_dir / "inverse_evaluations.csv", rows)
    _write_csv(tables_dir / "feasible_solutions.csv", [row for row in rows if row["feasible"]])
    _write_csv(tables_dir / "de_history.csv", result.history)
    _write_csv(
        tables_dir / "best_solutions.csv",
        [result.best_evaluation.to_row(result.powder_a, result.powder_b, True)],
    )

    _write_json(
        other_dir / "inverse_run_metadata.json",
        {
            "python_version": sys.version,
            "platform": platform.platform(),
            "powder_a": result.powder_a,
            "powder_b": result.powder_b,
            "workers": result.config.workers,
            "seed": result.config.seed,
            "config": result.config.to_dict(),
        },
    )
    _write_json(other_dir / "best_solution.json", result.summary())
    (other_dir / "inverse_run.log").write_text(
        "\n".join(
            [
                f"powder_a={result.powder_a}",
                f"powder_b={result.powder_b}",
                f"stop_reason={result.stop_reason}",
                f"execution_time_s={result.execution_time_s}",
                f"evaluations={len(result.evaluations)}",
                f"best_feasible={result.best_feasible is not None}",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Полные слои сохраняются только для лучшего найденного кандидата.
    best_point = result.best_evaluation.point
    experiment = MixtureSensitivityExperiment(
        delta_kg_m3=result.best_evaluation.delta_kg_m3,
        charge_ratio=result.best_evaluation.charge_ratio,
        n_cells=result.config.n_cells,
        cfl=result.config.cfl,
        dt_s=result.config.dt_s,
        integration_method=result.config.integration_method,
        steps_max=result.config.steps_max,
        label="inverse_best",
    )
    for temperature in result.config.temperatures_k:
        data = build_mixture_input(
            experiment,
            (result.powder_a, result.powder_b),
            best_point.fractions,
            temperature,
        )
        direct_result = run_direct_problem(data)
        temperature_label = "normal" if temperature == result.config.temperatures_k[0] else "hot"
        _write_json_gzip(
            other_dir / f"best_layers_{temperature_label}.json.gz",
            direct_result.to_dict(include_layers=True),
        )

    _save_optimizer_graphs(graphs_dir, result)
    return output_root


def verify_inverse_best(
    result: InverseOptimizationResult,
    n_cells: int = 600,
    dt_s: float = 5e-7,
) -> dict[str, Any]:
    """Повторить лучшее решение с повышенной точностью."""
    if not isinstance(n_cells, int) or n_cells <= result.config.n_cells:
        raise SensitivityInputError("n_cells проверки должен быть больше стандартного")
    if not math.isfinite(dt_s) or dt_s <= 0 or dt_s >= result.config.dt_s:
        raise SensitivityInputError("dt_s проверки должен быть меньше стандартного")

    best = result.best_feasible or result.best_evaluation
    experiment = MixtureSensitivityExperiment(
        delta_kg_m3=best.delta_kg_m3,
        charge_ratio=best.charge_ratio,
        n_cells=n_cells,
        cfl=result.config.cfl,
        dt_s=dt_s,
        integration_method=result.config.integration_method,
        steps_max=result.config.steps_max,
        label="inverse_high_accuracy",
    )
    point = evaluate_composition(
        experiment,
        (result.powder_a, result.powder_b),
        best.point.fractions,
    )
    return {
        "powder_a": result.powder_a,
        "powder_b": result.powder_b,
        "fractions": list(best.point.fractions),
        "Delta_kg_m3": best.delta_kg_m3,
        "omega_over_q": best.charge_ratio,
        "n_cells": n_cells,
        "dt_s": dt_s,
        "feasible": point.feasible,
        "metrics": point.metrics,
        "margins": point.margins,
        "diagnostics": point.diagnostics,
    }


def save_inverse_verification(
    verification: Mapping[str, Any],
    output_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
) -> Path:
    """Сохранить результат проверки лучшего решения."""
    other_dir = output_root / "Other"
    other_dir.mkdir(parents=True, exist_ok=True)
    path = other_dir / "inverse_high_accuracy_best.json"
    _write_json(path, verification)
    return path
