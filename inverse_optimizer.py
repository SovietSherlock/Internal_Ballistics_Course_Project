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
import threading
import time
from concurrent.futures import Executor, ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, replace
from itertools import combinations
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

ProgressCallback = Callable[[str, int, int, Mapping[str, Any]], None]


def _notify_progress(
    callback: ProgressCallback | None,
    stage: str,
    current: int,
    total: int,
    details: Mapping[str, Any] | None = None,
) -> None:
    """Передать событие прогресса в консольный или тестовый обработчик."""
    if callback is not None:
        callback(stage, current, total, details or {})

from direct_problem import run_direct_problem
from pyballistics import get_powder_names
from inverse_problem import (
    DEFAULT_INVERSE_RESULTS_ROOT,
    InversePhysicsConfig,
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
DELTA_STEP_KG_M3 = 25.0

OMEGA_OVER_Q_MIN = 0.075
OMEGA_OVER_Q_MAX = 0.425
OMEGA_OVER_Q_STEP = 0.025

ALPHA_MIN = 0.0
ALPHA_MAX = 1.0
ALPHA_FINAL_STEP = 0.002

TEMPERATURES_K = (223.15, 293.15, 323.15)
DEFAULT_WORKERS = 16
DEFAULT_RANDOM_SEED = 17
DEFAULT_DE_POPULATION = 16
DEFAULT_DE_GENERATIONS = 40
DEFAULT_DE_F = 0.6
DEFAULT_DE_CR = 0.8
DEFAULT_DE_STALL_GENERATIONS = 8
DEFAULT_SCREEN_TOP_POWDERS = 25
DEFAULT_FAST_PAIR_LIMIT = 50
DEFAULT_FINAL_PAIR_LIMIT = 10
SCREENING_N_CELLS = 120
SCREENING_DT_S = 2e-6
FAST_ALPHA_STEP = 0.025
FAST_POPULATION = 12
FAST_GENERATIONS = 15
FAST_STALL_GENERATIONS = 4
DEFAULT_SINGLE_FAST_LIMIT = 10
DEFAULT_PAIR_SCREEN_RANKED_LIMIT = 40
DEFAULT_PAIR_SCREEN_RANDOM_LIMIT = 10
DEFAULT_TRIPLET_SCREEN_RANKED_LIMIT = 80
DEFAULT_TRIPLET_SCREEN_RANDOM_LIMIT = 20
DEFAULT_FAST_TRIPLET_LIMIT = (
    DEFAULT_TRIPLET_SCREEN_RANKED_LIMIT + DEFAULT_TRIPLET_SCREEN_RANDOM_LIMIT
)

# Параметры batch-конвейера W_pm. Для чистых порохов используется полный
# перебор базовой сетки 27x15 и полный перебор точной локальной сетки пяти
# лучших составов. Параметр ``DEFAULT_SINGLE_FINAL_TOP`` сохранён в API и CLI
# как число лучших монозарядов для финального уточнения.
DEFAULT_SINGLE_FINAL_TOP = 5
DEFAULT_SINGLE_FINAL_STRIDE = 17
DEFAULT_PAIR_POWDER_STRIDE = 4
DEFAULT_PAIR_FINAL_TOP = 45
DEFAULT_PAIR_FINAL_STRIDE = 17
DEFAULT_TRIPLET_FINAL_TOP = 135
DEFAULT_TRIPLET_FINAL_STRIDE = 33
DEFAULT_BATCH_SINGLE_FAST_LIMIT = 102
DEFAULT_BATCH_PAIR_FAST_LIMIT = 300
DEFAULT_BATCH_TRIPLET_FAST_LIMIT = 2300
DEFAULT_BATCH_PAIR_FINAL_LIMIT = 60
DEFAULT_BATCH_TRIPLET_FINAL_LIMIT = 200
PRECISION_TOP_PER_CATEGORY = 3
PRECISION_DELTA_STEP_KG_M3 = 1.0
PRECISION_CHARGE_RATIO_STEP = 0.002
PRECISION_DELTA_RADIUS_KG_M3 = 25.0
PRECISION_CHARGE_RATIO_RADIUS = 0.025
W_PM_ALGORITHM_VERSION = "w_pm_exhaustive_single_grid_with_precision_v2"
W_PM_LOG_FORMAT_VERSION = "functional_stages_v2"

# Фиксированные точки состава для дешёвого screening пар и троек. Граничные
# точки сохраняются намеренно: текущая постановка допускает нулевую долю
# компонента, а общий кэш может переиспользовать такие расчёты между этапами.
PAIR_SCREEN_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
TRIPLET_SCREEN_FRACTIONS = (
    (1.0, 0.0, 0.0),
    (0.0, 1.0, 0.0),
    (0.0, 0.0, 1.0),
    (0.5, 0.5, 0.0),
    (0.5, 0.0, 0.5),
    (0.0, 0.5, 0.5),
    (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0),
    (0.5, 0.25, 0.25),
    (0.25, 0.5, 0.25),
    (0.25, 0.25, 0.5),
)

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
    screening_n_cells: int = SCREENING_N_CELLS
    screening_dt_s: float = SCREENING_DT_S
    # Одна физическая конфигурация передаётся во все рабочие процессы,
    # сериализуется в метаданные и участвует в ключах общего кэша.
    physics: InversePhysicsConfig = field(default_factory=InversePhysicsConfig.engineering)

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
        if not isinstance(self.screening_n_cells, int) or self.screening_n_cells <= 0:
            raise SensitivityInputError("screening_n_cells должен быть положительным целым числом")
        if not math.isfinite(self.screening_dt_s) or self.screening_dt_s <= 0:
            raise SensitivityInputError("screening_dt_s должен быть положительным числом")
        if self.temperatures_k != TEMPERATURES_K:
            raise SensitivityInputError(
                "Обратная задача должна использовать режимы −50, +20 и +50 °C"
            )
        physics_issues = self.physics.validate()
        if physics_issues:
            raise SensitivityInputError("; ".join(physics_issues))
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
            "alpha_step": self.alpha_step,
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
            "screening_n_cells": self.screening_n_cells,
            "screening_dt_s": self.screening_dt_s,
            "physics": self.physics.to_dict(),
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
    physics: InversePhysicsConfig = field(default_factory=InversePhysicsConfig.engineering)
    powder_c: str | None = None
    beta: float = 0.0


def _normalize_triplet_fractions(
    alpha: float,
    beta: float,
) -> tuple[float, float, float]:
    """Нормализовать две координаты тройки перед прямым расчётом.

    DE работает с вещественными координатами, поэтому даже после декодирования
    на дискретную сетку выражение ``1 - alpha - beta`` может получить малую
    отрицательную погрешность. Рабочий процесс должен получать строго
    допустимый контракт ``build_mixture_input``.
    """
    values = [float(alpha), float(beta)]
    if any(not math.isfinite(value) for value in values):
        raise SensitivityInputError("Массовые доли тройки должны быть конечными числами")
    values = [min(max(value, 0.0), 1.0) for value in values]
    total = values[0] + values[1]
    if total > 1.0:
        values = [value / total for value in values]
    third = max(0.0, 1.0 - values[0] - values[1])
    fractions = [values[0], values[1], third]
    total = sum(fractions)
    if total <= 0.0:
        return (0.0, 0.0, 1.0)
    fractions = [value / total for value in fractions]
    # Избежать накопления ошибки в сумме после нормализации.
    fractions[2] = 1.0 - fractions[0] - fractions[1]
    fractions[2] = min(max(fractions[2], 0.0), 1.0)
    return tuple(fractions)  # type: ignore[return-value]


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
        cold_temperature_k=TEMPERATURES_K[0],
        normal_temperature_k=TEMPERATURES_K[1],
        hot_temperature_k=TEMPERATURES_K[2],
        target_velocity_m_s=TARGET_VELOCITY_M_S,
        max_barrel_length_m=MAX_BARREL_LENGTH_M,
        max_pressure_mpa=MAX_PRESSURE_MPA,
        max_muzzle_pressure_hot_mpa=MAX_HOT_MUZZLE_PRESSURE_MPA,
        max_burn_position_ratio=MAX_BURN_POSITION_RATIO,
        physics=job.physics,
        label="inverse_optimization",
    )
    if job.powder_c is None:
        names = (job.powder_a, job.powder_b)
        fractions = (job.alpha, 1.0 - job.alpha)
    else:
        names = (job.powder_a, job.powder_b, job.powder_c)
        fractions = _normalize_triplet_fractions(job.alpha, job.beta)
    return evaluate_composition(experiment, names, fractions)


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
    fractions: tuple[float, ...] = ()

    def to_row(
        self,
        powder_a: str,
        powder_b: str,
        best: bool = False,
        component_names: Sequence[str] | None = None,
    ) -> dict[str, Any]:
        """Преобразовать оценку в строку таблицы."""
        row = self.point.to_row()
        names = tuple(component_names or (powder_a, powder_b))
        row.update(
            {
                "powder_a": names[0],
                "powder_b": names[1],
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
        for index, name in enumerate(names[2:], start=3):
            row[f"powder_{chr(ord('a') + index - 1)}"] = name
        fractions = self.fractions or self.point.fractions
        row["mass_fractions"] = list(fractions)
        row["mass_percentages"] = [100.0 * value for value in fractions]
        return row


@dataclass(frozen=True)
class OptimizationSnapshot:
    """Состояние лучшего найденного решения на одном этапе DE."""

    generation: int
    phase: str
    evaluation: InverseEvaluation

    def to_row(self, powder_a: str, powder_b: str) -> dict[str, Any]:
        """Преобразовать снимок в строку таблицы динамики."""
        row = self.evaluation.to_row(powder_a, powder_b, True)
        row.update({"snapshot_phase": self.phase, "snapshot_generation": self.generation})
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
    progression_snapshots: list[OptimizationSnapshot] = field(default_factory=list, repr=False)
    evaluation_cache: dict[tuple[Any, ...], MixturePoint] = field(
        default_factory=dict,
        repr=False,
    )

    @property
    def best_two_component(self) -> InverseEvaluation | None:
        """Лучшее допустимое решение с двумя положительными долями."""
        return _best_two_component_evaluation(self)

    @property
    def best_single_component(self) -> InverseEvaluation | None:
        """Лучшее допустимое решение с одной положительной долей."""
        return _best_category_evaluation(self, 1)

    @property
    def best_two_component_example(self) -> InverseEvaluation | None:
        """Лучшее допустимое или расчётное внутреннее решение смеси."""
        return _best_two_component_example(self)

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
            "best_two_component": (
                _best_two_component_evaluation(self).to_row(
                    self.powder_a,
                    self.powder_b,
                    True,
                )
                if _best_two_component_evaluation(self)
                else None
            ),
            "best_single_component": (
                _best_category_evaluation(self, 1).to_row(
                    self.powder_a,
                    self.powder_b,
                    True,
                )
                if _best_category_evaluation(self, 1)
                else None
            ),
            "best_two_component_example": (
                _best_two_component_example(self).to_row(
                    self.powder_a,
                    self.powder_b,
                    True,
                )
                if _best_two_component_example(self)
                else None
            ),
            "progression": [
                snapshot.to_row(self.powder_a, self.powder_b)
                for snapshot in self.progression_snapshots
            ],
        }


@dataclass
class TripletOptimizationResult:
    """Результат DE для трёх фиксированных компонентов."""

    powder_names: tuple[str, str, str]
    config: InverseSearchConfig
    evaluations: list[InverseEvaluation]
    history: list[dict[str, Any]]
    best_evaluation: InverseEvaluation
    best_feasible: InverseEvaluation | None
    stop_reason: str
    execution_time_s: float
    progression_snapshots: list[OptimizationSnapshot] = field(default_factory=list, repr=False)
    evaluation_cache: dict[tuple[Any, ...], MixturePoint] = field(
        default_factory=dict,
        repr=False,
    )

    @property
    def powder_a(self) -> str:
        """Первый компонент для совместимости с парными отчётами."""
        return self.powder_names[0]

    @property
    def powder_b(self) -> str:
        """Второй компонент для совместимости с парными отчётами."""
        return self.powder_names[1]

    @property
    def powder_c(self) -> str:
        """Третий компонент."""
        return self.powder_names[2]

    @property
    def best_single_component(self) -> InverseEvaluation | None:
        """Лучшее допустимое чистое решение среди трёх компонентов."""
        return _best_category_evaluation(self, 1)

    @property
    def best_two_component(self) -> InverseEvaluation | None:
        """Лучшая допустимая смесь ровно из двух компонентов."""
        return _best_category_evaluation(self, 2)

    @property
    def best_three_component(self) -> InverseEvaluation | None:
        """Лучшая допустимая смесь с тремя положительными долями."""
        return _best_category_evaluation(self, 3)

    @property
    def best_single_component_example(self) -> InverseEvaluation | None:
        """Лучшее чистое решение или расчётный пример."""
        return _best_category_example(self, 1)

    @property
    def best_two_component_example(self) -> InverseEvaluation | None:
        """Лучшая двухкомпонентная точка или расчётный пример."""
        return _best_category_example(self, 2)

    @property
    def best_three_component_example(self) -> InverseEvaluation | None:
        """Лучшая трёхкомпонентная точка или расчётный пример."""
        return _best_category_example(self, 3)

    def summary(self) -> dict[str, Any]:
        """Сформировать JSON-совместимую сводку тройки."""
        names = self.powder_names
        return {
            "powder_names": list(names),
            "config": self.config.to_dict(),
            "stop_reason": self.stop_reason,
            "execution_time_s": self.execution_time_s,
            "evaluations_count": len(self.evaluations),
            "best_evaluation": self.best_evaluation.to_row(
                names[0], names[1], True, component_names=names
            ),
            "best_feasible": (
                self.best_feasible.to_row(names[0], names[1], True, component_names=names)
                if self.best_feasible
                else None
            ),
            "best_single_component": _category_summary(self, 1),
            "best_two_component": _category_summary(self, 2),
            "best_three_component": _category_summary(self, 3),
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
        physics=config.physics,
    )


def _decode_triplet_vector(
    vector: Sequence[float],
    config: InverseSearchConfig,
) -> tuple[float, float, tuple[float, float, float]]:
    """Декодировать DE-вектор трёхкомпонентного состава."""
    delta_index = min(max(int(round(vector[0])), 0), len(config.delta_values) - 1)
    ratio_index = min(max(int(round(vector[1])), 0), len(config.charge_ratio_values) - 1)
    units = round(1.0 / config.alpha_step)
    first = min(max(float(vector[2]), 0.0), 1.0)
    second = min(max(float(vector[3]), 0.0), 1.0)
    if first + second > 1.0:
        scale = 1.0 / (first + second)
        first *= scale
        second *= scale
    first_units = int(round(first * units))
    second_units = int(round(second * units))
    while first_units + second_units > units:
        if first_units >= second_units and first_units > 0:
            first_units -= 1
        elif second_units > 0:
            second_units -= 1
        else:
            break
    fractions = _normalize_triplet_fractions(
        first_units / units,
        second_units / units,
    )
    return config.delta_values[delta_index], config.charge_ratio_values[ratio_index], fractions


def _make_triplet_job(
    component_names: Sequence[str],
    fractions: Sequence[float],
    delta_kg_m3: float,
    charge_ratio: float,
    config: InverseSearchConfig,
) -> InverseJob:
    """Сформировать сериализуемое задание для трёхкомпонентного состава."""
    names = tuple(component_names)
    values = tuple(float(value) for value in fractions)
    if len(names) != 3 or len(values) != 3:
        raise SensitivityInputError("Для тройки нужны ровно три компонента и три доли")
    values = _normalize_triplet_fractions(values[0], values[1])
    return InverseJob(
        powder_a=names[0],
        powder_b=names[1],
        delta_kg_m3=delta_kg_m3,
        charge_ratio=charge_ratio,
        alpha=values[0],
        n_cells=config.n_cells,
        cfl=config.cfl,
        dt_s=config.dt_s,
        integration_method=config.integration_method,
        steps_max=config.steps_max,
        physics=config.physics,
        powder_c=names[2],
        beta=values[1],
    )


def _score_point(point: MixturePoint) -> tuple[float, float]:
    """Рассчитать штрафную функцию и суммарное нарушение ограничений."""
    violations: list[float] = []
    metrics = point.metrics
    limits = (
        (metrics.get("p_m_max_plus20_mpa"), MAX_PRESSURE_MPA),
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


def _initial_population(
    config: InverseSearchConfig,
    fixed_alpha: float | None = None,
) -> list[tuple[float, float, float]]:
    """Создать воспроизводимую начальную популяцию DE."""
    rng = random.Random(config.seed)
    delta_last = len(config.delta_values) - 1
    ratio_last = len(config.charge_ratio_values) - 1
    alpha = fixed_alpha
    anchors = [
        (0.0, 0.0, config.alpha_min if alpha is None else alpha),
        (float(delta_last), float(ratio_last), config.alpha_max if alpha is None else alpha),
        (float(delta_last // 2), float(ratio_last // 2), 0.5 if alpha is None else alpha),
    ]
    population = anchors[: config.population_size]
    while len(population) < config.population_size:
        population.append(
            (
                rng.uniform(0.0, float(delta_last)),
                rng.uniform(0.0, float(ratio_last)),
                alpha if fixed_alpha is not None else rng.uniform(config.alpha_min, config.alpha_max),
            )
        )
    return population


def _mutate_and_crossover(
    population: Sequence[Sequence[float]],
    target_index: int,
    rng: random.Random,
    config: InverseSearchConfig,
    fixed_alpha: float | None = None,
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
        (fixed_alpha, fixed_alpha)
        if fixed_alpha is not None
        else (config.alpha_min, config.alpha_max),
    )
    for index, (low, high) in enumerate(bounds):
        value = donor[index] if index == forced_index or rng.random() < config.crossover_probability else target[index]
        trial.append(min(max(value, low), high))
    return tuple(trial)  # type: ignore[return-value]


def _evaluation_cache_key(
    powder_a: str,
    powder_b: str,
    decoded: Sequence[float],
    config: InverseSearchConfig,
) -> tuple[Any, ...]:
    """Сформировать канонический ключ общего кэша между парами."""
    alpha = decoded[2]
    fractions = ((powder_a, alpha), (powder_b, 1.0 - alpha))
    active = tuple(
        sorted((name, round(fraction, 12)) for name, fraction in fractions if fraction > 1e-12)
    )
    return (
        active,
        round(decoded[0], 9),
        round(decoded[1], 9),
        config.n_cells,
        round(config.cfl, 9),
        round(config.dt_s, 12),
        config.integration_method,
        config.steps_max,
        tuple(round(value, 6) for value in TEMPERATURES_K),
        config.physics.signature(),
    )


def _canonicalize_point(
    point: MixturePoint,
    powder_a: str,
    powder_b: str,
    decoded: Sequence[float],
) -> MixturePoint:
    """Сохранить точку в кэше с каноническим порядком компонентов."""
    alpha = decoded[2]
    fractions_by_name = {powder_a: alpha, powder_b: 1.0 - alpha}
    names = tuple(sorted(fractions_by_name))
    fractions = tuple(fractions_by_name[name] for name in names)
    total_charge = sum(point.masses_kg)
    return replace(
        point,
        component_names=names,
        fractions=fractions,
        masses_kg=tuple(total_charge * fraction for fraction in fractions),
    )


def _adapt_cached_point(
    point: MixturePoint,
    powder_a: str,
    powder_b: str,
    decoded: Sequence[float],
) -> MixturePoint:
    """Вернуть закэшированную точку в порядке текущей пары."""
    alpha = decoded[2]
    total_charge = sum(point.masses_kg)
    return replace(
        point,
        component_names=(powder_a, powder_b),
        fractions=(alpha, 1.0 - alpha),
        masses_kg=(total_charge * alpha, total_charge * (1.0 - alpha)),
    )


def _evaluate_vectors(
    vectors: Sequence[Sequence[float]],
    powder_a: str,
    powder_b: str,
    config: InverseSearchConfig,
    cache: dict[tuple[Any, ...], MixturePoint],
    executor: Executor | None,
    generation: int,
    source: str,
    cache_lock: threading.Lock | None = None,
) -> list[InverseEvaluation]:
    """Рассчитать пакет проб с устранением дублей и кэшем."""
    decoded = [_decode_vector(vector, config) for vector in vectors]
    missing: dict[tuple[Any, ...], tuple[float, ...]] = {}
    for item in decoded:
        key = _evaluation_cache_key(powder_a, powder_b, item, config)
        if cache_lock:
            with cache_lock:
                present = key in cache
        else:
            present = key in cache
        if not present:
            missing[key] = item

    if missing:
        jobs = [_make_job(powder_a, powder_b, item, config) for item in missing.values()]
        if executor:
            futures = [executor.submit(_evaluate_inverse_job, job) for job in jobs]
            points = [future.result() for future in futures]
        else:
            points = [_evaluate_inverse_job(job) for job in jobs]
        canonical_points = [
            _canonicalize_point(point, powder_a, powder_b, item)
            for point, item in zip(points, missing.values())
        ]
        if cache_lock:
            with cache_lock:
                cache.update(zip(missing, canonical_points))
        else:
            cache.update(zip(missing, canonical_points))

    evaluations: list[InverseEvaluation] = []
    for item in decoded:
        key = _evaluation_cache_key(powder_a, powder_b, item, config)
        if cache_lock:
            with cache_lock:
                cached_point = cache[key]
        else:
            cached_point = cache[key]
        point = _adapt_cached_point(cached_point, powder_a, powder_b, item)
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
                fractions=(item[2], 1.0 - item[2]) if len(item) > 2 else point.fractions,
            )
        )
    return evaluations


def _run_single_full_grid(
    powder_name: str,
    reference_powder: str,
    config: InverseSearchConfig,
    *,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
    source: str,
) -> InverseOptimizationResult:
    """Полностью перебрать сетку Delta/omega/q для чистого пороха.

    ``reference_powder`` нужен только для совместимости с общим контрактом
    парной оценки: массовая доля первого компонента фиксирована равной 1.
    Поэтому в этой функции нет ни случайной популяции, ни DE-мутаций.
    """
    started = time.perf_counter()
    config.validate()
    vectors = [
        (float(delta_index), float(ratio_index), 1.0)
        for delta_index in range(len(config.delta_values))
        for ratio_index in range(len(config.charge_ratio_values))
    ]
    evaluations = _evaluate_vectors(
        vectors,
        powder_name,
        reference_powder,
        config,
        cache,
        executor,
        generation=0,
        source=source,
        cache_lock=cache_lock,
    )
    best = min(evaluations, key=lambda item: item.score)
    feasible = min(
        (item for item in evaluations if item.point.feasible),
        key=lambda item: item.score,
        default=None,
    )
    return InverseOptimizationResult(
        powder_a=powder_name,
        powder_b=reference_powder,
        config=config,
        evaluations=evaluations,
        history=[],
        best_evaluation=best,
        best_feasible=feasible,
        stop_reason="full_grid",
        execution_time_s=time.perf_counter() - started,
        progression_snapshots=[
            OptimizationSnapshot(0, source, best),
        ],
        evaluation_cache=cache,
    )


def _multicomponent_cache_key(
    component_names: Sequence[str],
    fractions: Sequence[float],
    delta_kg_m3: float,
    charge_ratio: float,
    config: InverseSearchConfig,
) -> tuple[Any, ...]:
    """Сформировать канонический ключ кэша для любого состава."""
    active = tuple(
        sorted(
            (name, round(float(fraction), 12))
            for name, fraction in zip(component_names, fractions)
            if fraction > 1e-12
        )
    )
    return (
        active,
        round(delta_kg_m3, 9),
        round(charge_ratio, 9),
        config.n_cells,
        round(config.cfl, 9),
        round(config.dt_s, 12),
        config.integration_method,
        config.steps_max,
        tuple(round(value, 6) for value in TEMPERATURES_K),
        config.physics.signature(),
    )


def _canonicalize_multicomponent_point(
    point: MixturePoint,
    component_names: Sequence[str],
    fractions: Sequence[float],
) -> MixturePoint:
    """Сохранить многокомпонентную точку в каноническом порядке."""
    values = tuple(float(fraction) for fraction in fractions)
    if len(values) == 3:
        values = _normalize_triplet_fractions(values[0], values[1])
    fractions_by_name = {
        name: fraction for name, fraction in zip(component_names, values)
    }
    names = tuple(sorted(fractions_by_name))
    canonical_fractions = tuple(fractions_by_name[name] for name in names)
    total_charge = sum(point.masses_kg)
    return replace(
        point,
        component_names=names,
        fractions=canonical_fractions,
        masses_kg=tuple(total_charge * fraction for fraction in canonical_fractions),
    )


def _adapt_multicomponent_point(
    point: MixturePoint,
    component_names: Sequence[str],
    fractions: Sequence[float],
) -> MixturePoint:
    """Вернуть закэшированную точку в порядке текущего состава."""
    total_charge = sum(point.masses_kg)
    values = tuple(float(fraction) for fraction in fractions)
    if len(values) == 3:
        values = _normalize_triplet_fractions(values[0], values[1])
    return replace(
        point,
        component_names=tuple(component_names),
        fractions=values,
        masses_kg=tuple(total_charge * fraction for fraction in values),
    )


def _evaluate_triplet_vectors(
    vectors: Sequence[Sequence[float]],
    component_names: Sequence[str],
    config: InverseSearchConfig,
    cache: dict[tuple[Any, ...], MixturePoint],
    executor: Executor | None,
    generation: int,
    source: str,
    cache_lock: threading.Lock | None = None,
) -> list[InverseEvaluation]:
    """Рассчитать пакет DE-проб для трёхкомпонентного состава."""
    names = tuple(component_names)
    if len(names) != 3:
        raise SensitivityInputError("Для трёхкомпонентной оптимизации нужны три марки")
    decoded = [_decode_triplet_vector(vector, config) for vector in vectors]
    missing: dict[tuple[Any, ...], tuple[float, float, float]] = {}
    for delta, ratio, fractions in decoded:
        key = _multicomponent_cache_key(names, fractions, delta, ratio, config)
        present = key in cache if cache_lock is None else _cache_contains(cache, key, cache_lock)
        if not present:
            missing[key] = (delta, ratio, *fractions)

    if missing:
        jobs = [
            _make_triplet_job(names, item[2:], item[0], item[1], config)
            for item in missing.values()
        ]
        if executor:
            futures = [executor.submit(_evaluate_inverse_job, job) for job in jobs]
            points = [future.result() for future in futures]
        else:
            points = [_evaluate_inverse_job(job) for job in jobs]
        canonical_points = [
            _canonicalize_multicomponent_point(point, names, item[2:])
            for point, item in zip(points, missing.values())
        ]
        if cache_lock:
            with cache_lock:
                cache.update(zip(missing, canonical_points))
        else:
            cache.update(zip(missing, canonical_points))

    evaluations: list[InverseEvaluation] = []
    for delta, ratio, fractions in decoded:
        key = _multicomponent_cache_key(names, fractions, delta, ratio, config)
        cached_point = cache[key] if cache_lock is None else _cache_get(cache, key, cache_lock)
        point = _adapt_multicomponent_point(cached_point, names, fractions)
        score, violation = _score_point(point)
        evaluations.append(
            InverseEvaluation(
                delta_kg_m3=delta,
                charge_ratio=ratio,
                alpha=fractions[0],
                score=score,
                violation=violation,
                point=point,
                generation=generation,
                source=source,
                fractions=fractions,
            )
        )
    return evaluations


def _cache_contains(
    cache: Mapping[tuple[Any, ...], MixturePoint],
    key: tuple[Any, ...],
    lock: threading.Lock,
) -> bool:
    """Проверить наличие ключа под общим lock."""
    with lock:
        return key in cache


def _cache_get(
    cache: Mapping[tuple[Any, ...], MixturePoint],
    key: tuple[Any, ...],
    lock: threading.Lock,
) -> MixturePoint:
    """Получить точку из общего кэша под lock."""
    with lock:
        return cache[key]


def _better(left: InverseEvaluation, right: InverseEvaluation) -> bool:
    """Сравнить две оценки с учётом штрафной функции."""
    return left.score < right.score - 1e-14


def _local_refinement(
    start: InverseEvaluation,
    powder_a: str,
    powder_b: str,
    config: InverseSearchConfig,
    cache: dict[tuple[Any, ...], MixturePoint],
    executor: Executor | None,
    evaluations: list[InverseEvaluation],
    cache_lock: threading.Lock | None = None,
    fixed_alpha: float | None = None,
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
        if fixed_alpha is None:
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
            cache_lock=cache_lock,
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
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
    fixed_alpha: float | None = None,
) -> InverseOptimizationResult:
    """Запустить DE/rand/1/bin и локальное уточнение для пары порохов.

    ``executor`` и ``cache`` можно передать из пакетного запуска. Тогда все
    пары используют один процессный пул и общий кэш прямых расчётов.
    """
    config = config or InverseSearchConfig()
    config.validate()
    if not powder_a or not powder_b or powder_a == powder_b:
        raise SensitivityInputError("Нужно указать две разные марки пороха")
    if fixed_alpha is not None and not 0.0 <= fixed_alpha <= 1.0:
        raise SensitivityInputError("Фиксированная массовая доля должна находиться в [0, 1]")

    started = time.perf_counter()
    shared_cache = cache if cache is not None else {}
    owns_executor = executor is None and config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=config.workers) if owns_executor else executor
    )
    shared_cache_lock = cache_lock or threading.Lock()
    evaluations: list[InverseEvaluation] = []
    history: list[dict[str, Any]] = []
    population = _initial_population(config, fixed_alpha=fixed_alpha)
    rng = random.Random(config.seed)

    try:
        current = _evaluate_vectors(
            population,
            powder_a,
            powder_b,
            config,
            shared_cache,
            worker_executor,
            generation=0,
            source="initial_population",
            cache_lock=shared_cache_lock,
        )
        evaluations.extend(current)
        global_best = min(current, key=lambda item: item.score)
        best_feasible = min(
            (item for item in current if item.point.feasible),
            key=lambda item: item.score,
            default=None,
        )
        progression_snapshots = [
            OptimizationSnapshot(
                generation=0,
                phase="initial_population",
                evaluation=global_best,
            )
        ]
        stall = 0

        for generation in range(1, config.generations + 1):
            trials = [
                _mutate_and_crossover(
                    population,
                    index,
                    rng,
                    config,
                    fixed_alpha=fixed_alpha,
                )
                for index in range(config.population_size)
            ]
            trial_evaluations = _evaluate_vectors(
                trials,
                powder_a,
                powder_b,
                config,
                shared_cache,
                worker_executor,
                generation=generation,
                source="de_trial",
                cache_lock=shared_cache_lock,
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
                    "cache_size": len(shared_cache),
                    "stall_generations": stall,
                }
            )
            _notify_progress(
                progress_callback,
                "de",
                generation,
                config.generations,
                {
                    "best_score": global_best.score,
                    "best_w_pm": global_best.point.metrics.get("W_pm_plus20_m3"),
                    "best_alpha": global_best.alpha,
                    "best_Delta_kg_m3": global_best.delta_kg_m3,
                    "best_omega_over_q": global_best.charge_ratio,
                },
            )
            progression_snapshots.append(
                OptimizationSnapshot(
                    generation=generation,
                    phase="de_generation",
                    evaluation=global_best,
                )
            )
            if stall >= config.stall_generations:
                break

        global_best = _local_refinement(
            global_best,
            powder_a,
            powder_b,
            config,
            shared_cache,
            worker_executor,
            evaluations,
            cache_lock=shared_cache_lock,
            fixed_alpha=fixed_alpha,
        )
        if global_best.point.feasible and (
            best_feasible is None or _better(global_best, best_feasible)
        ):
            best_feasible = global_best
        progression_snapshots.append(
            OptimizationSnapshot(
                generation=(history[-1]["generation"] if history else 0),
                phase="final_refinement",
                evaluation=global_best,
            )
        )
        stop_reason = "stall" if history and history[-1]["stall_generations"] >= config.stall_generations else "generations_max"
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)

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
        progression_snapshots=progression_snapshots,
        evaluation_cache=shared_cache,
    )


def _encode_triplet_evaluation(
    evaluation: InverseEvaluation,
    config: InverseSearchConfig,
) -> tuple[float, float, float, float]:
    """Перевести оценку тройки обратно в координаты DE."""
    fractions = evaluation.fractions or evaluation.point.fractions
    return (
        float(config.delta_values.index(evaluation.delta_kg_m3)),
        float(config.charge_ratio_values.index(evaluation.charge_ratio)),
        fractions[0],
        fractions[1],
    )


def _initial_triplet_population(config: InverseSearchConfig) -> list[tuple[float, float, float, float]]:
    """Создать воспроизводимую начальную популяцию трёхкомпонентного DE."""
    rng = random.Random(config.seed)
    delta_last = len(config.delta_values) - 1
    ratio_last = len(config.charge_ratio_values) - 1
    middle_delta = float(delta_last // 2)
    middle_ratio = float(ratio_last // 2)
    anchors = [
        (0.0, 0.0, 1.0, 0.0),
        (float(delta_last), float(ratio_last), 0.0, 1.0),
        (middle_delta, middle_ratio, 0.0, 0.0),
        (middle_delta, middle_ratio, 1.0 / 3.0, 1.0 / 3.0),
    ]
    population = anchors[: config.population_size]
    while len(population) < config.population_size:
        values = [rng.random() for _ in range(3)]
        total = sum(values)
        fractions = [value / total for value in values]
        population.append(
            (
                rng.uniform(0.0, float(delta_last)),
                rng.uniform(0.0, float(ratio_last)),
                fractions[0],
                fractions[1],
            )
        )
    return population


def _mutate_and_crossover_triplet(
    population: Sequence[Sequence[float]],
    target_index: int,
    rng: random.Random,
    config: InverseSearchConfig,
) -> tuple[float, float, float, float]:
    """Сформировать DE/rand/1/bin пробу для трёх долей."""
    candidates = [index for index in range(len(population)) if index != target_index]
    a_index, b_index, c_index = rng.sample(candidates, 3)
    a, b, c = population[a_index], population[b_index], population[c_index]
    donor = tuple(
        a[index] + config.differential_weight * (b[index] - c[index])
        for index in range(4)
    )
    target = population[target_index]
    forced_index = rng.randrange(4)
    bounds = (
        (0.0, float(len(config.delta_values) - 1)),
        (0.0, float(len(config.charge_ratio_values) - 1)),
        (0.0, 1.0),
        (0.0, 1.0),
    )
    trial = []
    for index, (low, high) in enumerate(bounds):
        value = donor[index] if index == forced_index or rng.random() < config.crossover_probability else target[index]
        trial.append(min(max(value, low), high))
    return tuple(trial)  # type: ignore[return-value]


def _local_triplet_refinement(
    start: InverseEvaluation,
    component_names: Sequence[str],
    config: InverseSearchConfig,
    cache: dict[tuple[Any, ...], MixturePoint],
    executor: Executor | None,
    evaluations: list[InverseEvaluation],
    cache_lock: threading.Lock | None = None,
) -> InverseEvaluation:
    """Выполнить локальное уточнение Хука—Дживса для трёх долей."""
    current = start
    for iteration in range(12):
        encoded = _encode_triplet_evaluation(current, config)
        candidates: list[tuple[float, float, float, float]] = []
        delta_index = int(encoded[0])
        ratio_index = int(encoded[1])
        for index in (delta_index - 1, delta_index + 1):
            if 0 <= index < len(config.delta_values):
                candidates.append((float(index), encoded[1], encoded[2], encoded[3]))
        for index in (ratio_index - 1, ratio_index + 1):
            if 0 <= index < len(config.charge_ratio_values):
                candidates.append((encoded[0], float(index), encoded[2], encoded[3]))
        for coordinate in (2, 3):
            for direction in (-1.0, 1.0):
                trial = list(encoded)
                trial[coordinate] = min(max(trial[coordinate] + direction * config.alpha_step, 0.0), 1.0)
                candidates.append(tuple(trial))  # type: ignore[arg-type]
        probes = _evaluate_triplet_vectors(
            candidates,
            component_names,
            config,
            cache,
            executor,
            generation=iteration,
            source="hooke_jeeves",
            cache_lock=cache_lock,
        )
        evaluations.extend(probes)
        candidate = min(probes, key=lambda item: item.score)
        if _better(candidate, current):
            current = candidate
        else:
            break
    return current


def run_triplet_optimization(
    powder_a: str,
    powder_b: str,
    powder_c: str,
    config: InverseSearchConfig | None = None,
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> TripletOptimizationResult:
    """Запустить DE/rand/1/bin для трёх фиксированных компонентов."""
    config = config or InverseSearchConfig()
    config.validate()
    names = (powder_a.strip(), powder_b.strip(), powder_c.strip())
    if any(not name for name in names) or len(set(names)) != 3:
        raise SensitivityInputError("Нужно указать три разные марки пороха")

    started = time.perf_counter()
    shared_cache = cache if cache is not None else {}
    owns_executor = executor is None and config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=config.workers) if owns_executor else executor
    )
    shared_cache_lock = cache_lock or threading.Lock()
    evaluations: list[InverseEvaluation] = []
    history: list[dict[str, Any]] = []
    population = _initial_triplet_population(config)
    rng = random.Random(config.seed)

    try:
        current = _evaluate_triplet_vectors(
            population,
            names,
            config,
            shared_cache,
            worker_executor,
            generation=0,
            source="initial_population",
            cache_lock=shared_cache_lock,
        )
        evaluations.extend(current)
        global_best = min(current, key=lambda item: item.score)
        best_feasible = min(
            (item for item in current if item.point.feasible),
            key=lambda item: item.score,
            default=None,
        )
        progression_snapshots = [
            OptimizationSnapshot(0, "initial_population", global_best)
        ]
        stall = 0

        for generation in range(1, config.generations + 1):
            trials = [
                _mutate_and_crossover_triplet(population, index, rng, config)
                for index in range(config.population_size)
            ]
            trial_evaluations = _evaluate_triplet_vectors(
                trials,
                names,
                config,
                shared_cache,
                worker_executor,
                generation=generation,
                source="de_trial",
                cache_lock=shared_cache_lock,
            )
            evaluations.extend(trial_evaluations)
            next_population: list[tuple[float, float, float, float]] = []
            next_evaluations: list[InverseEvaluation] = []
            for parent, trial, trial_vector in zip(current, trial_evaluations, trials):
                if _better(trial, parent) or math.isclose(trial.score, parent.score):
                    next_population.append(tuple(trial_vector))
                    next_evaluations.append(trial)
                else:
                    next_population.append(_encode_triplet_evaluation(parent, config))
                    next_evaluations.append(parent)
            current = next_evaluations
            population = next_population
            generation_best = min(current, key=lambda item: item.score)
            if _better(generation_best, global_best):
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
                    "best_mass_fractions": list(global_best.fractions or global_best.point.fractions),
                    "cache_size": len(shared_cache),
                    "stall_generations": stall,
                }
            )
            _notify_progress(
                progress_callback,
                "de",
                generation,
                config.generations,
                {
                    "best_score": global_best.score,
                    "best_w_pm": global_best.point.metrics.get("W_pm_plus20_m3"),
                    "mass_percentages": [
                        100.0 * value for value in (global_best.fractions or global_best.point.fractions)
                    ],
                },
            )
            progression_snapshots.append(
                OptimizationSnapshot(generation, "de_generation", global_best)
            )
            if stall >= config.stall_generations:
                break

        global_best = _local_triplet_refinement(
            global_best,
            names,
            config,
            shared_cache,
            worker_executor,
            evaluations,
            cache_lock=shared_cache_lock,
        )
        if global_best.point.feasible and (
            best_feasible is None or _better(global_best, best_feasible)
        ):
            best_feasible = global_best
        progression_snapshots.append(
            OptimizationSnapshot(
                history[-1]["generation"] if history else 0,
                "final_refinement",
                global_best,
            )
        )
        stop_reason = "stall" if history and history[-1]["stall_generations"] >= config.stall_generations else "generations_max"
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)

    return TripletOptimizationResult(
        powder_names=names,
        config=config,
        evaluations=evaluations,
        history=history,
        best_evaluation=global_best,
        best_feasible=best_feasible,
        stop_reason=stop_reason,
        execution_time_s=time.perf_counter() - started,
        progression_snapshots=progression_snapshots,
        evaluation_cache=shared_cache,
    )


@dataclass
class PowderScreeningResult:
    """Лучший быстрый расчёт для одного чистого пороха."""

    powder_name: str
    best_evaluation: InverseEvaluation
    probes_count: int

    def to_row(self, rank: int) -> dict[str, Any]:
        """Преобразовать результат screening в строку таблицы."""
        row = self.best_evaluation.to_row(
            self.powder_name,
            self.best_evaluation.point.component_names[-1],
            True,
        )
        row.update(
            {
                "screening_rank": rank,
                "screening_powder": self.powder_name,
                "screening_probes": self.probes_count,
                "screening_score": self.best_evaluation.score,
                "screening_method": "fast_de",
            }
        )
        return row


@dataclass
class PowderScreeningRun:
    """Полный результат предварительного отбора чистых порохов."""

    results: list[PowderScreeningResult]
    top_powders: tuple[str, ...]
    top_n: int
    execution_time_s: float

    def summary(self) -> dict[str, Any]:
        """Сформировать краткую сводку screening."""
        return {
            "top_n": self.top_n,
            "top_powders": list(self.top_powders),
            "execution_time_s": self.execution_time_s,
            "powders_count": len(self.results),
            "results": [item.to_row(index) for index, item in enumerate(self.results, 1)],
        }


@dataclass
class CompositionScreeningResult:
    """Лучшее значение грубого screening для фиксированной пары или тройки."""

    component_names: tuple[str, ...]
    best_evaluation: InverseEvaluation
    probes_count: int
    execution_time_s: float
    screening_rank: int = 0
    selection_source: str = ""

    @property
    def best_feasible(self) -> InverseEvaluation | None:
        """Вернуть лучшую точку, если screening нашёл допустимый состав."""
        return self.best_evaluation if self.best_evaluation.point.feasible else None

    def to_row(self) -> dict[str, Any]:
        """Преобразовать результат screening в строку таблицы."""
        names = self.component_names
        row = self.best_evaluation.to_row(
            names[0],
            names[1],
            True,
            component_names=names,
        )
        row.update(
            {
                "screening_rank": self.screening_rank,
                "screening_score": self.best_evaluation.score,
                "screening_probes": self.probes_count,
                "screening_execution_time_s": self.execution_time_s,
                "selection_source": self.selection_source,
            }
        )
        return row


@dataclass
class SingleOptimizationResult:
    """Точное уточнение одного чистого пороха на полной сетке."""

    powder_name: str
    reference_powder: str
    config: InverseSearchConfig
    evaluations: list[InverseEvaluation]
    best_evaluation: InverseEvaluation
    best_feasible: InverseEvaluation | None
    evaluation_cache: dict[tuple[Any, ...], MixturePoint] = field(
        default_factory=dict,
        repr=False,
    )

    @property
    def powder_a(self) -> str:
        """Имя чистого пороха для общего картографического кода."""
        return self.powder_name

    @property
    def powder_b(self) -> str:
        """Технический нулевой компонент для общего контракта карты."""
        return self.reference_powder


@dataclass
class PairwiseOptimizationResult:
    """Итог пакетного screening, быстрого и финального DE-этапов."""

    config: InverseSearchConfig
    screening: PowderScreeningRun
    candidate_pairs: list[tuple[str, str]]
    fast_results: list[InverseOptimizationResult]
    final_results: list[InverseOptimizationResult]
    cache_size: int
    execution_time_s: float

    @property
    def best_final_result(self) -> InverseOptimizationResult | None:
        """Лучший результат среди финальных пар."""
        if not self.final_results:
            return None
        return min(self.final_results, key=_result_score)

    @property
    def best_two_component_result(self) -> InverseOptimizationResult | None:
        """Лучшая финальная пара со строго внутренним составом смеси."""
        candidates = [
            result
            for result in self.final_results
            if _best_two_component_example(result) is not None
        ]
        if not candidates:
            return None
        return min(
            candidates,
            key=lambda result: _two_component_example_sort_key(
                _best_two_component_example(result)
            ),
        )

    def summary(self) -> dict[str, Any]:
        """Сформировать JSON-совместимую сводку пакетного запуска."""
        return {
            "config": self.config.to_dict(),
            "top_powders": list(self.screening.top_powders),
            "candidate_pairs": [list(pair) for pair in self.candidate_pairs],
            "screening_count": len(self.screening.results),
            "fast_pairs_count": len(self.fast_results),
            "final_pairs_count": len(self.final_results),
            "cache_size": self.cache_size,
            "execution_time_s": self.execution_time_s,
            "best_final": (
                _optimization_row(self.best_final_result, "final")
                if self.best_final_result is not None
                else None
            ),
            "best_two_component": (
                _optimization_row(
                    self.best_two_component_result,
                    "final_two_component",
                    _best_two_component_example(self.best_two_component_result),
                )
                if self.best_two_component_result is not None
                else None
            ),
        }


@dataclass
class PrecisionRefinementResult:
    """Результат локального уточнения одного финального кандидата.

    Основной DE-поиск работает на инженерной сетке 27x15. Этот объект хранит
    дополнительный локальный расчёт с шагами 1 кг/м³ и 0,002, необходимыми для
    выдачи параметров с точностью из методических требований.
    """

    category: str
    source_rank: int
    source_result: Any
    coarse_evaluation: InverseEvaluation
    refined_evaluation: InverseEvaluation
    evaluations: list[InverseEvaluation]
    delta_window: tuple[float, float]
    charge_ratio_window: tuple[float, float]
    execution_time_s: float

    @property
    def improvement_w_pm(self) -> float | None:
        """Разность coarse/refined значения критерия."""
        coarse = self.coarse_evaluation.point.metrics.get("W_pm_plus20_m3")
        refined = self.refined_evaluation.point.metrics.get("W_pm_plus20_m3")
        if coarse is None or refined is None:
            return None
        return float(coarse) - float(refined)

    def to_row(self) -> dict[str, Any]:
        """Сериализовать сравнение до и после точного уточнения."""
        names = _result_component_names(self.source_result)
        row = self.refined_evaluation.to_row(
            names[0],
            names[1],
            True,
            component_names=names,
        )
        row.update(
            {
                "precision_category": self.category,
                "precision_source_rank": self.source_rank,
                "coarse_Delta_kg_m3": self.coarse_evaluation.delta_kg_m3,
                "coarse_omega_over_q": self.coarse_evaluation.charge_ratio,
                "coarse_W_pm_plus20_m3": self.coarse_evaluation.point.metrics.get(
                    "W_pm_plus20_m3"
                ),
                "coarse_feasible": self.coarse_evaluation.point.feasible,
                "refined_Delta_kg_m3": self.refined_evaluation.delta_kg_m3,
                "refined_omega_over_q": self.refined_evaluation.charge_ratio,
                "refined_W_pm_plus20_m3": self.refined_evaluation.point.metrics.get(
                    "W_pm_plus20_m3"
                ),
                "refined_feasible": self.refined_evaluation.point.feasible,
                "improvement_W_pm_plus20_m3": self.improvement_w_pm,
                "precision_evaluations_count": len(self.evaluations),
                "precision_delta_window": list(self.delta_window),
                "precision_charge_ratio_window": list(self.charge_ratio_window),
                "precision_execution_time_s": self.execution_time_s,
                "precision_refined": True,
            }
        )
        return row


@dataclass
class AllCompositionOptimizationResult:
    """Полный batch-результат поиска одиночных и смешанных составов."""

    config: InverseSearchConfig
    screening: PowderScreeningRun
    single_results: list[InverseOptimizationResult]
    pair_screening_results: list[CompositionScreeningResult]
    candidate_pairs: list[tuple[str, str]]
    fast_pair_results: list[InverseOptimizationResult]
    final_pair_results: list[InverseOptimizationResult]
    triplet_screening_results: list[CompositionScreeningResult]
    candidate_triplets: list[tuple[str, str, str]]
    fast_triplet_results: list[TripletOptimizationResult]
    final_triplet_results: list[TripletOptimizationResult]
    final_single_results: list[InverseOptimizationResult]
    cache_size: int
    execution_time_s: float
    precision_single_results: list[PrecisionRefinementResult] = field(default_factory=list)
    precision_pair_results: list[PrecisionRefinementResult] = field(default_factory=list)
    precision_triplet_results: list[PrecisionRefinementResult] = field(default_factory=list)
    stage_times_s: dict[str, float] = field(default_factory=dict)

    def _category_candidates(self, component_count: int) -> list[tuple[Any, InverseEvaluation]]:
        """Собрать кандидатов заданной размерности состава."""
        candidates: list[tuple[Any, InverseEvaluation]] = []
        if component_count == 1:
            precision = self.precision_single_results
            if precision:
                return [
                    (item.source_result, item.refined_evaluation)
                    for item in precision
                ]
            candidates.extend(
                (
                    result,
                    result.best_feasible or result.best_evaluation,
                )
                for result in (self.final_single_results or self.single_results)
            )
        elif component_count == 2 and self.precision_pair_results:
            return [
                (item.source_result, item.refined_evaluation)
                for item in self.precision_pair_results
            ]
        elif component_count == 3 and self.precision_triplet_results:
            return [
                (item.source_result, item.refined_evaluation)
                for item in self.precision_triplet_results
            ]
        for result in self.final_pair_results + self.final_triplet_results:
            evaluation = _best_category_example(result, component_count)
            if evaluation is not None:
                candidates.append((result, evaluation))
        return candidates

    def best_category_candidate(
        self,
        component_count: int,
    ) -> tuple[Any, InverseEvaluation] | None:
        """Выбрать лучший допустимый или расчётный кандидат категории."""
        candidates = self._category_candidates(component_count)
        if not candidates:
            return None
        feasible = [item for item in candidates if item[1].point.feasible]
        pool = feasible or candidates
        return min(
            pool,
            key=lambda item: (
                item[1].score
                if item[1].point.feasible
                else float(item[1].point.metrics.get("W_pm_plus20_m3") or math.inf)
            ),
        )

    @property
    def best_single_candidate(self) -> tuple[Any, InverseEvaluation] | None:
        """Лучший чистый состав после подробного DE и уточнения."""
        return self.best_category_candidate(1)

    @property
    def best_two_candidate(self) -> tuple[Any, InverseEvaluation] | None:
        """Лучшая двухкомпонентная точка среди финальных пар и троек."""
        return self.best_category_candidate(2)

    @property
    def best_three_candidate(self) -> tuple[Any, InverseEvaluation] | None:
        """Лучшая трёхкомпонентная точка среди финальных троек."""
        return self.best_category_candidate(3)

    @property
    def best_overall_candidate(self) -> tuple[Any, InverseEvaluation] | None:
        """Лучший кандидат среди всех трёх категорий."""
        candidates = [
            candidate
            for count in (1, 2, 3)
            if (candidate := self.best_category_candidate(count)) is not None
        ]
        if not candidates:
            return None
        feasible = [candidate for candidate in candidates if candidate[1].point.feasible]
        pool = feasible or candidates
        return min(
            pool,
            key=lambda item: (
                item[1].score
                if item[1].point.feasible
                else float(item[1].point.metrics.get("W_pm_plus20_m3") or math.inf)
            ),
        )

    def final_summary_rows(self) -> list[dict[str, Any]]:
        """Сформировать строки финальной сводки по трём категориям."""
        rows: list[dict[str, Any]] = []
        for component_count, category in (
            (1, "single_component"),
            (2, "two_component"),
            (3, "three_component"),
        ):
            candidate = self.best_category_candidate(component_count)
            if candidate is None:
                continue
            result, evaluation = candidate
            names = _result_component_names(result)
            fractions = tuple(evaluation.fractions or evaluation.point.fractions)
            row = evaluation.to_row(
                names[0],
                names[1],
                True,
                component_names=names,
            )
            row.update(
                {
                    "summary_category": category,
                    "component_count": component_count,
                    "components": " + ".join(
                        name
                        for name, fraction in zip(names, fractions)
                        if fraction > 1e-12
                    ),
                    "selected_feasible": evaluation.point.feasible,
                    "selected_result_type": type(result).__name__,
                }
            )
            rows.append(row)
        return rows

    def summary(self) -> dict[str, Any]:
        """Сформировать сводку полного пакетного запуска."""
        category_rows: dict[str, Any] = {}
        for count, label in (
            (1, "best_single_component"),
            (2, "best_two_component"),
            (3, "best_three_component"),
        ):
            candidate = self.best_category_candidate(count)
            if candidate is None:
                category_rows[label] = None
                continue
            result, evaluation = candidate
            names = _result_component_names(result)
            category_rows[label] = evaluation.to_row(
                names[0],
                names[1],
                True,
                component_names=names,
            )
        return {
            "config": self.config.to_dict(),
            "top_powders": list(self.screening.top_powders),
            "screening_count": len(self.screening.results),
            "single_results_count": len(self.single_results),
            "single_full_grid_count": len(self.single_results),
            "final_single_results_count": len(self.final_single_results),
            "single_precision_grid_count": len(self.precision_single_results),
            "pair_screening_count": len(self.pair_screening_results),
            "candidate_pairs_count": len(self.candidate_pairs),
            "pair_fast_ranking_count": len(self.pair_screening_results),
            "pair_top_selected_count": sum(
                getattr(item, "selection_source", "") == "top"
                for item in self.fast_pair_results
            ),
            "pair_stride_selected_count": sum(
                getattr(item, "selection_source", "") == "stride"
                for item in self.fast_pair_results
            ),
            "fast_pairs_count": len(self.fast_pair_results),
            "final_pairs_count": len(self.final_pair_results),
            "triplet_screening_count": len(self.triplet_screening_results),
            "candidate_triplets_count": len(self.candidate_triplets),
            "triplet_fast_ranking_count": len(self.triplet_screening_results),
            "triplet_top_selected_count": sum(
                getattr(item, "selection_source", "") == "top"
                for item in self.fast_triplet_results
            ),
            "triplet_stride_selected_count": sum(
                getattr(item, "selection_source", "") == "stride"
                for item in self.fast_triplet_results
            ),
            "fast_triplets_count": len(self.fast_triplet_results),
            "final_triplets_count": len(self.final_triplet_results),
            "precision_single_count": len(self.precision_single_results),
            "precision_pair_count": len(self.precision_pair_results),
            "precision_triplet_count": len(self.precision_triplet_results),
            "candidate_pairs": [list(pair) for pair in self.candidate_pairs],
            "candidate_triplets": [list(triplet) for triplet in self.candidate_triplets],
            "cache_size": self.cache_size,
            "execution_time_s": self.execution_time_s,
            "stage_times_s": self.stage_times_s,
            "final_summary": self.final_summary_rows(),
            **category_rows,
        }


@dataclass
class CriterionMapSnapshot:
    """Карта значения критерия для одного состояния DE."""

    stage: str
    generation: int
    alpha_component_a: float
    component_2_fraction: float
    evaluation: InverseEvaluation
    rows: list[dict[str, Any]]


@dataclass
class MixtureProgression:
    """Три карты динамики состава лучшей двухкомпонентной смеси."""

    powder_a: str
    powder_b: str
    component_1: str
    component_2: str
    target_kind: str
    target_evaluation: InverseEvaluation
    snapshots: list[CriterionMapSnapshot]

    def table_rows(self) -> list[dict[str, Any]]:
        """Объединить точки трёх карт в строки CSV."""
        rows: list[dict[str, Any]] = []
        for snapshot in self.snapshots:
            rows.extend(snapshot.rows)
        return rows

    def summary(self) -> dict[str, Any]:
        """Сформировать JSON-сводку прогрессии."""
        target = self.target_evaluation
        return {
            "powder_a": self.powder_a,
            "powder_b": self.powder_b,
            "component_1": self.component_1,
            "component_2": self.component_2,
            "target_kind": self.target_kind,
            "target": {
                "Delta_kg_m3": target.delta_kg_m3,
                "omega_over_q": target.charge_ratio,
                "alpha_component_a": target.alpha,
                "component_2_fraction": self._component_2_fraction(target.alpha),
                "component_2_percent": 100.0 * self._component_2_fraction(target.alpha),
                "W_pm_plus20_m3": target.point.metrics.get("W_pm_plus20_m3"),
                "feasible": target.point.feasible,
            },
            "stages": [
                {
                    "stage": snapshot.stage,
                    "generation": snapshot.generation,
                    "alpha_component_a": snapshot.alpha_component_a,
                    "component_2_fraction": snapshot.component_2_fraction,
                    "component_2_percent": 100.0 * snapshot.component_2_fraction,
                    "Delta_kg_m3": snapshot.evaluation.delta_kg_m3,
                    "omega_over_q": snapshot.evaluation.charge_ratio,
                    "W_pm_plus20_m3": snapshot.evaluation.point.metrics.get(
                        "W_pm_plus20_m3"
                    ),
                    "feasible": snapshot.evaluation.point.feasible,
                }
                for snapshot in self.snapshots
            ],
        }

    def _component_2_fraction(self, alpha_component_a: float) -> float:
        """Вернуть долю компонента 2 в исходном порядке пары."""
        return (
            alpha_component_a
            if self.component_2 == self.powder_a
            else 1.0 - alpha_component_a
        )


@dataclass
class FinalCompositionMap:
    """Итоговая карта ``W_pm(Delta, omega/q)`` для категории состава."""

    category: str
    component_names: tuple[str, ...]
    fractions: tuple[float, ...]
    evaluation: InverseEvaluation
    rows: list[dict[str, Any]]
    target_kind: str

    def summary(self) -> dict[str, Any]:
        """Сформировать краткую сводку карты."""
        return {
            "category": self.category,
            "component_names": list(self.component_names),
            "mass_fractions": list(self.fractions),
            "mass_percentages": [100.0 * value for value in self.fractions],
            "target_kind": self.target_kind,
            "Delta_kg_m3": self.evaluation.delta_kg_m3,
            "omega_over_q": self.evaluation.charge_ratio,
            "W_pm_plus20_m3": self.evaluation.point.metrics.get("W_pm_plus20_m3"),
            "feasible": self.evaluation.point.feasible,
        }


def _result_component_names(result: Any) -> tuple[str, ...]:
    """Получить имена компонентов для парного или тройного результата."""
    if hasattr(result, "powder_names"):
        return tuple(result.powder_names)
    return (result.powder_a, result.powder_b)


def _category_label(component_count: int) -> str:
    """Человекочитаемое имя категории состава."""
    return {
        1: "single_component",
        2: "two_component",
        3: "three_component",
    }[component_count]


def _build_final_composition_map(
    result: Any,
    evaluation: InverseEvaluation,
    category: str,
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
) -> FinalCompositionMap:
    """Рассчитать карту для фиксированного найденного состава."""
    names = _result_component_names(result)
    fractions = tuple(evaluation.fractions or evaluation.point.fractions)
    config = result.config
    vectors: list[tuple[float, ...]] = []
    for delta_index in range(len(config.delta_values)):
        for ratio_index in range(len(config.charge_ratio_values)):
            if len(names) == 2:
                vectors.append((float(delta_index), float(ratio_index), fractions[0]))
            else:
                vectors.append((float(delta_index), float(ratio_index), fractions[0], fractions[1]))
    shared_cache = cache if cache is not None else result.evaluation_cache
    shared_cache_lock = cache_lock or threading.Lock()
    if len(names) == 2:
        evaluations = _evaluate_vectors(
            vectors,
            names[0],
            names[1],
            config,
            shared_cache,
            executor,
            generation=evaluation.generation,
            source=f"final_map_{category}",
            cache_lock=shared_cache_lock,
        )
    else:
        evaluations = _evaluate_triplet_vectors(
            vectors,
            names,
            config,
            shared_cache,
            executor,
            generation=evaluation.generation,
            source=f"final_map_{category}",
            cache_lock=shared_cache_lock,
        )
    rows: list[dict[str, Any]] = []
    for item in evaluations:
        row = item.to_row(names[0], names[1], component_names=names)
        row.update(
            {
                "composition_category": category,
                "target_kind": "feasible" if evaluation.point.feasible else "infeasible_example",
                "criterion_W_pm_plus20_m3": item.point.metrics.get("W_pm_plus20_m3"),
            }
        )
        rows.append(row)
    return FinalCompositionMap(
        category=category,
        component_names=names,
        fractions=fractions,
        evaluation=evaluation,
        rows=rows,
        target_kind="feasible" if evaluation.point.feasible else "infeasible_example",
    )


def _build_precision_composition_map(
    refinement: PrecisionRefinementResult,
) -> FinalCompositionMap:
    """Построить карту из уже рассчитанных точных локальных точек."""
    result = refinement.source_result
    evaluation = refinement.refined_evaluation
    names = _optimization_result_names(result)
    fractions = tuple(evaluation.fractions or evaluation.point.fractions)
    category = {
        "single": "single_component",
        "pair": "two_component",
        "triplet": "three_component",
    }.get(refinement.category, refinement.category)
    rows: list[dict[str, Any]] = []
    for item in refinement.evaluations:
        row = item.to_row(names[0], names[1], component_names=names)
        row.update(
            {
                "composition_category": category,
                "map_stage": "precision",
                "target_kind": (
                    "feasible" if evaluation.point.feasible else "infeasible_example"
                ),
                "criterion_W_pm_plus20_m3": item.point.metrics.get("W_pm_plus20_m3"),
                "precision_source_rank": refinement.source_rank,
            }
        )
        rows.append(row)
    return FinalCompositionMap(
        category=category,
        component_names=names,
        fractions=fractions,
        evaluation=evaluation,
        rows=rows,
        target_kind="feasible" if evaluation.point.feasible else "infeasible_example",
    )


def _best_two_component_evaluation(
    result: InverseOptimizationResult,
) -> InverseEvaluation | None:
    """Найти лучшее допустимое решение с обеими положительными долями."""
    candidates = [
        evaluation
        for evaluation in result.evaluations
        if evaluation.point.feasible
        and evaluation.alpha > result.config.alpha_min + 1e-12
        and evaluation.alpha < result.config.alpha_max - 1e-12
    ]
    return min(candidates, key=lambda item: item.score, default=None)


def _active_component_count(evaluation: InverseEvaluation) -> int:
    """Посчитать компоненты с положительной массовой долей."""
    fractions = evaluation.fractions or evaluation.point.fractions
    return sum(fraction > 1e-12 for fraction in fractions)


def _best_category_evaluation(
    result: Any,
    component_count: int,
) -> InverseEvaluation | None:
    """Найти лучший допустимый результат заданной размерности состава."""
    candidates = [
        evaluation
        for evaluation in result.evaluations
        if evaluation.point.feasible and _active_component_count(evaluation) == component_count
    ]
    return min(candidates, key=lambda item: item.score, default=None)


def _best_category_example(
    result: Any,
    component_count: int,
) -> InverseEvaluation | None:
    """Найти допустимый или лучший рассчитанный пример категории."""
    feasible = _best_category_evaluation(result, component_count)
    if feasible is not None:
        return feasible
    candidates = [
        evaluation
        for evaluation in result.evaluations
        if _active_component_count(evaluation) == component_count
        and evaluation.point.metrics.get("W_pm_plus20_m3") is not None
    ]
    return min(
        candidates,
        key=lambda item: float(item.point.metrics["W_pm_plus20_m3"]),  # type: ignore[arg-type]
        default=None,
    )


def _category_summary(result: Any, component_count: int) -> dict[str, Any] | None:
    """Сериализовать результат одной категории состава."""
    evaluation = _best_category_example(result, component_count)
    if evaluation is None:
        return None
    names = tuple(result.powder_names) if hasattr(result, "powder_names") else (
        result.powder_a,
        result.powder_b,
    )
    return evaluation.to_row(names[0], names[1], True, component_names=names)


def _best_two_component_calculated_evaluation(
    result: InverseOptimizationResult,
) -> InverseEvaluation | None:
    """Найти лучшую внутреннюю точку даже при нарушении ограничений.

    Такая точка нужна только для иллюстративной карты смеси. Она не заменяет
    допустимое решение и в отчёте явно помечается как недопустимая.
    """
    candidates = [
        evaluation
        for evaluation in result.evaluations
        if evaluation.alpha > result.config.alpha_min + 1e-12
        and evaluation.alpha < result.config.alpha_max - 1e-12
        and evaluation.point.metrics.get("W_pm_plus20_m3") is not None
    ]
    return min(
        candidates,
        key=lambda item: float(item.point.metrics["W_pm_plus20_m3"]),  # type: ignore[arg-type]
        default=None,
    )


def _best_two_component_example(
    result: InverseOptimizationResult,
) -> InverseEvaluation | None:
    """Выбрать допустимую смесь или расчётный внутренний пример."""
    return _best_two_component_evaluation(result) or _best_two_component_calculated_evaluation(result)


def _two_component_example_sort_key(
    evaluation: InverseEvaluation | None,
) -> tuple[int, float]:
    """Сортировать допустимые смеси раньше недопустимых."""
    if evaluation is None:
        return (2, math.inf)
    criterion = evaluation.point.metrics.get("W_pm_plus20_m3")
    return (0 if evaluation.point.feasible else 1, float(criterion) if criterion is not None else math.inf)


def _orient_components(
    result: InverseOptimizationResult,
    target: InverseEvaluation,
) -> tuple[str, str]:
    """Назначить компонентом 2 тот, чья доля уменьшается к целевому составу."""
    if target.alpha <= 0.5:
        return result.powder_b, result.powder_a
    return result.powder_a, result.powder_b


def _select_progression_evaluations(
    result: InverseOptimizationResult,
    target: InverseEvaluation,
) -> list[OptimizationSnapshot]:
    """Выбрать начальный, средний и финальный снимки.

    Для двухкомпонентного примера учитывается лучшая допустимая внутренняя
    смесь, накопленная к каждому поколению. Если таких точек недостаточно,
    доступные снимки повторяются с явной маркировкой этапа.
    """
    interior = (
        target.alpha > result.config.alpha_min + 1e-12
        and target.alpha < result.config.alpha_max - 1e-12
    )
    require_feasible = target.point.feasible

    def is_valid(evaluation: InverseEvaluation) -> bool:
        return evaluation.point.feasible if require_feasible else (
            evaluation.point.metrics.get("W_pm_plus20_m3") is not None
        )

    if not interior:
        candidates = list(result.progression_snapshots)
    else:
        generation_values = sorted(
            {
                evaluation.generation
                for evaluation in result.evaluations
                if evaluation.source in {"initial_population", "de_trial"}
                and is_valid(evaluation)
                and evaluation.alpha > result.config.alpha_min + 1e-12
                and evaluation.alpha < result.config.alpha_max - 1e-12
            }
        )
        candidates = []
        for generation in generation_values:
            eligible = [
                evaluation
                for evaluation in result.evaluations
                if evaluation.source in {"initial_population", "de_trial"}
                and evaluation.generation <= generation
                and is_valid(evaluation)
                and evaluation.alpha > result.config.alpha_min + 1e-12
                and evaluation.alpha < result.config.alpha_max - 1e-12
            ]
            if eligible:
                candidates.append(
                    OptimizationSnapshot(
                        generation=generation,
                        phase="interior_best",
                        evaluation=min(eligible, key=lambda item: item.score),
                    )
                )
        if not candidates:
            candidates = [
                OptimizationSnapshot(
                    generation=target.generation,
                    phase="interior_best",
                    evaluation=target,
                )
            ]
        elif candidates[-1].evaluation is not target:
            candidates.append(
                OptimizationSnapshot(
                    generation=target.generation,
                    phase="interior_final",
                    evaluation=target,
                )
            )

    if not candidates:
        candidates = [
            OptimizationSnapshot(generation=0, phase="best_available", evaluation=target)
        ]
    indices = (0, len(candidates) // 2, len(candidates) - 1)
    labels = ("initial", "intermediate", "final")
    return [
        OptimizationSnapshot(
            generation=candidates[index].generation,
            phase=labels[position],
            evaluation=candidates[index].evaluation,
        )
        for position, index in enumerate(indices)
    ]


def build_mixture_progression(
    result: InverseOptimizationResult,
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> MixtureProgression:
    """Рассчитать три карты ``W_pm(Delta, omega/q)`` для лучшей смеси.

    Если глобальный оптимум является чистым компонентом, выбирается лучший
    допустимый состав с двумя положительными долями. При его отсутствии
    выбирается расчётная внутренняя точка, которая явно помечается как
    недопустимая и используется только для иллюстрации.
    """
    target = _best_two_component_evaluation(result)
    if target is not None:
        target_kind = "best_two_component"
    else:
        target = _best_two_component_calculated_evaluation(result)
        target_kind = "best_two_component_infeasible" if target is not None else "best_available"
    if target is None:
        target = result.best_feasible or result.best_evaluation
    component_1, component_2 = _orient_components(result, target)
    selected = _select_progression_evaluations(result, target)
    shared_cache = cache if cache is not None else result.evaluation_cache
    shared_cache_lock = cache_lock or threading.Lock()
    owns_executor = executor is None and result.config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=result.config.workers)
        if owns_executor
        else executor
    )
    snapshots: list[CriterionMapSnapshot] = []
    _notify_progress(progress_callback, "maps", 0, len(selected), {})
    try:
        for snapshot in selected:
            alpha = snapshot.evaluation.alpha
            vectors = [
                (float(delta_index), float(ratio_index), alpha)
                for delta_index in range(len(result.config.delta_values))
                for ratio_index in range(len(result.config.charge_ratio_values))
            ]
            evaluations = _evaluate_vectors(
                vectors,
                result.powder_a,
                result.powder_b,
                result.config,
                shared_cache,
                worker_executor,
                generation=snapshot.generation,
                source=f"criterion_map_{snapshot.phase}",
                cache_lock=shared_cache_lock,
            )
            component_2_fraction = (
                alpha if component_2 == result.powder_a else 1.0 - alpha
            )
            rows: list[dict[str, Any]] = []
            for evaluation in evaluations:
                row = evaluation.to_row(result.powder_a, result.powder_b, False)
                row.update(
                    {
                        "map_stage": snapshot.phase,
                        "map_generation": snapshot.generation,
                        "alpha_component_a": alpha,
                        "component_1": component_1,
                        "component_2": component_2,
                        "component_2_fraction": component_2_fraction,
                        "component_2_percent": 100.0 * component_2_fraction,
                        "criterion_W_pm_plus20_m3": evaluation.point.metrics.get(
                            "W_pm_plus20_m3"
                        ),
                    }
                )
                rows.append(row)
            snapshots.append(
                CriterionMapSnapshot(
                    stage=snapshot.phase,
                    generation=snapshot.generation,
                    alpha_component_a=alpha,
                    component_2_fraction=component_2_fraction,
                    evaluation=snapshot.evaluation,
                    rows=rows,
                )
            )
            _notify_progress(
                progress_callback,
                "maps",
                len(snapshots),
                len(selected),
                {
                    "stage": snapshot.phase,
                    "alpha_component_a": alpha,
                    "component_2_percent": 100.0 * component_2_fraction,
                },
            )
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)

    return MixtureProgression(
        powder_a=result.powder_a,
        powder_b=result.powder_b,
        component_1=component_1,
        component_2=component_2,
        target_kind=target_kind,
        target_evaluation=target,
        snapshots=snapshots,
    )


def _representative_indices(length: int, count: int) -> tuple[int, ...]:
    """Выбрать равномерные индексы для дешёвого screening."""
    if length <= 0 or count <= 0:
        return ()
    if length <= count:
        return tuple(range(length))
    indices = {
        round(index * (length - 1) / (count - 1))
        for index in range(count)
    }
    return tuple(sorted(indices))


def _screening_vectors(config: InverseSearchConfig) -> list[tuple[float, float, float]]:
    """Сформировать редкую сетку screening по Delta и omega/q."""
    delta_indices = _representative_indices(len(config.delta_values), 4)
    ratio_indices = _representative_indices(len(config.charge_ratio_values), 3)
    return [
        (float(delta_index), float(ratio_index), 1.0)
        for delta_index in delta_indices
        for ratio_index in ratio_indices
    ]


def _screening_pair_vectors(config: InverseSearchConfig) -> list[tuple[float, float, float]]:
    """Сформировать фиксированную грубую сетку screening для пары."""
    delta_indices = _representative_indices(len(config.delta_values), 4)
    ratio_indices = _representative_indices(len(config.charge_ratio_values), 3)
    return [
        (float(delta_index), float(ratio_index), alpha)
        for delta_index in delta_indices
        for ratio_index in ratio_indices
        for alpha in PAIR_SCREEN_FRACTIONS
    ]


def _screening_triplet_vectors(
    config: InverseSearchConfig,
) -> list[tuple[float, float, float, float]]:
    """Сформировать фиксированную грубую сетку screening для тройки."""
    delta_indices = _representative_indices(len(config.delta_values), 4)
    ratio_indices = _representative_indices(len(config.charge_ratio_values), 3)
    return [
        (float(delta_index), float(ratio_index), fractions[0], fractions[1])
        for delta_index in delta_indices
        for ratio_index in ratio_indices
        for fractions in TRIPLET_SCREEN_FRACTIONS
    ]


def _screening_config(config: InverseSearchConfig) -> InverseSearchConfig:
    """Получить параметры дешёвого прямого расчёта screening."""
    return replace(
        config,
        alpha_step=FAST_ALPHA_STEP,
        n_cells=config.screening_n_cells,
        dt_s=config.screening_dt_s,
        population_size=FAST_POPULATION,
        generations=FAST_GENERATIONS,
        stall_generations=FAST_STALL_GENERATIONS,
    )


def _validate_powder_names(powders: Sequence[str]) -> tuple[str, ...]:
    """Проверить и дедуплицировать список марок пороха."""
    names = tuple(dict.fromkeys(name.strip() for name in powders if name.strip()))
    if len(names) < 2:
        raise SensitivityInputError("Для пакетной обратной задачи нужны минимум два пороха")
    return names


def screen_powders(
    powders: Sequence[str] | None = None,
    config: InverseSearchConfig | None = None,
    *,
    top_n: int = DEFAULT_SCREEN_TOP_POWDERS,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> PowderScreeningRun:
    """Быстро ранжировать чистые пороха и оставить ``top_n`` кандидатов.

    Для каждого порошка выполняются 12 точек редкой сетки
    ``Delta``/``omega/q`` с ``n_cells=120`` и ``dt=2e-6``. Нулевой второй
    компонент передаётся только как технический элемент контракта смеси и не
    попадает в прямой расчёт.
    """
    config = config or InverseSearchConfig()
    config.validate()
    if not isinstance(top_n, int) or top_n <= 0:
        raise SensitivityInputError("top_n screening должен быть положительным целым числом")
    names = _validate_powder_names(
        powders if powders is not None else get_powder_names()
    )
    screening_config = _screening_config(config)
    screening_vectors = _screening_vectors(screening_config)
    reference_powder = names[0]
    started = time.perf_counter()
    shared_cache = cache if cache is not None else {}
    shared_cache_lock = cache_lock or threading.Lock()
    owns_executor = executor is None and config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=config.workers) if owns_executor else executor
    )
    results: list[PowderScreeningResult] = []
    _notify_progress(progress_callback, "screening", 0, len(names), {})

    try:
        for powder_name in names:
            probe_powder = names[1] if powder_name == reference_powder else reference_powder
            evaluations = _evaluate_vectors(
                screening_vectors,
                powder_name,
                probe_powder,
                screening_config,
                shared_cache,
                worker_executor,
                generation=0,
                source="powder_screening",
                cache_lock=shared_cache_lock,
            )
            best = min(evaluations, key=lambda item: item.score)
            results.append(
                PowderScreeningResult(
                    powder_name=powder_name,
                    best_evaluation=best,
                    probes_count=len(evaluations),
                )
            )
            _notify_progress(
                progress_callback,
                "screening",
                len(results),
                len(names),
                {
                    "powder": powder_name,
                    "best_score": best.score,
                    "best_w_pm": best.point.metrics.get("W_pm_plus20_m3"),
                },
            )
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)

    results.sort(key=lambda item: (item.best_evaluation.score, item.powder_name))
    selected = tuple(item.powder_name for item in results[: min(top_n, len(results))])
    return PowderScreeningRun(
        results=results,
        top_powders=selected,
        top_n=min(top_n, len(results)),
        execution_time_s=time.perf_counter() - started,
    )


def _screen_pair(
    pair: tuple[str, str],
    config: InverseSearchConfig,
    vectors: Sequence[Sequence[float]],
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
) -> CompositionScreeningResult:
    """Рассчитать одну пару на фиксированной грубой screening-сетке."""
    started = time.perf_counter()
    evaluations = _evaluate_vectors(
        vectors,
        pair[0],
        pair[1],
        config,
        cache,
        executor,
        generation=0,
        source="pair_screening",
        cache_lock=cache_lock,
    )
    return CompositionScreeningResult(
        component_names=pair,
        best_evaluation=min(evaluations, key=lambda item: item.score),
        probes_count=len(evaluations),
        execution_time_s=time.perf_counter() - started,
    )


def _screen_triplet(
    triplet: tuple[str, str, str],
    config: InverseSearchConfig,
    vectors: Sequence[Sequence[float]],
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
) -> CompositionScreeningResult:
    """Рассчитать одну тройку на фиксированной грубой screening-сетке."""
    started = time.perf_counter()
    evaluations = _evaluate_triplet_vectors(
        vectors,
        triplet,
        config,
        cache,
        executor,
        generation=0,
        source="triplet_screening",
        cache_lock=cache_lock,
    )
    return CompositionScreeningResult(
        component_names=triplet,
        best_evaluation=min(evaluations, key=lambda item: item.score),
        probes_count=len(evaluations),
        execution_time_s=time.perf_counter() - started,
    )


def screen_pairs(
    powders: Sequence[str],
    config: InverseSearchConfig | None = None,
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[CompositionScreeningResult]:
    """Ранжировать все уникальные пары 25 отобранных марок."""
    config = config or InverseSearchConfig()
    config.validate()
    names = _validate_powder_names(powders)
    pairs = list(combinations(names, 2))
    screening_config = _screening_config(config)
    vectors = _screening_pair_vectors(screening_config)
    shared_cache = cache if cache is not None else {}
    shared_cache_lock = cache_lock or threading.Lock()
    owns_executor = executor is None and config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=config.workers) if owns_executor else executor
    )

    try:
        results = _run_composition_stage(
            pairs,
            "pair_screening",
            lambda _index, pair: _screen_pair(
                pair,
                screening_config,
                vectors,
                worker_executor,
                shared_cache,
                shared_cache_lock,
            ),
            config.workers,
            progress_callback,
        )
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)

    results.sort(key=lambda item: (item.best_evaluation.score, item.component_names))
    for rank, result in enumerate(results, 1):
        result.screening_rank = rank
    return results


def screen_triplets(
    powders: Sequence[str],
    config: InverseSearchConfig | None = None,
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[CompositionScreeningResult]:
    """Ранжировать все уникальные тройки 25 отобранных марок."""
    config = config or InverseSearchConfig()
    config.validate()
    names = _validate_powder_names(powders)
    triplets = list(combinations(names, 3))
    screening_config = _screening_config(config)
    vectors = _screening_triplet_vectors(screening_config)
    shared_cache = cache if cache is not None else {}
    shared_cache_lock = cache_lock or threading.Lock()
    owns_executor = executor is None and config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=config.workers) if owns_executor else executor
    )

    try:
        results = _run_composition_stage(
            triplets,
            "triplet_screening",
            lambda _index, triplet: _screen_triplet(
                triplet,
                screening_config,
                vectors,
                worker_executor,
                shared_cache,
                shared_cache_lock,
            ),
            config.workers,
            progress_callback,
        )
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)

    results.sort(key=lambda item: (item.best_evaluation.score, item.component_names))
    for rank, result in enumerate(results, 1):
        result.screening_rank = rank
    return results


def _select_screening_candidates(
    results: Sequence[CompositionScreeningResult],
    ranked_limit: int,
    random_limit: int,
    total_limit: int,
    seed: int,
) -> tuple[list[tuple[str, ...]], list[CompositionScreeningResult]]:
    """Выбрать ranked-кандидатов и воспроизводимый случайный резерв."""
    if ranked_limit <= 0 or random_limit < 0 or total_limit <= 0:
        raise SensitivityInputError("Некорректные ограничения выбора screening-кандидатов")
    ordered = list(results)
    ranked_count = min(ranked_limit, total_limit, len(ordered))
    random_count = min(random_limit, total_limit - ranked_count, len(ordered) - ranked_count)
    ranked = ordered[:ranked_count]
    remaining = ordered[ranked_count:]
    random_part = random.Random(seed).sample(remaining, random_count)
    for item in ordered:
        item.selection_source = ""
    for item in ranked:
        item.selection_source = "ranked"
    for item in random_part:
        item.selection_source = "random"
    selected = ranked + random_part
    return [item.component_names for item in selected], selected


def refine_single_powders(
    powders: Sequence[str],
    all_powders: Sequence[str],
    config: InverseSearchConfig,
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[SingleOptimizationResult]:
    """Уточнить top-порошки на полной сетке Delta/omega/q."""
    config.validate()
    names = tuple(dict.fromkeys(name.strip() for name in powders if name.strip()))
    available = tuple(dict.fromkeys(name.strip() for name in all_powders if name.strip()))
    if not names or len(available) < 2:
        raise SensitivityInputError("Для уточнения чистых составов нужны пороха и опорный компонент")
    vectors = [
        (float(delta_index), float(ratio_index), 1.0)
        for delta_index in range(len(config.delta_values))
        for ratio_index in range(len(config.charge_ratio_values))
    ]
    shared_cache = cache if cache is not None else {}
    shared_cache_lock = cache_lock or threading.Lock()
    results: list[SingleOptimizationResult] = []
    _notify_progress(progress_callback, "single_de", 0, len(names), {})
    for powder_name in names:
        reference = next(name for name in available if name != powder_name)
        evaluations = _evaluate_vectors(
            vectors,
            powder_name,
            reference,
            config,
            shared_cache,
            executor,
            generation=0,
            source="single_full_grid",
            cache_lock=shared_cache_lock,
        )
        best = min(evaluations, key=lambda item: item.score)
        best_feasible = min(
            (item for item in evaluations if item.point.feasible),
            key=lambda item: item.score,
            default=None,
        )
        results.append(
            SingleOptimizationResult(
                powder_name=powder_name,
                reference_powder=reference,
                config=config,
                evaluations=evaluations,
                best_evaluation=best,
                best_feasible=best_feasible,
                evaluation_cache=shared_cache,
            )
        )
        _notify_progress(
            progress_callback,
            "single_de",
            len(results),
            len(names),
            {
                "powder": powder_name,
                "best_score": best.score,
                "best_w_pm": best.point.metrics.get("W_pm_plus20_m3"),
            },
        )
    return results


def _result_score(result: InverseOptimizationResult) -> float:
    """Получить score допустимого результата или штрафного кандидата."""
    return (result.best_feasible or result.best_evaluation).score


def _optimization_row(
    result: Any,
    stage: str,
    evaluation: InverseEvaluation | None = None,
) -> dict[str, Any]:
    """Преобразовать результат одной пары в компактную batch-строку."""
    best = evaluation or result.best_feasible or result.best_evaluation
    names = _result_component_names(result)
    row = best.to_row(names[0], names[1], True, component_names=names)
    row.update(
        {
            "stage": stage,
            "stop_reason": result.stop_reason,
            "execution_time_s": result.execution_time_s,
            "evaluations_count": len(result.evaluations),
        }
    )
    for attribute, column in (
        ("batch_rank", "batch_rank"),
        ("selection_source", "selection_source"),
        ("selected_for_final", "selected_for_final"),
    ):
        if hasattr(result, attribute):
            row[column] = getattr(result, attribute)
    return row


def _unique_pairs(pairs: Iterable[Sequence[str]]) -> list[tuple[str, str]]:
    """Нормализовать список пар без учёта порядка компонентов."""
    unique: list[tuple[str, str]] = []
    seen: set[frozenset[str]] = set()
    for pair in pairs:
        if len(pair) != 2:
            raise SensitivityInputError("Каждая пара должна содержать ровно два пороха")
        first, second = (str(pair[0]).strip(), str(pair[1]).strip())
        if not first or not second or first == second:
            raise SensitivityInputError("Пара должна содержать две разные марки пороха")
        marker = frozenset((first, second))
        if marker not in seen:
            seen.add(marker)
            unique.append((first, second))
    return unique


def read_pair_file(path: Path) -> list[tuple[str, str]]:
    """Прочитать пары из текстового файла ``powder_a,powder_b``."""
    pairs: list[tuple[str, str]] = []
    for line_number, raw_line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        separator = "," if "," in line else ";" if ";" in line else "\t"
        parts = [part.strip() for part in line.split(separator)]
        if len(parts) != 2:
            raise SensitivityInputError(
                f"Некорректная пара в {path}, строка {line_number}: ожидаются две марки"
            )
        pairs.append((parts[0], parts[1]))
    result = _unique_pairs(pairs)
    if not result:
        raise SensitivityInputError(f"Файл пар {path} не содержит ни одной пары")
    return result


def run_pairwise_optimization(
    powders: Sequence[str] | None = None,
    config: InverseSearchConfig | None = None,
    *,
    candidate_pairs: Sequence[Sequence[str]] | None = None,
    screen_top_n: int = DEFAULT_SCREEN_TOP_POWDERS,
    fast_pair_limit: int = DEFAULT_FAST_PAIR_LIMIT,
    final_pair_limit: int = DEFAULT_FINAL_PAIR_LIMIT,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> PairwiseOptimizationResult:
    """Выполнить screening, сокращённый DE и точный DE для лучших пар.

    Все этапы получают один ``ProcessPoolExecutor``. Расчёты разных пар
    координируются потоками, а дорогая функция цели остаётся в общем пуле из
    ``config.workers`` процессов.
    """
    config = config or InverseSearchConfig()
    config.validate()
    for value, label in (
        (screen_top_n, "screen_top_n"),
        (fast_pair_limit, "fast_pair_limit"),
        (final_pair_limit, "final_pair_limit"),
    ):
        if not isinstance(value, int) or value <= 0:
            raise SensitivityInputError(f"{label} должен быть положительным целым числом")

    explicit_pairs = _unique_pairs(candidate_pairs or ()) if candidate_pairs is not None else None
    if powders is None:
        powder_names = (
            tuple(dict.fromkeys(name for pair in explicit_pairs for name in pair))
            if explicit_pairs
            else tuple(get_powder_names())
        )
    else:
        powder_names = tuple(powders)
    powder_names = _validate_powder_names(powder_names)
    if explicit_pairs:
        missing_names = {
            name for pair in explicit_pairs for name in pair if name not in powder_names
        }
        if missing_names:
            raise SensitivityInputError(
                "В pair-файле есть марки, отсутствующие в списке порошков: "
                + ", ".join(sorted(missing_names))
            )

    started = time.perf_counter()
    shared_cache = cache if cache is not None else {}
    shared_cache_lock = cache_lock or threading.Lock()
    owns_executor = executor is None and config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=config.workers) if owns_executor else executor
    )
    try:
        screening = screen_powders(
            powder_names,
            config,
            top_n=screen_top_n,
            executor=worker_executor,
            cache=shared_cache,
            cache_lock=shared_cache_lock,
            progress_callback=progress_callback,
        )
        if explicit_pairs is not None:
            pairs = list(explicit_pairs)
        else:
            pairs = list(combinations(screening.top_powders, 2))
        pairs = pairs[:fast_pair_limit]

        fast_config = _screening_config(config)

        def run_fast(index_pair: tuple[int, tuple[str, str]]) -> InverseOptimizationResult:
            index, pair = index_pair
            return run_inverse_optimization(
                pair[0],
                pair[1],
                replace(fast_config, seed=config.seed + index),
                executor=worker_executor,
                cache=shared_cache,
                cache_lock=shared_cache_lock,
            )

        _notify_progress(progress_callback, "fast_de", 0, len(pairs), {})
        fast_results: list[InverseOptimizationResult | None] = [None] * len(pairs)
        if pairs:
            with ThreadPoolExecutor(max_workers=min(config.workers, len(pairs))) as pair_pool:
                future_to_index = {
                    pair_pool.submit(run_fast, item): item[0]
                    for item in enumerate(pairs)
                }
                completed = 0
                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    fast_results[index] = future.result()
                    completed += 1
                    fast_best = fast_results[index]
                    _notify_progress(
                        progress_callback,
                        "fast_de",
                        completed,
                        len(pairs),
                        {
                            "pair": pairs[index],
                            "best_score": _result_score(fast_best),
                            "best_w_pm": (
                                (fast_best.best_feasible or fast_best.best_evaluation)
                                .point.metrics.get("W_pm_plus20_m3")
                            ),
                        },
                    )

        complete_fast_results = [item for item in fast_results if item is not None]

        final_candidates = sorted(
            zip(pairs, complete_fast_results),
            key=lambda item: (_result_score(item[1]), item[0]),
        )[:final_pair_limit]
        final_pairs = [pair for pair, _ in final_candidates]
        final_config = replace(config, alpha_step=ALPHA_FINAL_STEP)

        def run_final(index_pair: tuple[int, tuple[str, str]]) -> InverseOptimizationResult:
            index, pair = index_pair
            return run_inverse_optimization(
                pair[0],
                pair[1],
                replace(final_config, seed=config.seed + 10_000 + index),
                executor=worker_executor,
                cache=shared_cache,
                cache_lock=shared_cache_lock,
            )

        _notify_progress(progress_callback, "final_de", 0, len(final_pairs), {})
        final_results: list[InverseOptimizationResult | None] = [None] * len(final_pairs)
        if final_pairs:
            with ThreadPoolExecutor(max_workers=min(config.workers, len(final_pairs))) as pair_pool:
                future_to_index = {
                    pair_pool.submit(run_final, item): item[0]
                    for item in enumerate(final_pairs)
                }
                completed = 0
                for future in as_completed(future_to_index):
                    index = future_to_index[future]
                    final_results[index] = future.result()
                    completed += 1
                    final_best = final_results[index]
                    _notify_progress(
                        progress_callback,
                        "final_de",
                        completed,
                        len(final_pairs),
                        {
                            "pair": final_pairs[index],
                            "best_score": _result_score(final_best),
                            "best_w_pm": (
                                (final_best.best_feasible or final_best.best_evaluation)
                                .point.metrics.get("W_pm_plus20_m3")
                            ),
                        },
                    )

        return PairwiseOptimizationResult(
            config=config,
            screening=screening,
            candidate_pairs=pairs,
            fast_results=[item for item in fast_results if item is not None],
            final_results=[item for item in final_results if item is not None],
            cache_size=len(shared_cache),
            execution_time_s=time.perf_counter() - started,
        )
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)


def _run_composition_stage(
    components: Sequence[Sequence[str]],
    stage: str,
    runner: Callable[[int, tuple[str, ...]], Any],
    workers: int,
    progress_callback: ProgressCallback | None = None,
) -> list[Any]:
    """Запустить параллельную стадию по парам или тройкам."""
    normalized = [tuple(item) for item in components]
    _notify_progress(progress_callback, stage, 0, len(normalized), {})
    results: list[Any | None] = [None] * len(normalized)
    if not normalized:
        return []
    with ThreadPoolExecutor(max_workers=min(max(1, workers), len(normalized))) as pool:
        future_to_index = {
            pool.submit(runner, index, component): index
            for index, component in enumerate(normalized)
        }
        completed = 0
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            result = future.result()
            results[index] = result
            completed += 1
            best = result.best_feasible or result.best_evaluation
            _notify_progress(
                progress_callback,
                stage,
                completed,
                len(normalized),
                {
                    "components": normalized[index],
                    "best_score": best.score,
                    "best_w_pm": best.point.metrics.get("W_pm_plus20_m3"),
                },
            )
    return [result for result in results if result is not None]


def _annotate_batch_result(
    result: Any,
    *,
    rank: int | None = None,
    selection_source: str | None = None,
    selected_for_final: bool | None = None,
) -> Any:
    """Добавить служебные поля batch-ранжирования к результату DE.

    Результаты одиночного, парного и тройного DE имеют разные dataclass-типы,
    поэтому общие поля ранжирования хранятся как лёгкие runtime-атрибуты и
    добавляются в CSV единым helper-ом ниже.
    """
    if rank is not None:
        setattr(result, "batch_rank", rank)
    if selection_source is not None:
        setattr(result, "selection_source", selection_source)
    if selected_for_final is not None:
        setattr(result, "selected_for_final", selected_for_final)
    return result


def _optimization_result_names(result: Any) -> tuple[str, ...]:
    """Получить имена компонентов результата любого DE-этапа."""
    return _result_component_names(result)


def _rank_optimization_results(
    results: Sequence[Any],
) -> list[tuple[int, Any]]:
    """Отсортировать результаты DE с воспроизводимым рангом."""
    ordered = sorted(
        results,
        key=lambda item: (_result_score(item), _optimization_result_names(item)),
    )
    ranked: list[tuple[int, Any]] = []
    for rank, result in enumerate(ordered, 1):
        _annotate_batch_result(result, rank=rank, selected_for_final=False)
        ranked.append((rank, result))
    return ranked


def _select_top_and_stride(
    ranked_results: Sequence[tuple[int, Any]],
    top_count: int,
    stride: int,
) -> list[tuple[int, str, Any]]:
    """Выбрать top-кандидатов и каждый stride-й из оставшихся.

    ``stride`` отсчитывается именно от оставшегося списка. Например, для
    top-15 и stride=17 глобальные позиции имеют вид 1..15, 32, 49, ... .
    """
    if top_count <= 0 or stride <= 0:
        raise SensitivityInputError("top_count и stride должны быть положительными")
    selected: list[tuple[int, str, Any]] = []
    top = list(ranked_results[:top_count])
    for rank, result in top:
        _annotate_batch_result(
            result,
            selection_source="top",
            selected_for_final=True,
        )
        selected.append((rank, "top", result))
    remaining = list(ranked_results[top_count:])
    for offset in range(stride - 1, len(remaining), stride):
        rank, result = remaining[offset]
        _annotate_batch_result(
            result,
            selection_source="stride",
            selected_for_final=True,
        )
        selected.append((rank, "stride", result))
    return selected


def _select_every_fourth_powder(
    ranked_powders: Sequence[str],
    stride: int = DEFAULT_PAIR_POWDER_STRIDE,
) -> tuple[str, ...]:
    """Выбрать каждый четвёртый порошок из полного рейтинга.

    Используются 1-based позиции 4, 8, ..., 100. Для 102 марок это даёт
    ровно 25 порошков и буквально соответствует принятому правилу отбора.
    """
    if stride <= 0:
        raise SensitivityInputError("Шаг отбора порошков должен быть положительным")
    selected = tuple(ranked_powders[stride - 1 :: stride])
    return selected


def _powder_screening_from_fast_results(
    powder_names: Sequence[str],
    fast_results: Sequence[InverseOptimizationResult],
    selected_powders: Sequence[str],
    execution_time_s: float,
) -> PowderScreeningRun:
    """Сформировать совместимую сводку порошков из полного single-перебора."""
    by_name = {result.powder_a: result for result in fast_results}
    ranked = sorted(
        fast_results,
        key=lambda item: (_result_score(item), item.powder_a),
    )
    screening_results: list[PowderScreeningResult] = []
    for result in ranked:
        best = result.best_feasible or result.best_evaluation
        screening_results.append(
            PowderScreeningResult(
                powder_name=result.powder_a,
                best_evaluation=best,
                probes_count=len(result.evaluations),
            )
        )
    selected = tuple(name for name in selected_powders if name in by_name)
    return PowderScreeningRun(
        results=screening_results,
        top_powders=selected,
        top_n=len(selected),
        execution_time_s=execution_time_s,
    )


def _composition_screening_from_fast_results(
    results: Sequence[Any],
) -> list[CompositionScreeningResult]:
    """Преобразовать полный Fast DE-рейтинг в совместимый список рангов."""
    ranked = sorted(
        results,
        key=lambda item: (_result_score(item), _optimization_result_names(item)),
    )
    screening_results: list[CompositionScreeningResult] = []
    for rank, result in enumerate(ranked, 1):
        best = result.best_feasible or result.best_evaluation
        names = _optimization_result_names(result)
        _annotate_batch_result(result, rank=rank, selected_for_final=False)
        screening_results.append(
            CompositionScreeningResult(
                component_names=names,
                best_evaluation=best,
                probes_count=len(result.evaluations),
                execution_time_s=result.execution_time_s,
                screening_rank=rank,
                selection_source="fast_de",
            )
        )
    return screening_results


def _category_evaluation_for_result(
    result: Any,
    component_count: int,
) -> InverseEvaluation | None:
    """Получить оценку результата, соответствующую категории состава."""
    if component_count == 1:
        return result.best_feasible or result.best_evaluation
    return _best_category_example(result, component_count)


def _category_result_sort_key(
    item: tuple[Any, InverseEvaluation],
) -> tuple[bool, float, tuple[str, ...]]:
    """Ключ сортировки кандидатов с учётом допустимости."""
    result, evaluation = item
    value = (
        evaluation.score
        if evaluation.point.feasible
        else float(evaluation.point.metrics.get("W_pm_plus20_m3") or math.inf)
    )
    return (not evaluation.point.feasible, value, _optimization_result_names(result))


def _precision_axis_bounds(
    center: float,
    global_min: float,
    global_max: float,
    radius: float,
    step: float,
) -> tuple[float, float]:
    """Получить границы локальной точной сетки, выровненные по её шагу."""
    lower_target = max(global_min, center - radius)
    upper_target = min(global_max, center + radius)
    lower_index = math.ceil((lower_target - global_min) / step - 1e-10)
    upper_index = math.floor((upper_target - global_min) / step + 1e-10)
    lower = global_min + max(0, lower_index) * step
    upper = global_min + min(
        round((global_max - global_min) / step),
        upper_index,
    ) * step
    if upper < lower:
        lower = upper = min(max(center, global_min), global_max)
    return round(lower, 12), round(upper, 12)


def _precision_config_for_evaluation(
    config: InverseSearchConfig,
    evaluation: InverseEvaluation,
) -> InverseSearchConfig:
    """Создать конфигурацию локального уточнения Delta/omega/q."""
    delta_min, delta_max = _precision_axis_bounds(
        evaluation.delta_kg_m3,
        DELTA_MIN_KG_M3,
        DELTA_MAX_KG_M3,
        PRECISION_DELTA_RADIUS_KG_M3,
        PRECISION_DELTA_STEP_KG_M3,
    )
    ratio_min, ratio_max = _precision_axis_bounds(
        evaluation.charge_ratio,
        OMEGA_OVER_Q_MIN,
        OMEGA_OVER_Q_MAX,
        PRECISION_CHARGE_RATIO_RADIUS,
        PRECISION_CHARGE_RATIO_STEP,
    )
    return replace(
        config,
        delta_min_kg_m3=delta_min,
        delta_max_kg_m3=delta_max,
        delta_step_kg_m3=PRECISION_DELTA_STEP_KG_M3,
        charge_ratio_min=ratio_min,
        charge_ratio_max=ratio_max,
        charge_ratio_step=PRECISION_CHARGE_RATIO_STEP,
    )


def _precision_refine_result(
    result: Any,
    evaluation: InverseEvaluation,
    category: str,
    source_rank: int,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
) -> PrecisionRefinementResult:
    """Уточнить одну фиксированную смесь на точной локальной сетке."""
    started = time.perf_counter()
    names = _optimization_result_names(result)
    fractions = tuple(evaluation.fractions or evaluation.point.fractions)
    precision_config = _precision_config_for_evaluation(result.config, evaluation)
    vectors: list[tuple[float, ...]] = []
    for delta_index in range(len(precision_config.delta_values)):
        for ratio_index in range(len(precision_config.charge_ratio_values)):
            if len(names) == 2:
                vectors.append((float(delta_index), float(ratio_index), fractions[0]))
            else:
                vectors.append(
                    (
                        float(delta_index),
                        float(ratio_index),
                        fractions[0],
                        fractions[1],
                    )
                )
    if len(names) == 2:
        evaluations = _evaluate_vectors(
            vectors,
            names[0],
            names[1],
            precision_config,
            cache,
            executor,
            generation=0,
            source="precision_refinement",
            cache_lock=cache_lock,
        )
    else:
        evaluations = _evaluate_triplet_vectors(
            vectors,
            names,
            precision_config,
            cache,
            executor,
            generation=0,
            source="precision_refinement",
            cache_lock=cache_lock,
        )
    feasible = [item for item in evaluations if item.point.feasible]
    refined = min(feasible, key=lambda item: item.score) if feasible else min(
        evaluations,
        key=lambda item: float(item.point.metrics.get("W_pm_plus20_m3") or math.inf),
    )
    return PrecisionRefinementResult(
        category=category,
        source_rank=source_rank,
        source_result=result,
        coarse_evaluation=evaluation,
        refined_evaluation=refined,
        evaluations=evaluations,
        delta_window=(precision_config.delta_min_kg_m3, precision_config.delta_max_kg_m3),
        charge_ratio_window=(
            precision_config.charge_ratio_min,
            precision_config.charge_ratio_max,
        ),
        execution_time_s=time.perf_counter() - started,
    )


def _refine_top_category_results(
    results: Sequence[Any],
    component_count: int,
    category: str,
    *,
    top_n: int,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
    workers: int,
    progress_callback: ProgressCallback | None = None,
) -> list[PrecisionRefinementResult]:
    """Уточнить top-N результатов одной категории параллельно."""
    candidates = [
        (result, _category_evaluation_for_result(result, component_count))
        for result in results
    ]
    candidates = [item for item in candidates if item[1] is not None]
    ordered = sorted(candidates, key=_category_result_sort_key)[:top_n]
    _notify_progress(progress_callback, f"precision_{category}", 0, len(ordered), {})
    if not ordered:
        return []

    refined: list[PrecisionRefinementResult | None] = [None] * len(ordered)

    def run(item: tuple[int, tuple[Any, InverseEvaluation]]) -> PrecisionRefinementResult:
        index, (source_result, evaluation) = item
        return _precision_refine_result(
            source_result,
            evaluation,
            category,
            int(getattr(source_result, "batch_rank", index + 1)),
            executor,
            cache,
            cache_lock,
        )

    with ThreadPoolExecutor(max_workers=min(max(1, workers), len(ordered))) as pool:
        future_to_index = {
            pool.submit(run, item): item[0]
            for item in enumerate(ordered)
        }
        completed = 0
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            item = future.result()
            refined[index] = item
            completed += 1
            _notify_progress(
                progress_callback,
                f"precision_{category}",
                completed,
                len(ordered),
                {
                    "source_rank": item.source_rank,
                    "coarse_w_pm": item.coarse_evaluation.point.metrics.get(
                        "W_pm_plus20_m3"
                    ),
                    "refined_w_pm": item.refined_evaluation.point.metrics.get(
                        "W_pm_plus20_m3"
                    ),
                    "Delta_kg_m3": item.refined_evaluation.delta_kg_m3,
                    "omega_over_q": item.refined_evaluation.charge_ratio,
                },
            )
    return [item for item in refined if item is not None]


def _refine_top_single_full_grid_results(
    results: Sequence[InverseOptimizationResult],
    *,
    top_n: int,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
    workers: int,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[InverseOptimizationResult], list[PrecisionRefinementResult]]:
    """Точно перебрать локальные сетки пяти лучших чистых порохов."""
    if top_n <= 0:
        raise SensitivityInputError("top_n должен быть положительным целым числом")
    ordered = sorted(
        results,
        key=lambda item: _category_result_sort_key(
            (item, _category_evaluation_for_result(item, 1))
        ),
    )[:top_n]
    _notify_progress(progress_callback, "single_precision_grid", 0, len(ordered), {})
    if not ordered:
        return [], []

    refined_results: list[InverseOptimizationResult | None] = [None] * len(ordered)
    refinements: list[PrecisionRefinementResult | None] = [None] * len(ordered)

    def run(index_and_result: tuple[int, InverseOptimizationResult]):
        index, source_result = index_and_result
        coarse = _category_evaluation_for_result(source_result, 1)
        if coarse is None:
            raise SensitivityInputError("Для чистого пороха отсутствует coarse-оценка")
        started = time.perf_counter()
        precision_config = _precision_config_for_evaluation(source_result.config, coarse)
        refined_result = _run_single_full_grid(
            source_result.powder_a,
            source_result.powder_b,
            precision_config,
            executor=executor,
            cache=cache,
            cache_lock=cache_lock,
            source="single_precision_full_grid",
        )
        refined_evaluation = refined_result.best_feasible or min(
            refined_result.evaluations,
            key=lambda item: float(
                item.point.metrics.get("W_pm_plus20_m3") or math.inf
            ),
        )
        refinement = PrecisionRefinementResult(
            category="single",
            source_rank=int(getattr(source_result, "batch_rank", index + 1)),
            source_result=source_result,
            coarse_evaluation=coarse,
            refined_evaluation=refined_evaluation,
            evaluations=refined_result.evaluations,
            delta_window=(
                precision_config.delta_min_kg_m3,
                precision_config.delta_max_kg_m3,
            ),
            charge_ratio_window=(
                precision_config.charge_ratio_min,
                precision_config.charge_ratio_max,
            ),
            execution_time_s=time.perf_counter() - started,
        )
        return index, refined_result, refinement

    with ThreadPoolExecutor(max_workers=min(max(1, workers), len(ordered))) as pool:
        future_to_index = {
            pool.submit(run, item): item[0]
            for item in enumerate(ordered)
        }
        completed = 0
        for future in as_completed(future_to_index):
            index, refined_result, refinement = future.result()
            refined_results[index] = refined_result
            refinements[index] = refinement
            completed += 1
            _notify_progress(
                progress_callback,
                "single_precision_grid",
                completed,
                len(ordered),
                {
                    "powder": refined_result.powder_a,
                    "source_rank": refinement.source_rank,
                    "evaluations": len(refined_result.evaluations),
                    "refined_w_pm": refinement.refined_evaluation.point.metrics.get(
                        "W_pm_plus20_m3"
                    ),
                    "Delta_kg_m3": refinement.refined_evaluation.delta_kg_m3,
                    "omega_over_q": refinement.refined_evaluation.charge_ratio,
                },
            )

    return (
        [item for item in refined_results if item is not None],
        [item for item in refinements if item is not None],
    )


def run_all_compositions_optimization(
    powders: Sequence[str] | None = None,
    config: InverseSearchConfig | None = None,
    *,
    screen_top_n: int = DEFAULT_SCREEN_TOP_POWDERS,
    single_fast_limit: int = DEFAULT_BATCH_SINGLE_FAST_LIMIT,
    fast_pair_limit: int = DEFAULT_BATCH_PAIR_FAST_LIMIT,
    fast_triplet_limit: int = DEFAULT_BATCH_TRIPLET_FAST_LIMIT,
    pair_screen_ranked_limit: int = DEFAULT_PAIR_SCREEN_RANKED_LIMIT,
    pair_screen_random_limit: int = DEFAULT_PAIR_SCREEN_RANDOM_LIMIT,
    triplet_screen_ranked_limit: int = DEFAULT_TRIPLET_SCREEN_RANKED_LIMIT,
    triplet_screen_random_limit: int = DEFAULT_TRIPLET_SCREEN_RANDOM_LIMIT,
    final_pair_limit: int = DEFAULT_BATCH_PAIR_FINAL_LIMIT,
    final_triplet_limit: int = DEFAULT_BATCH_TRIPLET_FINAL_LIMIT,
    single_final_top: int = DEFAULT_SINGLE_FINAL_TOP,
    single_final_stride: int = DEFAULT_SINGLE_FINAL_STRIDE,
    pair_powder_stride: int = DEFAULT_PAIR_POWDER_STRIDE,
    pair_final_top: int = DEFAULT_PAIR_FINAL_TOP,
    pair_final_stride: int = DEFAULT_PAIR_FINAL_STRIDE,
    triplet_final_top: int = DEFAULT_TRIPLET_FINAL_TOP,
    triplet_final_stride: int = DEFAULT_TRIPLET_FINAL_STRIDE,
    precision_top_per_category: int = PRECISION_TOP_PER_CATEGORY,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> AllCompositionOptimizationResult:
    """Выполнить полный W_pm batch.

    Для чистых порохов выполняется полный перебор базовой сетки 27x15, затем
    пять лучших чистых составов уточняются полным перебором локальной сетки с
    шагами Delta=1 кг/м³ и omega/q=0,002. Парные и тройные составы сохраняют
    прежний screening/DE/precision-конвейер.
    """
    config = config or InverseSearchConfig()
    config.validate()
    limits = (
        (screen_top_n, "screen_top_n"),
        (single_fast_limit, "single_fast_limit"),
        (fast_pair_limit, "fast_pair_limit"),
        (fast_triplet_limit, "fast_triplet_limit"),
        (final_pair_limit, "final_pair_limit"),
        (final_triplet_limit, "final_triplet_limit"),
        (single_final_top, "single_final_top"),
        (single_final_stride, "single_final_stride"),
        (pair_powder_stride, "pair_powder_stride"),
        (pair_final_top, "pair_final_top"),
        (pair_final_stride, "pair_final_stride"),
        (triplet_final_top, "triplet_final_top"),
        (triplet_final_stride, "triplet_final_stride"),
        (precision_top_per_category, "precision_top_per_category"),
    )
    for value, label in limits:
        if not isinstance(value, int) or value <= 0:
            raise SensitivityInputError(f"{label} должен быть положительным целым числом")

    powder_names = _validate_powder_names(powders if powders is not None else get_powder_names())
    started = time.perf_counter()
    stage_times: dict[str, float] = {}
    shared_cache = cache if cache is not None else {}
    shared_cache_lock = cache_lock or threading.Lock()
    owns_executor = executor is None and config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=config.workers) if owns_executor else executor
    )
    try:
        fast_config = _screening_config(config)

        # 1. Полный перебор базовой сетки для всех чистых порошков.
        single_names = list(powder_names[: min(single_fast_limit, len(powder_names))])
        stage_started = time.perf_counter()

        def run_full_grid_single(
            index: int,
            powder_name: tuple[str, ...],
        ) -> InverseOptimizationResult:
            reference = next(name for name in powder_names if name != powder_name[0])
            return _run_single_full_grid(
                powder_name[0],
                reference,
                config,
                executor=worker_executor,
                cache=shared_cache,
                cache_lock=shared_cache_lock,
                source="single_full_grid",
            )

        single_results = _run_composition_stage(
            [(name,) for name in single_names],
            "single_full_grid",
            run_full_grid_single,
            config.workers,
            progress_callback,
        )
        stage_times["single_full_grid"] = time.perf_counter() - stage_started

        ranked_single = _rank_optimization_results(single_results)
        ranked_powder_names = [result.powder_a for _, result in ranked_single]
        selected_single = [
            (rank, "top", result)
            for rank, result in ranked_single[: min(single_final_top, len(ranked_single))]
        ]
        for rank, source, result in selected_single:
            _annotate_batch_result(
                result,
                rank=rank,
                selection_source=source,
                selected_for_final=True,
            )

        # 2. Полный перебор точной локальной сетки пяти лучших чистых
        # составов. DE для однокомпонентных решений здесь не используется.
        stage_started = time.perf_counter()
        final_single_results, precision_single_results = _refine_top_single_full_grid_results(
            [result for _, _, result in selected_single],
            top_n=len(selected_single),
            executor=worker_executor,
            cache=shared_cache,
            cache_lock=shared_cache_lock,
            workers=config.workers,
            progress_callback=progress_callback,
        )
        for metadata, result in zip(selected_single, final_single_results):
            rank, source, _ = metadata
            _annotate_batch_result(
                result,
                rank=rank,
                selection_source=source,
                selected_for_final=True,
            )
        stage_times["single_precision_grid"] = time.perf_counter() - stage_started
        final_config = replace(config, alpha_step=ALPHA_FINAL_STEP)

        # 3. Сформировать список 25 марок. Правило буквально использует
        # 1-based позиции 4, 8, ..., 100 ранжированного списка.
        selected_powders = _select_every_fourth_powder(
            ranked_powder_names,
            pair_powder_stride,
        )[:screen_top_n]
        # Для малых синтетических наборов в автоматических тестах буквальный
        # stride может вернуть только одну марку. В рабочем batch из 102
        # порошков это условие не срабатывает; для тестового набора сохраняем
        # возможность построить хотя бы одну пару.
        if len(selected_powders) < min(2, len(ranked_powder_names)):
            selected_powders = tuple(ranked_powder_names[:screen_top_n])
        if len(selected_powders) < 2:
            raise SensitivityInputError(
                "После отбора порошков недостаточно марок для парного поиска"
            )
        screening = _powder_screening_from_fast_results(
            powder_names,
            single_results,
            selected_powders,
            stage_times["single_full_grid"],
        )

        # 4. Fast DE для всех пар 25 выбранных марок.
        all_pairs = list(combinations(screening.top_powders, 2))
        candidate_pairs = all_pairs[: min(fast_pair_limit, len(all_pairs))]
        stage_started = time.perf_counter()

        def run_fast_pair(index: int, components: tuple[str, ...]) -> InverseOptimizationResult:
            return run_inverse_optimization(
                components[0],
                components[1],
                replace(fast_config, seed=config.seed + index),
                executor=worker_executor,
                cache=shared_cache,
                cache_lock=shared_cache_lock,
            )

        fast_pair_results = _run_composition_stage(
            candidate_pairs,
            "fast_pairs",
            run_fast_pair,
            config.workers,
            progress_callback,
        )
        stage_times["pair_fast"] = time.perf_counter() - stage_started
        pair_screening_results = _composition_screening_from_fast_results(fast_pair_results)

        ranked_pairs = _rank_optimization_results(fast_pair_results)
        selected_pairs = _select_top_and_stride(
            ranked_pairs,
            pair_final_top,
            pair_final_stride,
        )
        selected_pairs = selected_pairs[: min(final_pair_limit, len(selected_pairs))]
        final_pair_candidates = [
            (_optimization_result_names(result), rank, source)
            for rank, source, result in selected_pairs
        ]
        stage_started = time.perf_counter()

        def run_final_pair(index: int, components: tuple[str, ...]) -> InverseOptimizationResult:
            return run_inverse_optimization(
                components[0],
                components[1],
                replace(final_config, seed=config.seed + 10_000 + index),
                executor=worker_executor,
                cache=shared_cache,
                cache_lock=shared_cache_lock,
            )

        final_pair_results = _run_composition_stage(
            [components for components, _, _ in final_pair_candidates],
            "final_pairs",
            run_final_pair,
            config.workers,
            progress_callback,
        )
        for metadata, result in zip(final_pair_candidates, final_pair_results):
            _, rank, source = metadata
            _annotate_batch_result(
                result,
                rank=rank,
                selection_source=source,
                selected_for_final=True,
            )
        stage_times["pair_final"] = time.perf_counter() - stage_started

        # 5. Fast DE для всех 2300 троек тех же 25 марок.
        all_triplets = list(combinations(screening.top_powders, 3))
        candidate_triplets = all_triplets[: min(fast_triplet_limit, len(all_triplets))]
        stage_started = time.perf_counter()

        def run_fast_triplet(index: int, components: tuple[str, ...]) -> TripletOptimizationResult:
            return run_triplet_optimization(
                components[0],
                components[1],
                components[2],
                replace(fast_config, seed=config.seed + 1_000 + index),
                executor=worker_executor,
                cache=shared_cache,
                cache_lock=shared_cache_lock,
            )

        fast_triplet_results = _run_composition_stage(
            candidate_triplets,
            "fast_triplets",
            run_fast_triplet,
            config.workers,
            progress_callback,
        )
        stage_times["triplet_fast"] = time.perf_counter() - stage_started
        triplet_screening_results = _composition_screening_from_fast_results(
            fast_triplet_results
        )

        ranked_triplets = _rank_optimization_results(fast_triplet_results)
        selected_triplets = _select_top_and_stride(
            ranked_triplets,
            triplet_final_top,
            triplet_final_stride,
        )
        selected_triplets = selected_triplets[: min(final_triplet_limit, len(selected_triplets))]
        final_triplet_candidates = [
            (_optimization_result_names(result), rank, source)
            for rank, source, result in selected_triplets
        ]
        stage_started = time.perf_counter()

        def run_final_triplet(index: int, components: tuple[str, ...]) -> TripletOptimizationResult:
            return run_triplet_optimization(
                components[0],
                components[1],
                components[2],
                replace(final_config, seed=config.seed + 20_000 + index),
                executor=worker_executor,
                cache=shared_cache,
                cache_lock=shared_cache_lock,
            )

        final_triplet_results = _run_composition_stage(
            [components for components, _, _ in final_triplet_candidates],
            "final_triplets",
            run_final_triplet,
            config.workers,
            progress_callback,
        )
        for metadata, result in zip(final_triplet_candidates, final_triplet_results):
            _, rank, source = metadata
            _annotate_batch_result(
                result,
                rank=rank,
                selection_source=source,
                selected_for_final=True,
            )
        stage_times["triplet_final"] = time.perf_counter() - stage_started

        # 6. Финальное уточнение top-3 пар и троек на точной локальной сетке.
        # Для чистых порохов пять полных точных сеток уже выполнены выше.
        precision_started = time.perf_counter()
        precision_pair_results = _refine_top_category_results(
            final_pair_results,
            2,
            "pair",
            top_n=precision_top_per_category,
            executor=worker_executor,
            cache=shared_cache,
            cache_lock=shared_cache_lock,
            workers=config.workers,
            progress_callback=progress_callback,
        )
        precision_triplet_results = _refine_top_category_results(
            final_triplet_results,
            3,
            "triplet",
            top_n=precision_top_per_category,
            executor=worker_executor,
            cache=shared_cache,
            cache_lock=shared_cache_lock,
            workers=config.workers,
            progress_callback=progress_callback,
        )
        stage_times["precision_pair_triplet"] = time.perf_counter() - precision_started
        stage_times["precision"] = (
            stage_times["single_precision_grid"]
            + stage_times["precision_pair_triplet"]
        )

        return AllCompositionOptimizationResult(
            config=config,
            screening=screening,
            single_results=single_results,
            pair_screening_results=pair_screening_results,
            candidate_pairs=candidate_pairs,
            fast_pair_results=fast_pair_results,
            final_pair_results=final_pair_results,
            triplet_screening_results=triplet_screening_results,
            candidate_triplets=candidate_triplets,
            fast_triplet_results=fast_triplet_results,
            final_triplet_results=final_triplet_results,
            final_single_results=final_single_results,
            cache_size=len(shared_cache),
            execution_time_s=time.perf_counter() - started,
            precision_single_results=precision_single_results,
            precision_pair_results=precision_pair_results,
            precision_triplet_results=precision_triplet_results,
            stage_times_s=stage_times,
        )
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)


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


_FINAL_SUMMARY_PRESSURE_FIELDS = frozenset(
    {
        "p_max_plus20_mpa",
        "p_m_max_minus50_mpa",
        "p_muzzle_plus50_mpa",
        "p_m_max_plus20_mpa",
        "p_m_max_plus50_mpa",
        "pressure_margin_mpa",
        "pressure_margin_minus50_mpa",
        "pressure_margin_plus20_mpa",
        "pressure_margin_plus50_mpa",
        "muzzle_pressure_hot_margin_mpa",
    }
)
_FINAL_SUMMARY_TARGET_FIELDS = frozenset({"W_pm_plus20_m3", "score"})
_FINAL_SUMMARY_INTEGER_FIELDS = frozenset({"generation", "component_count"})


def _format_final_summary_csv_rows(
    rows: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    """Округлить численные выводы финальной CSV-сводки по категориям.

    Внутренние результаты и JSON сохраняются с полной точностью. Форматирование
    применяется только к ``final_summary.csv``, чтобы не ухудшать повторное
    использование чисел в картах, проверках и последующих расчётах.
    """

    def format_value(key: str, value: Any) -> Any:
        if value is None or isinstance(value, bool):
            return value
        if isinstance(value, (list, tuple)):
            return "[" + ", ".join(str(format_value(key, item)) for item in value) + "]"
        if not isinstance(value, (int, float)):
            return value
        if key in _FINAL_SUMMARY_INTEGER_FIELDS and isinstance(value, int):
            return value
        if key in _FINAL_SUMMARY_PRESSURE_FIELDS:
            return f"{float(value):.3f}"
        if key in _FINAL_SUMMARY_TARGET_FIELDS:
            return f"{float(value):.6f}"
        return f"{float(value):.2f}"

    return [
        {key: format_value(key, value) for key, value in row.items()}
        for row in rows
    ]


def format_final_summary_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Отформатировать финальную сводку для вывода в консоль."""
    if not rows:
        return "Финальная сводная таблица: нет найденных решений."

    category_labels = {
        "single_component": "Одна компонента",
        "two_component": "Две компоненты",
        "three_component": "Три компоненты",
    }

    def number(row: Mapping[str, Any], key: str, format_spec: str = ".3f") -> str:
        """Отформатировать числовой показатель или вывести тире."""
        value = row.get(key)
        return "—" if value is None else format(float(value), format_spec)

    table_rows: list[list[str]] = []
    for row in rows:
        names = [
            row.get("powder_a"),
            row.get("powder_b"),
            row.get("powder_c"),
        ]
        percentages = row.get("mass_percentages") or []
        composition = ", ".join(
            f"{name}={float(percent):.2f}%"
            for name, percent in zip(names, percentages)
            if name and float(percent) > 1e-12
        )
        w_pm = row.get("W_pm_plus20_m3")
        table_rows.append(
            [
                category_labels.get(str(row.get("summary_category")), str(row.get("summary_category"))),
                composition,
                f"{float(row['Delta_kg_m3']):.2f}",
                f"{float(row['omega_over_q']):.2f}",
                number(row, "v_mz_minus50_m_s", ".2f"),
                number(row, "v_mz_plus20_m_s", ".2f"),
                number(row, "v_mz_plus50_m_s", ".2f"),
                number(row, "l_m_minus50_m", ".2f"),
                number(row, "l_m_plus20_m", ".2f"),
                number(row, "l_m_plus50_m", ".2f"),
                number(row, "p_m_max_minus50_mpa", ".3f"),
                number(row, "p_m_max_plus20_mpa", ".3f"),
                number(row, "p_m_max_plus50_mpa", ".3f"),
                number(row, "eta_e_plus20", ".2f"),
                "нет" if w_pm is None else f"{float(w_pm):.6f}",
                "да" if row.get("selected_feasible") else "нет",
            ]
        )

    headers = [
        "Категория",
        "Состав, массовые %",
        "Delta",
        "omega/q",
        "v_mz −50, м/с",
        "v_mz +20, м/с",
        "v_mz +50, м/с",
        "l_m −50, м",
        "l_m +20, м",
        "l_m +50, м",
        "p_m_max −50, МПа",
        "p_m_max +20, МПа",
        "p_m_max +50, МПа",
        "eta_e +20",
        "W_pm, м³",
        "Допустимо",
    ]
    widths = [
        max(len(headers[index]), *(len(row[index]) for row in table_rows))
        for index in range(len(headers))
    ]
    separator = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    lines = ["Финальная сводная таблица:", separator]
    lines.append("| " + " | ".join(header.ljust(width) for header, width in zip(headers, widths)) + " |")
    lines.append(separator)
    for row in table_rows:
        lines.append("| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |")
    lines.append(separator)
    return "\n".join(lines)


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

    component_names = _result_component_names(result)
    points = [item for item in result.evaluations if item.point.feasible]
    if points:
        figure, axis = plt.subplots(figsize=(8, 5))
        fractions = [item.fractions or item.point.fractions for item in points]
        axis.scatter(
            [fraction[0] * 100 for fraction in fractions],
            [item.point.metrics["W_pm_plus20_m3"] for item in points],
            c=[item.delta_kg_m3 for item in points],
            cmap="viridis",
        )
        axis.set_xlabel(f"Массовая доля {component_names[0]}, %")
        axis.set_ylabel("W_pm, м³")
        axis.grid(True, linestyle=":")
        figure.tight_layout()
        figure.savefig(graphs_dir / "feasible_solutions.png", dpi=160)
        plt.close(figure)


def _progression_color_limits(progression: MixtureProgression) -> tuple[float, float] | None:
    """Получить общие пределы цветовой шкалы по трём картам."""
    include_infeasible = progression.target_kind == "best_two_component_infeasible"
    values = [
        row["criterion_W_pm_plus20_m3"]
        for snapshot in progression.snapshots
        for row in snapshot.rows
        if row.get("criterion_W_pm_plus20_m3") is not None
        and (include_infeasible or row.get("feasible"))
    ]
    if not values:
        return None
    vmin, vmax = min(values), max(values)
    if math.isclose(vmin, vmax):
        margin = max(abs(vmin) * 1e-6, 1e-9)
        return vmin - margin, vmax + margin
    return vmin, vmax


def _draw_criterion_map(
    axis: Any,
    snapshot: CriterionMapSnapshot,
    progression: MixtureProgression,
    vmin: float,
    vmax: float,
) -> Any:
    """Нарисовать одну карту критерия с общей шкалой цветов."""
    include_infeasible = progression.target_kind == "best_two_component_infeasible"
    criterion_rows = [
        row
        for row in snapshot.rows
        if row.get("criterion_W_pm_plus20_m3") is not None
        and (include_infeasible or row.get("feasible"))
    ]
    if criterion_rows:
        artist = axis.scatter(
            [row["Delta_kg_m3"] for row in criterion_rows],
            [row["omega_over_q"] for row in criterion_rows],
            c=[row["criterion_W_pm_plus20_m3"] for row in criterion_rows],
            cmap="viridis_r",
            vmin=vmin,
            vmax=vmax,
            marker="s",
            s=180,
            edgecolors=["none" if row.get("feasible") else "#777777" for row in criterion_rows],
            linewidths=[0.0 if row.get("feasible") else 1.0 for row in criterion_rows],
        )
    else:
        artist = None
        axis.text(
            0.5,
            0.5,
            "Нет допустимых точек" if not include_infeasible else "Нет рассчитанных точек",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )

    evaluation = snapshot.evaluation
    axis.scatter(
        [evaluation.delta_kg_m3],
        [evaluation.charge_ratio],
        marker="*",
        s=260,
        color="#d62728",
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
    )
    axis.set_title(
        f"{snapshot.stage}: поколение {snapshot.generation}\n"
        f"{progression.component_2} = {100.0 * snapshot.component_2_fraction:.2f}%"
    )
    axis.set_xlabel(r"$\Delta$, кг/м³")
    axis.set_ylabel(r"$\omega/q$")
    axis.set_xticks(sorted({row["Delta_kg_m3"] for row in snapshot.rows}))
    axis.set_yticks(sorted({row["omega_over_q"] for row in snapshot.rows}))
    axis.tick_params(axis="x", labelrotation=45)
    axis.grid(True, linestyle=":", alpha=0.5)
    return artist


def _save_mixture_progression_graphs(
    graphs_dir: Path,
    progression: MixtureProgression,
) -> None:
    """Сохранить три карты прогрессии и объединённый рисунок."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    limits = _progression_color_limits(progression)
    if limits is None:
        limits = (0.0, 1.0)
    vmin, vmax = limits
    stage_collections: list[Any] = []

    for snapshot in progression.snapshots:
        figure, axis = plt.subplots(figsize=(9, 6))
        artist = _draw_criterion_map(axis, snapshot, progression, vmin, vmax)
        if artist is not None:
            figure.colorbar(artist, ax=axis, label=r"$W_{pm}$, м³")
        figure.tight_layout()
        figure.savefig(graphs_dir / f"mixture_progression_{snapshot.stage}.png", dpi=180)
        plt.close(figure)
        if artist is not None:
            stage_collections.append(artist)

    figure, axes = plt.subplots(
        1,
        len(progression.snapshots),
        figsize=(19, 6),
        squeeze=False,
        constrained_layout=True,
    )
    axes_row = axes[0]
    for axis, snapshot in zip(axes_row, progression.snapshots):
        artist = _draw_criterion_map(axis, snapshot, progression, vmin, vmax)
        if artist is not None:
            stage_collections.append(artist)
    if stage_collections:
        figure.colorbar(stage_collections[-1], ax=list(axes_row), label=r"$W_{pm}$, м³")
    figure.suptitle(
        f"Динамика оптимизации смеси: {progression.component_1} + {progression.component_2}",
        y=1.02,
    )
    figure.savefig(graphs_dir / "mixture_progression.png", dpi=180, bbox_inches="tight")
    plt.close(figure)

    # Отдельное имя для итоговой карты, используемой в отчёте.
    final_snapshot = progression.snapshots[-1]
    figure, axis = plt.subplots(figsize=(9, 6))
    artist = _draw_criterion_map(axis, final_snapshot, progression, vmin, vmax)
    if artist is not None:
        figure.colorbar(artist, ax=axis, label=r"$W_{pm}$, м³")
    title = (
        "Лучшая двухкомпонентная смесь"
        if progression.target_kind == "best_two_component"
        else "Расчётная двухкомпонентная точка"
    )
    axis.set_title(
        f"{title}: {progression.component_1} + {progression.component_2}"
    )
    figure.tight_layout()
    figure.savefig(graphs_dir / "best_two_component_criterion_map.png", dpi=180)
    plt.close(figure)


def _final_map_color_limits(maps: Sequence[FinalCompositionMap]) -> tuple[float, float] | None:
    """Получить общую цветовую шкалу итоговых карт."""
    values = [
        row["criterion_W_pm_plus20_m3"]
        for item in maps
        for row in item.rows
        if row.get("criterion_W_pm_plus20_m3") is not None
        and (item.target_kind == "infeasible_example" or row.get("feasible"))
    ]
    if not values:
        return None
    vmin, vmax = min(values), max(values)
    if math.isclose(vmin, vmax):
        margin = max(abs(vmin) * 1e-6, 1e-9)
        return vmin - margin, vmax + margin
    return vmin, vmax


def _draw_final_composition_map(
    axis: Any,
    composition_map: FinalCompositionMap,
    vmin: float,
    vmax: float,
) -> Any:
    """Нарисовать итоговую карту с массовыми процентами компонентов."""
    rows = [
        row
        for row in composition_map.rows
        if row.get("criterion_W_pm_plus20_m3") is not None
        and (composition_map.target_kind == "infeasible_example" or row.get("feasible"))
    ]
    if rows:
        artist = axis.scatter(
            [row["Delta_kg_m3"] for row in rows],
            [row["omega_over_q"] for row in rows],
            c=[row["criterion_W_pm_plus20_m3"] for row in rows],
            cmap="viridis_r",
            vmin=vmin,
            vmax=vmax,
            marker="s",
            s=180,
            edgecolors=["none" if row.get("feasible") else "#777777" for row in rows],
            linewidths=[0.0 if row.get("feasible") else 1.0 for row in rows],
        )
    else:
        artist = None
        axis.text(
            0.5,
            0.5,
            "Нет рассчитанных точек",
            ha="center",
            va="center",
            transform=axis.transAxes,
        )

    evaluation = composition_map.evaluation
    axis.scatter(
        [evaluation.delta_kg_m3],
        [evaluation.charge_ratio],
        marker="*",
        s=280,
        color="#d62728",
        edgecolors="black",
        linewidths=0.8,
        zorder=5,
    )
    percentages = "\n".join(
        f"{name}: {100.0 * fraction:.2f}%"
        for name, fraction in zip(composition_map.component_names, composition_map.fractions)
        if fraction > 1e-12
    )
    title = {
        "single_component": "Лучшая однокомпонентная смесь",
        "two_component": "Лучшая двухкомпонентная смесь",
        "three_component": "Лучшая трёхкомпонентная смесь",
    }[composition_map.category]
    if composition_map.target_kind == "infeasible_example":
        title = f"{title} (расчётная, недопустимая)"
    axis.set_title(f"{title}\nМассовые доли, %\n{percentages}")
    axis.set_xlabel(r"$\Delta$, кг/м³")
    axis.set_ylabel(r"$\omega/q$")
    axis.set_xticks(sorted({row["Delta_kg_m3"] for row in composition_map.rows}))
    axis.set_yticks(sorted({row["omega_over_q"] for row in composition_map.rows}))
    axis.tick_params(axis="x", labelrotation=45)
    axis.grid(True, linestyle=":", alpha=0.5)
    return artist


def _save_final_composition_maps(
    result: Any,
    graphs_dir: Path,
    tables_dir: Path,
    other_dir: Path,
    *,
    categories: Sequence[int],
    progress_callback: ProgressCallback | None = None,
) -> list[FinalCompositionMap]:
    """Сохранить лучшие итоговые карты для 1/2/3 компонентов."""
    selected = [
        (count, _best_category_example(result, count))
        for count in categories
    ]
    selected = [(count, item) for count, item in selected if item is not None]
    _notify_progress(progress_callback, "final_maps", 0, len(selected), {})
    if not selected:
        return []

    names = _result_component_names(result)
    shared_cache = result.evaluation_cache
    shared_cache_lock = threading.Lock()
    owns_executor = result.config.workers > 1
    worker_executor = ProcessPoolExecutor(max_workers=result.config.workers) if owns_executor else None
    maps: list[FinalCompositionMap] = []
    try:
        for index, (count, evaluation) in enumerate(selected, 1):
            composition_map = _build_final_composition_map(
                result,
                evaluation,
                _category_label(count),
                executor=worker_executor,
                cache=shared_cache,
                cache_lock=shared_cache_lock,
            )
            maps.append(composition_map)
            _notify_progress(
                progress_callback,
                "final_maps",
                index,
                len(selected),
                {
                    "mass_percentages": [100.0 * value for value in composition_map.fractions],
                    "best_w_pm": evaluation.point.metrics.get("W_pm_plus20_m3"),
                },
            )
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)

    _write_csv(
        tables_dir / "best_composition_maps.csv",
        [row for item in maps for row in item.rows],
    )
    _write_json(
        other_dir / "best_composition_solutions.json",
        {item.category: item.summary() for item in maps},
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    limits = _final_map_color_limits(maps) or (0.0, 1.0)
    for item in maps:
        figure, axis = plt.subplots(figsize=(9, 6))
        artist = _draw_final_composition_map(axis, item, *limits)
        if artist is not None:
            figure.colorbar(artist, ax=axis, label=r"$W_{pm}$, м³")
        figure.tight_layout()
        figure.savefig(graphs_dir / f"best_{item.category}_map.png", dpi=180)
        plt.close(figure)
    return maps


def _save_all_composition_maps(
    batch: AllCompositionOptimizationResult,
    graphs_dir: Path,
    tables_dir: Path,
    other_dir: Path,
    progress_callback: ProgressCallback | None = None,
) -> list[FinalCompositionMap]:
    """Сохранить шесть карт: DE и precision для трёх категорий.

    Для каждой категории coarse-карта строится на исходной сетке 27x15, а
    precision-карта использует уже рассчитанные точки локального уточнения с
    шагами 1 кг/м³ и 0,002. Это не запускает повторный расчёт точной сетки.
    """
    precision_by_category = {
        "single_component": batch.precision_single_results,
        "two_component": batch.precision_pair_results,
        "three_component": batch.precision_triplet_results,
    }
    category_counts = {
        "single_component": 1,
        "two_component": 2,
        "three_component": 3,
    }
    selected: list[tuple[str, PrecisionRefinementResult]] = []
    for category, refinements in precision_by_category.items():
        if not refinements:
            continue
        best = min(
            refinements,
            key=lambda item: _category_result_sort_key(
                (item.source_result, item.refined_evaluation)
            ),
        )
        selected.append((category, best))

    _notify_progress(progress_callback, "final_maps", 0, len(selected) * 2, {})
    if not selected:
        return []

    shared_cache: dict[tuple[Any, ...], MixturePoint]
    if batch.single_results:
        shared_cache = batch.single_results[0].evaluation_cache
    elif batch.final_pair_results:
        shared_cache = batch.final_pair_results[0].evaluation_cache
    else:
        shared_cache = batch.final_triplet_results[0].evaluation_cache
    cache_lock = threading.Lock()
    owns_executor = batch.config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=batch.config.workers) if owns_executor else None
    )
    maps: list[FinalCompositionMap] = []
    try:
        for category, refinement in selected:
            count = category_counts[category]
            coarse_map = _build_final_composition_map(
                refinement.source_result,
                refinement.coarse_evaluation,
                category,
                executor=worker_executor,
                cache=shared_cache,
                cache_lock=cache_lock,
            )
            maps.append(coarse_map)
            _notify_progress(
                progress_callback,
                "final_maps",
                len(maps),
                len(selected) * 2,
                {
                    "map_stage": "de",
                    "category": category,
                    "mass_percentages": [100.0 * value for value in coarse_map.fractions],
                    "best_w_pm": refinement.coarse_evaluation.point.metrics.get(
                        "W_pm_plus20_m3"
                    ),
                },
            )

            precision_map = _build_precision_composition_map(refinement)
            maps.append(precision_map)
            _notify_progress(
                progress_callback,
                "final_maps",
                len(maps),
                len(selected) * 2,
                {
                    "map_stage": "precision",
                    "category": category,
                    "mass_percentages": [100.0 * value for value in precision_map.fractions],
                    "best_w_pm": refinement.refined_evaluation.point.metrics.get(
                        "W_pm_plus20_m3"
                    ),
                },
            )
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)

    coarse_maps = maps[0::2]
    precision_maps = maps[1::2]
    _write_csv(
        tables_dir / "best_composition_maps.csv",
        [row for item in coarse_maps for row in item.rows],
    )
    _write_csv(
        tables_dir / "precision_composition_maps.csv",
        [row for item in precision_maps for row in item.rows],
    )
    _write_json(
        other_dir / "best_composition_solutions.json",
        {
            "de": {item.category: item.summary() for item in coarse_maps},
            "precision": {item.category: item.summary() for item in precision_maps},
        },
    )

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    for coarse_map, precision_map in zip(coarse_maps, precision_maps):
        category_limits = _final_map_color_limits([coarse_map, precision_map]) or (0.0, 1.0)
        for item, stage, filename in (
            (
                coarse_map,
                "de",
                f"best_{coarse_map.category}_de_map.png",
            ),
            (
                precision_map,
                "precision",
                f"best_{precision_map.category}_precision_map.png",
            ),
        ):
            figure, axis = plt.subplots(figsize=(9, 6))
            artist = _draw_final_composition_map(axis, item, *category_limits)
            if artist is not None:
                figure.colorbar(artist, ax=axis, label=r"$W_{pm}$, м³")
            axis.set_title(
                f"{axis.get_title()}\n"
                + (
                    (
                        "Полный перебор базовой сетки"
                        if coarse_map.category == "single_component"
                        else "Подробная DE"
                    )
                    if stage == "de"
                    else "Точное локальное уточнение"
                )
            )
            figure.tight_layout()
            figure.savefig(graphs_dir / filename, dpi=180)
            plt.close(figure)
    return maps


def _save_mixture_progression(
    progression: MixtureProgression,
    graphs_dir: Path,
    tables_dir: Path,
    other_dir: Path,
    progress_callback: ProgressCallback | None = None,
) -> None:
    """Сохранить карты, таблицу динамики и сводку лучшей смеси."""
    _notify_progress(progress_callback, "saving", 0, 1, {})
    _write_csv(tables_dir / "mixture_progression.csv", progression.table_rows())
    _write_json(other_dir / "best_two_component_solution.json", progression.summary())
    _save_mixture_progression_graphs(graphs_dir, progression)
    _notify_progress(progress_callback, "saving", 1, 1, {})


def save_inverse_optimization(
    result: InverseOptimizationResult,
    output_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
    progress_callback: ProgressCallback | None = None,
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
            "physics": result.config.physics.to_dict(),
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
                *result.config.physics.log_lines(),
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
        physics=result.config.physics,
        label="inverse_best",
    )
    temperature_labels = {
        result.config.temperatures_k[0]: "minus50",
        result.config.temperatures_k[1]: "normal",
        result.config.temperatures_k[2]: "hot",
    }
    for temperature in result.config.temperatures_k:
        data = build_mixture_input(
            experiment,
            (result.powder_a, result.powder_b),
            best_point.fractions,
            temperature,
        )
        direct_result = run_direct_problem(data)
        temperature_label = temperature_labels[temperature]
        _write_json_gzip(
            other_dir / f"best_layers_{temperature_label}.json.gz",
            direct_result.to_dict(include_layers=True),
        )

    _save_optimizer_graphs(graphs_dir, result)
    two_component = _best_two_component_example(result)
    _save_final_composition_maps(
        result,
        graphs_dir,
        tables_dir,
        other_dir,
        categories=(1, 2),
        progress_callback=progress_callback,
    )
    if two_component is not None:
        progression = build_mixture_progression(
            result,
            progress_callback=progress_callback,
        )
        _save_mixture_progression(
            progression,
            graphs_dir,
            tables_dir,
            other_dir,
            progress_callback=progress_callback,
        )
    else:
        _notify_progress(progress_callback, "saving", 0, 1, {})
        _write_json(
            other_dir / "best_two_component_solution.json",
            {
                "target_kind": "not_found",
                "reason": "Расчётная двухкомпонентная точка с двумя положительными долями не найдена",
            },
        )
        _notify_progress(progress_callback, "saving", 1, 1, {})
    return output_root


def save_pairwise_optimization(
    result: PairwiseOptimizationResult,
    output_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Сохранить пакетные screening-, fast- и final-таблицы."""
    tables_dir = output_root / "Tables"
    graphs_dir = output_root / "Graphs"
    other_dir = output_root / "Other"
    graphs_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)
    other_dir.mkdir(parents=True, exist_ok=True)

    _write_csv(
        tables_dir / "powder_screening.csv",
        [item.to_row(index) for index, item in enumerate(result.screening.results, 1)],
    )
    _write_csv(
        tables_dir / "fast_pair_results.csv",
        [_optimization_row(item, "fast") for item in result.fast_results],
    )
    _write_csv(
        tables_dir / "final_pair_results.csv",
        [_optimization_row(item, "final") for item in result.final_results],
    )
    _write_json(other_dir / "pairwise_summary.json", result.summary())
    two_component_result = result.best_two_component_result
    if result.best_final_result is not None:
        _save_final_composition_maps(
            result.best_final_result,
            graphs_dir,
            tables_dir,
            other_dir,
            categories=(1, 2),
            progress_callback=progress_callback,
        )
    if two_component_result is not None:
        progression = build_mixture_progression(
            two_component_result,
            progress_callback=progress_callback,
        )
        _save_mixture_progression(
            progression,
            graphs_dir,
            tables_dir,
            other_dir,
            progress_callback=progress_callback,
        )
    else:
        _notify_progress(progress_callback, "saving", 0, 1, {})
        _write_json(
            other_dir / "best_two_component_solution.json",
            {
                "target_kind": "not_found",
                "reason": "В финальных результатах нет расчётной двухкомпонентной точки",
            },
        )
        _notify_progress(progress_callback, "saving", 1, 1, {})
    _write_json(
        other_dir / "pairwise_run_metadata.json",
        {
            "workers": result.config.workers,
            "seed": result.config.seed,
            "screen_top_n": result.screening.top_n,
            "fast_pair_limit": len(result.fast_results),
            "final_pair_limit": len(result.final_results),
            "cache_size": result.cache_size,
            "execution_time_s": result.execution_time_s,
            "physics": result.config.physics.to_dict(),
            "config": result.config.to_dict(),
        },
    )
    (other_dir / "pairwise_run.log").write_text(
        "\n".join(
            [
                f"screening_count={len(result.screening.results)}",
                f"top_powders={len(result.screening.top_powders)}",
                f"fast_pairs={len(result.fast_results)}",
                f"final_pairs={len(result.final_results)}",
                f"cache_size={result.cache_size}",
                f"execution_time_s={result.execution_time_s}",
                *result.config.physics.log_lines(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    return output_root


def save_triplet_optimization(
    result: TripletOptimizationResult,
    output_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Сохранить результаты тройки и три итоговые карты состава."""
    tables_dir = output_root / "Tables"
    graphs_dir = output_root / "Graphs"
    other_dir = output_root / "Other"
    for directory in (tables_dir, graphs_dir, other_dir):
        directory.mkdir(parents=True, exist_ok=True)

    names = result.powder_names
    rows = [
        evaluation.to_row(names[0], names[1], component_names=names)
        for evaluation in result.evaluations
    ]
    _write_csv(tables_dir / "triplet_evaluations.csv", rows)
    _write_csv(tables_dir / "triplet_feasible_solutions.csv", [row for row in rows if row["feasible"]])
    _write_csv(tables_dir / "triplet_de_history.csv", result.history)
    _write_csv(
        tables_dir / "triplet_best_solution.csv",
        [result.best_evaluation.to_row(names[0], names[1], True, component_names=names)],
    )
    _write_json(other_dir / "triplet_run_metadata.json", {
        "python_version": sys.version,
        "platform": platform.platform(),
        "powder_names": list(names),
        "workers": result.config.workers,
        "seed": result.config.seed,
        "physics": result.config.physics.to_dict(),
        "config": result.config.to_dict(),
    })
    _write_json(other_dir / "triplet_summary.json", result.summary())
    (other_dir / "triplet_run.log").write_text(
        "\n".join(
            [
                f"powder_names={names}",
                f"stop_reason={result.stop_reason}",
                f"execution_time_s={result.execution_time_s}",
                f"evaluations={len(result.evaluations)}",
                f"best_feasible={result.best_feasible is not None}",
                *result.config.physics.log_lines(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    best_point = result.best_evaluation.point
    experiment = MixtureSensitivityExperiment(
        delta_kg_m3=result.best_evaluation.delta_kg_m3,
        charge_ratio=result.best_evaluation.charge_ratio,
        n_cells=result.config.n_cells,
        cfl=result.config.cfl,
        dt_s=result.config.dt_s,
        integration_method=result.config.integration_method,
        steps_max=result.config.steps_max,
        physics=result.config.physics,
        label="inverse_triplet_best",
    )
    temperature_labels = {
        result.config.temperatures_k[0]: "minus50",
        result.config.temperatures_k[1]: "normal",
        result.config.temperatures_k[2]: "hot",
    }
    for temperature in result.config.temperatures_k:
        data = build_mixture_input(experiment, names, best_point.fractions, temperature)
        direct_result = run_direct_problem(data)
        temperature_label = temperature_labels[temperature]
        _write_json_gzip(
            other_dir / f"triplet_best_layers_{temperature_label}.json.gz",
            direct_result.to_dict(include_layers=True),
        )

    _save_optimizer_graphs(graphs_dir, result)
    _save_final_composition_maps(
        result,
        graphs_dir,
        tables_dir,
        other_dir,
        categories=(1, 2, 3),
        progress_callback=progress_callback,
    )
    _notify_progress(progress_callback, "saving", 0, 1, {})
    _write_json(other_dir / "triplet_best_solution.json", result.summary())
    _notify_progress(progress_callback, "saving", 1, 1, {})
    return output_root


def save_all_compositions_optimization(
    result: AllCompositionOptimizationResult,
    output_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Сохранить полный W_pm batch, precision-уточнение и шесть карт."""
    tables_dir = output_root / "Tables"
    graphs_dir = output_root / "Graphs"
    other_dir = output_root / "Other"
    for directory in (tables_dir, graphs_dir, other_dir):
        directory.mkdir(parents=True, exist_ok=True)

    # Удалить только старые имена графиков этого же batch-режима, чтобы после
    # повторного запуска в каталоге не оставались вводящие в заблуждение карты
    # прежней версии pipeline. Исторические таблицы и чужие графики не трогаем.
    for stale_name in (
        "best_single_component_map.png",
        "best_two_component_map.png",
        "best_three_component_map.png",
        "mixture_progression.png",
        "mixture_progression_initial.png",
        "mixture_progression_intermediate.png",
        "mixture_progression_final.png",
        "best_two_component_criterion_map.png",
    ):
        (graphs_dir / stale_name).unlink(missing_ok=True)

    powder_rows = [
        item.to_row(index) for index, item in enumerate(result.screening.results, 1)
    ]
    _write_csv(tables_dir / "powder_full_grid_results.csv", powder_rows)
    _write_csv(tables_dir / "powder_fast_results.csv", powder_rows)
    # Историческое имя сохраняется как совместимый alias; строка stage внутри
    # файла явно указывает на полный перебор.
    _write_csv(tables_dir / "powder_screening.csv", powder_rows)
    single_full_grid_rows = [
        _optimization_row(item, "single_full_grid") for item in result.single_results
    ]
    _write_csv(tables_dir / "single_full_grid_results.csv", single_full_grid_rows)
    # Сохраняем историческое имя как совместимый alias, но строка явно
    # обозначает полный перебор, а не Fast DE.
    _write_csv(tables_dir / "single_fast_results.csv", single_full_grid_rows)
    _write_csv(
        tables_dir / "single_component_results.csv",
        [
            _optimization_row(item, "single_precision_grid")
            for item in result.final_single_results
        ],
    )
    _write_csv(
        tables_dir / "pair_fast_results.csv",
        [_optimization_row(item, "fast_pair") for item in result.fast_pair_results],
    )
    _write_csv(
        tables_dir / "pair_ranking.csv",
        [item.to_row() for item in result.pair_screening_results],
    )
    _write_csv(
        tables_dir / "fast_pair_results.csv",
        [_optimization_row(item, "fast_pair") for item in result.fast_pair_results],
    )
    _write_csv(
        tables_dir / "final_pair_results.csv",
        [_optimization_row(item, "final_pair") for item in result.final_pair_results],
    )
    _write_csv(
        tables_dir / "triplet_fast_results.csv",
        [_optimization_row(item, "fast_triplet") for item in result.fast_triplet_results],
    )
    _write_csv(
        tables_dir / "triplet_ranking.csv",
        [item.to_row() for item in result.triplet_screening_results],
    )
    _write_csv(
        tables_dir / "fast_triplet_results.csv",
        [_optimization_row(item, "fast_triplet") for item in result.fast_triplet_results],
    )
    _write_csv(
        tables_dir / "final_triplet_results.csv",
        [_optimization_row(item, "final_triplet") for item in result.final_triplet_results],
    )
    _write_csv(
        tables_dir / "precision_refinement_results.csv",
        [
            item.to_row()
            for item in (
                result.precision_single_results
                + result.precision_pair_results
                + result.precision_triplet_results
            )
        ],
    )
    _write_csv(
        tables_dir / "precision_best_results.csv",
        [
            min(
                group,
                key=lambda refinement: _category_result_sort_key(
                    (refinement.source_result, refinement.refined_evaluation)
                ),
            ).to_row()
            for group in (
                result.precision_single_results,
                result.precision_pair_results,
                result.precision_triplet_results,
            )
            if group
        ],
    )
    _write_csv(
        tables_dir / "final_summary.csv",
        _format_final_summary_csv_rows(result.final_summary_rows()),
    )
    _write_json(other_dir / "all_compositions_summary.json", result.summary())
    _write_json(
        other_dir / "all_compositions_metadata.json",
        {
            "algorithm_version": W_PM_ALGORITHM_VERSION,
            "log_format_version": W_PM_LOG_FORMAT_VERSION,
            "python_version": sys.version,
            "platform": platform.platform(),
            "workers": result.config.workers,
            "seed": result.config.seed,
            "screen_top_n": result.screening.top_n,
            "single_full_grid_count": len(result.single_results),
            "single_precision_grid_count": len(result.precision_single_results),
            "selected_powders_count": len(result.screening.top_powders),
            "fast_pair_limit": len(result.fast_pair_results),
            "final_pair_limit": len(result.final_pair_results),
            "fast_triplet_limit": len(result.fast_triplet_results),
            "final_triplet_limit": len(result.final_triplet_results),
            "pair_ranking_count": len(result.pair_screening_results),
            "triplet_ranking_count": len(result.triplet_screening_results),
            "precision_single_count": len(result.precision_single_results),
            "precision_pair_count": len(result.precision_pair_results),
            "precision_triplet_count": len(result.precision_triplet_results),
            "precision_top_per_category": PRECISION_TOP_PER_CATEGORY,
            "precision_delta_step_kg_m3": PRECISION_DELTA_STEP_KG_M3,
            "precision_omega_over_q_step": PRECISION_CHARGE_RATIO_STEP,
            "precision_delta_radius_kg_m3": PRECISION_DELTA_RADIUS_KG_M3,
            "precision_omega_over_q_radius": PRECISION_CHARGE_RATIO_RADIUS,
            "single_final_top": DEFAULT_SINGLE_FINAL_TOP,
            "single_final_stride": DEFAULT_SINGLE_FINAL_STRIDE,
            "pair_powder_stride": DEFAULT_PAIR_POWDER_STRIDE,
            "pair_final_top": DEFAULT_PAIR_FINAL_TOP,
            "pair_final_stride": DEFAULT_PAIR_FINAL_STRIDE,
            "triplet_final_top": DEFAULT_TRIPLET_FINAL_TOP,
            "triplet_final_stride": DEFAULT_TRIPLET_FINAL_STRIDE,
            "stage_times_s": result.stage_times_s,
            "cache_size": result.cache_size,
            "execution_time_s": result.execution_time_s,
            "physics": result.config.physics.to_dict(),
            "config": result.config.to_dict(),
        },
    )
    (other_dir / "all_compositions_run.log").write_text(
        "\n".join(
            [
                f"algorithm_version={W_PM_ALGORITHM_VERSION}",
                f"log_format_version={W_PM_LOG_FORMAT_VERSION}",
                f"single_full_grid={len(result.single_results)}",
                f"single_precision_grid={len(result.precision_single_results)}",
                f"selected_powders={len(result.screening.top_powders)}",
                f"pair_fast={len(result.fast_pair_results)}",
                f"pair_final={len(result.final_pair_results)}",
                f"triplet_fast={len(result.fast_triplet_results)}",
                f"triplet_final={len(result.final_triplet_results)}",
                f"precision_single={len(result.precision_single_results)}",
                f"precision_pair={len(result.precision_pair_results)}",
                f"precision_triplet={len(result.precision_triplet_results)}",
                f"precision_delta_step_kg_m3={PRECISION_DELTA_STEP_KG_M3}",
                f"precision_omega_over_q_step={PRECISION_CHARGE_RATIO_STEP}",
                f"single_coarse_grid_points={len(result.single_results[0].evaluations) if result.single_results else 0}",
                f"single_precision_grid_points={len(result.precision_single_results[0].evaluations) if result.precision_single_results else 0}",
                *[
                    f"stage_{name}_time_s={value}"
                    for name, value in sorted(result.stage_times_s.items())
                ],
                "single_full_grid_complete=true",
                "single_precision_grid_complete=true",
                f"cache_size={result.cache_size}",
                f"execution_time_s={result.execution_time_s}",
                *result.config.physics.log_lines(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _save_all_composition_maps(result, graphs_dir, tables_dir, other_dir, progress_callback)
    _notify_progress(progress_callback, "saving", 0, 1, {})
    _write_json(other_dir / "all_compositions_best.json", result.summary())
    _notify_progress(progress_callback, "saving", 1, 1, {})
    return output_root


def verify_inverse_best(
    result: Any,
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
        physics=result.config.physics,
        label="inverse_high_accuracy",
    )
    component_names = _result_component_names(result)
    point = evaluate_composition(experiment, component_names, best.point.fractions)
    return {
        "powder_names": list(component_names),
        "powder_a": component_names[0],
        "powder_b": component_names[1],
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
