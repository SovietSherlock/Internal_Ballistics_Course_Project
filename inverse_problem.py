"""Анализ чувствительности многокомпонентного порохового заряда.

Модуль реализует первые этапы обратной задачи: фиксирует проектную точку,
перебирает массовые доли компонентов, определяет минимальную значимую долю и
подготавливает данные для последующей оптимизации смеси. Сам прямой расчёт
выполняется только через :func:`direct_problem.run_direct_problem`.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import platform
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

from direct_problem import (
    DirectProblemInput,
    DirectProblemResult,
    PowderSpec,
    PROJECT_ROOT,
    run_direct_problem,
)


DEFAULT_INVERSE_RESULTS_BASE_ROOT = PROJECT_ROOT / "Results" / "Inverse problem"
DEFAULT_INVERSE_RESULTS_ROOT = DEFAULT_INVERSE_RESULTS_BASE_ROOT / "W_pm"
DEFAULT_ALPHA_GRID = (
    0.0,
    0.001,
    0.002,
    0.005,
    0.01,
    0.02,
    0.05,
    0.10,
    0.20,
    0.30,
    0.40,
    0.50,
    0.60,
    0.70,
    0.80,
    0.90,
    1.0,
)
TARGET_TOLERANCE_M_S = 1e-6


@dataclass(frozen=True)
class InversePhysicsConfig:
    """Физическая конфигурация обратных расчётов.

    Методическая валидация прямой задачи использует собственный контракт
    ``reference_test_input`` и намеренно не зависит от этого класса. Для
    обратных задач конфигурация задаётся явно, чтобы атмосферное
    противодавление и теплообмен не исчезали при передаче задания в рабочий
    процесс или при восстановлении лучшего решения.
    """

    p_0a_pa: float = 0.0
    shock_wave: bool = False
    k_air: float = 1.4
    c_0a_m_s: float = 340.0
    heat_enabled: bool = False
    heat_barrel: bool = False
    Pr: float = 0.74
    mu_0: float = 0.175e-4
    T_cs: float = 628.0
    T_0s: float = 273.0
    c_b: float = 500.0
    rho_b: float = 7900.0
    lambda_b: float = 40.0
    lambda_g: float = 0.2218

    @classmethod
    def engineering(cls) -> "InversePhysicsConfig":
        """Вернуть физическую конфигурацию инженерных обратных задач."""
        return cls(
            p_0a_pa=101325.0,
            shock_wave=True,
            heat_enabled=True,
            heat_barrel=True,
        )

    @classmethod
    def legacy_validation(cls) -> "InversePhysicsConfig":
        """Вернуть режим старых расчётов без внешней физики."""
        return cls()

    @property
    def mode(self) -> str:
        """Человекочитаемый идентификатор физического режима."""
        if (
            self.p_0a_pa == 0.0
            and not self.shock_wave
            and not self.heat_enabled
            and not self.heat_barrel
        ):
            return "legacy_no_heat_no_windage"
        return "inverse_engineering"

    @property
    def is_engineering(self) -> bool:
        """Проверить обязательный физический профиль инженерных batch-расчётов."""
        return (
            math.isclose(self.p_0a_pa, 101325.0, rel_tol=0.0, abs_tol=1e-6)
            and self.shock_wave
            and self.heat_enabled
            and self.heat_barrel
        )

    def validate(self) -> list[str]:
        """Проверить физические параметры до формирования входного контракта."""
        issues: list[str] = []
        non_negative = {"p_0a_pa": self.p_0a_pa, "Pr": self.Pr}
        positive = {
            "k_air": self.k_air,
            "c_0a_m_s": self.c_0a_m_s,
            "mu_0": self.mu_0,
            "T_cs": self.T_cs,
            "T_0s": self.T_0s,
            "c_b": self.c_b,
            "rho_b": self.rho_b,
            "lambda_b": self.lambda_b,
            "lambda_g": self.lambda_g,
        }
        for name, value in non_negative.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                issues.append(f"{name} должен быть конечным неотрицательным числом")
        for name, value in positive.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                issues.append(f"{name} должен быть конечным положительным числом")
        if not isinstance(self.shock_wave, bool):
            issues.append("shock_wave должен быть логическим значением")
        if not isinstance(self.heat_enabled, bool):
            issues.append("heat_enabled должен быть логическим значением")
        if not isinstance(self.heat_barrel, bool):
            issues.append("heat_barrel должен быть логическим значением")
        return issues

    def windage_options(self) -> dict[str, Any]:
        """Сформировать секцию ``windage`` для ``pyballistics``."""
        return {
            "shock_wave": self.shock_wave,
            "p_0a": self.p_0a_pa,
            "k_air": self.k_air,
            "c_0a": self.c_0a_m_s,
        }

    def heat_options(self) -> dict[str, Any]:
        """Сформировать секцию ``heat`` для ``pyballistics``.

        Параметры площади теплоотдачи и начальной температуры стенки не
        задаются намеренно: библиотека рассчитывает их как ``4*W_0/d`` и
        ``T_0`` соответственно для каждого конкретного входа.
        """
        return {
            "enabled": self.heat_enabled,
            "heat_barrel": self.heat_barrel,
            "Pr": self.Pr,
            "mu_0": self.mu_0,
            "T_cs": self.T_cs,
            "T_0s": self.T_0s,
            "c_b": self.c_b,
            "rho_b": self.rho_b,
            "lambda_b": self.lambda_b,
            "lambda_g": self.lambda_g,
        }

    def to_dict(self) -> dict[str, Any]:
        """Вернуть JSON-совместимое описание физической конфигурации."""
        return {
            "mode": self.mode,
            "windage": self.windage_options(),
            "heat": self.heat_options(),
            "F_0_mode": "auto:4*W_0/d",
            "T_w0_mode": "auto:T_0",
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "InversePhysicsConfig":
        """Восстановить конфигурацию из сохранённых метаданных запуска."""
        windage = payload.get("windage", {})
        heat = payload.get("heat", {})
        if not isinstance(windage, Mapping) or not isinstance(heat, Mapping):
            raise SensitivityInputError("physics.windage и physics.heat должны быть объектами")
        result = cls(
            p_0a_pa=float(windage.get("p_0a", 0.0)),
            shock_wave=bool(windage.get("shock_wave", False)),
            k_air=float(windage.get("k_air", 1.4)),
            c_0a_m_s=float(windage.get("c_0a", 340.0)),
            heat_enabled=bool(heat.get("enabled", False)),
            heat_barrel=bool(heat.get("heat_barrel", False)),
            Pr=float(heat.get("Pr", 0.74)),
            mu_0=float(heat.get("mu_0", 0.175e-4)),
            T_cs=float(heat.get("T_cs", 628.0)),
            T_0s=float(heat.get("T_0s", 273.0)),
            c_b=float(heat.get("c_b", 500.0)),
            rho_b=float(heat.get("rho_b", 7900.0)),
            lambda_b=float(heat.get("lambda_b", 40.0)),
            lambda_g=float(heat.get("lambda_g", 0.2218)),
        )
        issues = result.validate()
        if issues:
            raise SensitivityInputError("; ".join(issues))
        return result

    def signature(self) -> tuple[Any, ...]:
        """Стабильная часть ключа кэша, зависящая от физической модели."""
        return (
            round(self.p_0a_pa, 9),
            self.shock_wave,
            round(self.k_air, 9),
            round(self.c_0a_m_s, 9),
            self.heat_enabled,
            self.heat_barrel,
            round(self.Pr, 9),
            round(self.mu_0, 12),
            round(self.T_cs, 9),
            round(self.T_0s, 9),
            round(self.c_b, 9),
            round(self.rho_b, 9),
            round(self.lambda_b, 9),
            round(self.lambda_g, 12),
        )

    def log_lines(self) -> list[str]:
        """Подготовить единый набор строк физической конфигурации для логов."""
        return [
            f"calculation_mode={self.mode}",
            f"p_0a={self.p_0a_pa}",
            f"shock_wave={self.shock_wave}",
            f"k_air={self.k_air}",
            f"c_0a={self.c_0a_m_s}",
            f"heat_enabled={self.heat_enabled}",
            f"heat_barrel={self.heat_barrel}",
            f"heat_Pr={self.Pr}",
            f"heat_mu_0={self.mu_0}",
            f"heat_T_cs={self.T_cs}",
            f"heat_T_0s={self.T_0s}",
            f"heat_c_b={self.c_b}",
            f"heat_rho_b={self.rho_b}",
            f"heat_lambda_b={self.lambda_b}",
            f"heat_lambda_g={self.lambda_g}",
            "heat_F_0=auto:4*W_0/d",
            "heat_T_w0=auto:T_0",
        ]

METRIC_SCALES = {
    "p_max_plus20_mpa": 350.0,
    "p_m_max_minus50_mpa": 350.0,
    "p_m_max_plus20_mpa": 350.0,
    "p_m_max_plus50_mpa": 350.0,
    "p_muzzle_plus50_mpa": 100.0,
    "l_m_plus20_m": 7.62,
    "eta_e_plus20": 0.6,
}
METRIC_KEYS = (
    "p_max_plus20_mpa",
    "p_m_max_minus50_mpa",
    "p_m_max_plus50_mpa",
    "p_muzzle_plus50_mpa",
    "l_m_plus20_m",
    "eta_e_plus20",
    "W_pm_plus20_m3",
)


class SensitivityInputError(ValueError):
    """Ошибка параметров эксперимента анализа чувствительности."""


@dataclass(frozen=True)
class MixtureSensitivityExperiment:
    """Фиксированная проектная точка для анализа состава смеси.

    Ключевые фиксированные параметры эксперимента явно представлены полями
    ``delta_kg_m3``, ``charge_ratio`` и температурами ``cold_temperature_k``,
    ``normal_temperature_k`` и ``hot_temperature_k``. При изменении массовых
    долей общая масса заряда и объём каморы не меняются. Параметры ``B`` и ``eta_rm`` из приближённой
    методики не передаются в точный ``pyballistics``-расчёт: полнота сгорания
    определяется по полученным расчётным слоям.
    """

    q: float = 43.56
    d: float = 0.1524
    n_S: float = 1.04
    phi_1: float = 1.02
    p_0: float = 30e6
    p_ign_0: float = 5e6
    delta_kg_m3: float = 800.0
    charge_ratio: float = 0.20
    cold_temperature_k: float = 223.15
    normal_temperature_k: float = 293.15
    hot_temperature_k: float = 323.15
    target_velocity_m_s: float = 700.0
    max_barrel_length_m: float = 7.62
    max_pressure_mpa: float = 350.0
    max_muzzle_pressure_hot_mpa: float = 100.0
    max_burn_position_ratio: float = 0.6
    n_cells: int = 300
    cfl: float = 0.9
    dt_s: float = 1e-6
    integration_method: str = "rk4"
    steps_max: int = 100_000
    significance_fraction: float = 0.05
    alpha_grid: tuple[float, ...] = DEFAULT_ALPHA_GRID
    # По умолчанию объект остаётся совместимым со старыми точечными
    # исследованиями. Инженерные обратные задачи получают режим явно через
    # ``InversePhysicsConfig.engineering()``.
    physics: InversePhysicsConfig = field(default_factory=InversePhysicsConfig.legacy_validation)
    label: str = "variant_17_mixture_sensitivity"

    @property
    def total_charge_kg(self) -> float:
        """Общая масса порохового заряда."""
        return self.q * self.charge_ratio

    @property
    def delta(self) -> float:
        """Краткий алиас фиксированной плотности заряжания ``Delta``."""
        return self.delta_kg_m3

    @property
    def omega_over_q(self) -> float:
        """Фиксированное отношение ``omega/q``."""
        return self.charge_ratio

    @property
    def T0(self) -> float:
        """Нормальная температура эксперимента ``T0``."""
        return self.normal_temperature_k

    @property
    def omega_kg(self) -> float:
        """Общая масса пороха ``omega``."""
        return self.total_charge_kg

    @property
    def W_0_m3(self) -> float:
        """Объём каморы из фиксированных Delta и omega/q."""
        return self.total_charge_kg / self.delta_kg_m3

    @property
    def fixed_parameters(self) -> dict[str, Any]:
        """Явная запись неизменяемых параметров эксперимента."""
        return {
            "Delta": self.delta_kg_m3,
            "Delta_kg_m3": self.delta_kg_m3,
            "omega/q": self.charge_ratio,
            "omega_over_q": self.charge_ratio,
            "omega_kg": self.total_charge_kg,
            "total_charge_kg": self.total_charge_kg,
            "W_0_m3": self.W_0_m3,
            "T_minus50_K": self.cold_temperature_k,
            "T0_normal_K": self.normal_temperature_k,
            "T0_hot_K": self.hot_temperature_k,
            "q_kg": self.q,
            "d_m": self.d,
            "n_S": self.n_S,
            "n_cells": self.n_cells,
            "CFL": self.cfl,
            "dt_s": self.dt_s,
            "integration_method": self.integration_method,
            "physics": self.physics.to_dict(),
        }

    def validate(self) -> list[str]:
        """Проверить параметры фиксированной проектной точки."""
        issues: list[str] = []
        issues.extend(self.physics.validate())
        positive = {
            "q": self.q,
            "d": self.d,
            "n_S": self.n_S,
            "phi_1": self.phi_1,
            "p_0": self.p_0,
            "p_ign_0": self.p_ign_0,
            "delta_kg_m3": self.delta_kg_m3,
            "charge_ratio": self.charge_ratio,
            "cold_temperature_k": self.cold_temperature_k,
            "normal_temperature_k": self.normal_temperature_k,
            "hot_temperature_k": self.hot_temperature_k,
            "target_velocity_m_s": self.target_velocity_m_s,
            "max_barrel_length_m": self.max_barrel_length_m,
            "max_pressure_mpa": self.max_pressure_mpa,
            "max_muzzle_pressure_hot_mpa": self.max_muzzle_pressure_hot_mpa,
            "max_burn_position_ratio": self.max_burn_position_ratio,
            "dt_s": self.dt_s,
            "significance_fraction": self.significance_fraction,
        }
        for name, value in positive.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                issues.append(f"{name} должен быть конечным положительным числом")
        if not isinstance(self.n_cells, int) or self.n_cells <= 0:
            issues.append("n_cells должен быть положительным целым числом")
        if not 0 < self.cfl <= 1:
            issues.append("CFL должен находиться в интервале (0, 1]")
        if self.integration_method not in {"euler", "rk2", "rk4"}:
            issues.append("integration_method должен быть euler, rk2 или rk4")
        if not self.alpha_grid:
            issues.append("alpha_grid не должен быть пустым")
        elif any(not 0 <= alpha <= 1 for alpha in self.alpha_grid):
            issues.append("все значения alpha должны находиться в интервале [0, 1]")
        elif not math.isclose(sum(self.alpha_grid[:1]), 0.0, abs_tol=1e-12):
            issues.append("alpha_grid должен начинаться с alpha=0")
        if len(self.alpha_grid) < 3:
            issues.append("alpha_grid должен содержать минимум три точки")
        return issues


@dataclass
class MixturePoint:
    """Результаты двух- или многокомпонентной точки состава."""

    component_names: tuple[str, ...]
    fractions: tuple[float, ...]
    masses_kg: tuple[float, ...]
    metrics: dict[str, float | None]
    margins: dict[str, float | None]
    constraint_flags: dict[str, bool]
    feasible: bool
    status: str
    diagnostics: list[str] = field(default_factory=list)
    normal_case: dict[str, Any] = field(default_factory=dict)
    hot_case: dict[str, Any] = field(default_factory=dict)

    def to_row(self) -> dict[str, Any]:
        """Преобразовать точку состава в строку CSV."""
        row: dict[str, Any] = {
            "status": self.status,
            "feasible": self.feasible,
            "diagnostics": "; ".join(self.diagnostics),
            "p_max_plus20_mpa": self.metrics.get("p_max_plus20_mpa"),
            "p_muzzle_plus50_mpa": self.metrics.get("p_muzzle_plus50_mpa"),
            "v_mz_minus50_m_s": self.metrics.get("v_mz_minus50_m_s"),
            "v_mz_plus20_m_s": self.metrics.get("v_mz_plus20_m_s"),
            "v_mz_plus50_m_s": self.metrics.get("v_mz_plus50_m_s"),
            "l_m_minus50_m": self.metrics.get("l_m_minus50_m"),
            "l_m_plus20_m": self.metrics.get("l_m_plus20_m"),
            "l_m_plus50_m": self.metrics.get("l_m_plus50_m"),
            "p_m_max_minus50_mpa": self.metrics.get("p_m_max_minus50_mpa"),
            "p_m_max_plus20_mpa": self.metrics.get("p_m_max_plus20_mpa"),
            "p_m_max_plus50_mpa": self.metrics.get("p_m_max_plus50_mpa"),
            "eta_e_plus20": self.metrics.get("eta_e_plus20"),
            "Z_B5": self.metrics.get("Z_B5"),
            "abs_Z_B5": self.metrics.get("abs_Z_B5"),
            "W_0_m3": self.metrics.get("W_0_m3"),
            "W_pm_plus20_m3": self.metrics.get("W_pm_plus20_m3"),
            "W_pm_max_m3": self.metrics.get("W_pm_max_m3"),
            "W_pm_max_temperature_C": self.metrics.get("W_pm_max_temperature_C"),
            "target_reached_minus50": self.constraint_flags.get("target_minus50", False),
            "target_reached_plus20": self.constraint_flags.get("target_plus20", False),
            "target_reached_plus50": self.constraint_flags.get("target_plus50", False),
            "pressure_limit_passed": self.constraint_flags.get("pressure", False),
            "pressure_minus50_limit_passed": self.constraint_flags.get(
                "pressure_minus50", False
            ),
            "pressure_plus20_limit_passed": self.constraint_flags.get(
                "pressure_plus20", False
            ),
            "pressure_plus50_limit_passed": self.constraint_flags.get(
                "pressure_plus50", False
            ),
            "muzzle_pressure_hot_limit_passed": self.constraint_flags.get(
                "muzzle_pressure_hot", False
            ),
            "length_limit_passed": self.constraint_flags.get("length", False),
            "burn_position_limit_passed": self.constraint_flags.get("burn_position", False),
            "pressure_margin_mpa": self.margins.get("pressure_mpa"),
            "pressure_margin_minus50_mpa": self.margins.get("pressure_minus50_mpa"),
            "pressure_margin_plus20_mpa": self.margins.get("pressure_plus20_mpa"),
            "pressure_margin_plus50_mpa": self.margins.get("pressure_plus50_mpa"),
            "muzzle_pressure_hot_margin_mpa": self.margins.get("muzzle_pressure_hot_mpa"),
            "length_margin_m": self.margins.get("length_m"),
            "burn_position_margin": self.margins.get("burn_position"),
        }
        for index, (name, fraction, mass) in enumerate(
            zip(self.component_names, self.fractions, self.masses_kg), start=1
        ):
            row[f"component_{index}"] = name
            row[f"alpha_{index}"] = fraction
            row[f"mass_percent_{index}"] = 100.0 * fraction
            row[f"omega_{index}_kg"] = mass
        # Дополнительные температурные показатели оптимизатора Z_B5. Они
        # добавляются условно, поэтому обычные W_pm-таблицы не получают
        # пустые столбцы для неиспользуемых температурных режимов.
        for stage in ("minus50", "minus25", "zero", "plus20", "plus35", "plus50"):
            for prefix, suffix in (
                ("v_mz", "_m_s"),
                ("l_m", "_m"),
                ("p_m_max", "_mpa"),
                ("relative_l_m_deviation", ""),
                ("W_pm", "_m3"),
            ):
                key = f"{prefix}_{stage}{suffix}"
                if key in self.metrics:
                    row[key] = self.metrics[key]
            target_key = f"target_{stage}"
            if target_key in self.constraint_flags:
                row[f"target_reached_{stage}"] = self.constraint_flags[target_key]
            margin_key = f"pressure_margin_{stage}_mpa"
            if margin_key in self.margins:
                row[margin_key] = self.margins[margin_key]
        for key in (
            "J_T_length",
            "abs_J_T_length",
            "L_max_m",
            "l_m_max_m",
            "L_max_temperature_C",
        ):
            if key in self.metrics:
                row[key] = self.metrics[key]
        return row


@dataclass
class SensitivityStudyResult:
    """Полный результат анализа чувствительности одной пары компонентов."""

    experiment: MixtureSensitivityExperiment
    component_names: tuple[str, ...]
    points: list[MixturePoint]
    thresholds: list[dict[str, Any]]
    best_point: MixturePoint | None
    selected_alphas: tuple[float, ...]
    diagnostics: list[str] = field(default_factory=list)

    @property
    def recommended_step(self) -> float | None:
        """Минимальный подтверждённый шаг по доле среди метрик."""
        values = [
            float(row["alpha_min"])
            for row in self.thresholds
            if row.get("confirmed") and row.get("alpha_min") is not None
        ]
        return min(values) if values else None

    @property
    def theoretical_max_components(self) -> int | None:
        """Теоретическая верхняя оценка числа компонентов по общему шагу."""
        step = self.recommended_step
        return math.floor(1.0 / step) if step and step > 0 else None

    def summary(self) -> dict[str, Any]:
        """Сериализуемая сводка исследования."""
        return {
            "component_names": list(self.component_names),
            "fixed_parameters": self.experiment.fixed_parameters,
            "points_count": len(self.points),
            "thresholds": self.thresholds,
            "recommended_step": self.recommended_step,
            "theoretical_max_components": self.theoretical_max_components,
            "individual_threshold_estimate": estimate_max_effective_components(self.thresholds),
            "best_point": self.best_point.to_row() if self.best_point else None,
            "diagnostics": self.diagnostics,
        }


def generate_alpha_grid(values: Iterable[float] = DEFAULT_ALPHA_GRID) -> tuple[float, ...]:
    """Нормализовать и проверить сетку массовых долей."""
    normalized: list[float] = []
    for value in values:
        numeric = float(value)
        if not math.isfinite(numeric):
            raise SensitivityInputError("Сетка alpha не должна содержать NaN или бесконечность")
        normalized.append(round(numeric, 12))
    result = tuple(sorted(set(normalized)))
    if not result or result[0] != 0.0:
        raise SensitivityInputError("Сетка alpha должна содержать значение 0")
    if any(value < 0 or value > 1 for value in result):
        raise SensitivityInputError("Значения alpha должны находиться в [0, 1]")
    return result


def generate_composition_grid(
    component_count: int, step: float
) -> list[tuple[float, ...]]:
    """Сформировать сетку составов на симплексе массовых долей."""
    if not isinstance(component_count, int) or component_count < 2:
        raise SensitivityInputError("Для сетки состава требуется минимум два компонента")
    if (
        not isinstance(step, (int, float))
        or not math.isfinite(float(step))
        or step <= 0
        or step > 1
    ):
        raise SensitivityInputError("step должен находиться в интервале (0, 1]")
    units = round(1.0 / step)
    if not math.isclose(units * step, 1.0, rel_tol=1e-9, abs_tol=1e-9):
        raise SensitivityInputError("step должен точно делить единицу состава")

    compositions: list[tuple[float, ...]] = []

    def compose(remaining: int, count: int, prefix: tuple[int, ...]) -> None:
        if count == 1:
            compositions.append(tuple(((*prefix, remaining)[i] / units) for i in range(component_count)))
            return
        for value in range(remaining + 1):
            compose(remaining - value, count - 1, (*prefix, value))

    compose(units, component_count, ())
    return compositions


def build_mixture_input(
    experiment: MixtureSensitivityExperiment,
    component_names: Sequence[str],
    fractions: Sequence[float],
    temperature_k: float,
) -> DirectProblemInput:
    """Создать входной контракт прямой задачи для заданного состава."""
    names = tuple(component_names)
    alpha = tuple(float(value) for value in fractions)
    if len(names) != len(alpha) or len(names) < 2:
        raise SensitivityInputError("Число компонентов и массовых долей должно совпадать")
    if any(value < 0 or value > 1 for value in alpha):
        raise SensitivityInputError("Массовые доли должны находиться в [0, 1]")
    if not math.isclose(sum(alpha), 1.0, rel_tol=0, abs_tol=1e-9):
        raise SensitivityInputError("Сумма массовых долей должна быть равна 1")
    if not any(
        math.isclose(temperature_k, candidate)
        for candidate in (
            experiment.cold_temperature_k,
            experiment.normal_temperature_k,
            experiment.hot_temperature_k,
        )
    ):
        raise SensitivityInputError("Температура не входит в набор эксперимента")

    total_charge = experiment.total_charge_kg
    powders = tuple(
        PowderSpec(omega=total_charge * fraction, dbname=name)
        for name, fraction in zip(names, alpha)
        if fraction > 1e-12
    )
    if not powders:
        raise SensitivityInputError("Состав не содержит компонента с положительной долей")

    return DirectProblemInput(
        q=experiment.q,
        d=experiment.d,
        W_0=experiment.W_0_m3,
        powders=powders,
        phi_1=experiment.phi_1,
        p_0=experiment.p_0,
        p_ign_0=experiment.p_ign_0,
        T_0=temperature_k,
        n_S=experiment.n_S,
        meta_termo={"dt": experiment.dt_s, "method": experiment.integration_method},
        meta_lagrange={"n_cells": experiment.n_cells, "CFL": experiment.cfl},
        heat=experiment.physics.heat_options(),
        windage=experiment.physics.windage_options(),
        stop_conditions={
            "v_p": experiment.target_velocity_m_s,
            "x_p": experiment.max_barrel_length_m,
            "steps_max": experiment.steps_max,
        },
        label=f"{experiment.label}:{'+'.join(names)}:{temperature_k:g}K",
    )


def _run_case(
    experiment: MixtureSensitivityExperiment,
    component_names: Sequence[str],
    fractions: Sequence[float],
    temperature_k: float,
) -> tuple[dict[str, Any], DirectProblemResult]:
    """Выполнить один прямой расчёт и нормализовать его состояние."""
    data = build_mixture_input(experiment, component_names, fractions, temperature_k)
    result = run_direct_problem(data)
    summary = result.summary
    final_velocity = summary.get("final_velocity_m_s")
    final_position = summary.get("final_position_m")
    target_reached = bool(
        result.is_success
        and result.stop_reason == "v_p"
        and final_velocity is not None
        and final_position is not None
        and final_velocity + TARGET_TOLERANCE_M_S >= experiment.target_velocity_m_s
        and final_position <= experiment.max_barrel_length_m + 1e-9
    )
    case = {
        "status": result.status,
        "stop_reason": result.stop_reason,
        "target_reached": target_reached,
        "final_velocity_m_s": final_velocity,
        "final_position_m": final_position,
        "summary": summary,
        "diagnostics": list(result.diagnostics),
    }
    return case, result


def evaluate_composition(
    experiment: MixtureSensitivityExperiment,
    component_names: Sequence[str],
    fractions: Sequence[float],
) -> MixturePoint:
    """Рассчитать состав при холодной, нормальной и горячей температурах."""
    names = tuple(component_names)
    alpha = tuple(float(value) for value in fractions)
    cold_case, _ = _run_case(experiment, names, alpha, experiment.cold_temperature_k)
    normal_case, _ = _run_case(experiment, names, alpha, experiment.normal_temperature_k)
    hot_case, _ = _run_case(experiment, names, alpha, experiment.hot_temperature_k)
    cold_summary = cold_case["summary"]
    normal_summary = normal_case["summary"]
    hot_summary = hot_case["summary"]

    cold_length = cold_case["final_position_m"]
    normal_length = normal_case["final_position_m"]
    hot_length = hot_case["final_position_m"]
    length = normal_length if normal_case["target_reached"] else None
    burn_position = normal_summary.get("position_at_full_burn_projectile_m")
    eta = burn_position / normal_length if normal_length and burn_position is not None else None
    W_pm = (
        experiment.W_0_m3 + math.pi * experiment.n_S * experiment.d**2 / 4.0 * length
        if length is not None
        else None
    )
    pressure_values = {
        "minus50": cold_summary.get("max_mean_pressure_mpa"),
        "plus20": normal_summary.get("max_mean_pressure_mpa"),
        "plus50": hot_summary.get("max_mean_pressure_mpa"),
    }
    pressure_flags = {
        stage: value is not None and value <= experiment.max_pressure_mpa
        for stage, value in pressure_values.items()
    }
    metrics: dict[str, float | None] = {
        "v_mz_minus50_m_s": cold_case["final_velocity_m_s"],
        "p_max_plus20_mpa": normal_summary.get("max_mean_pressure_mpa"),
        "p_muzzle_plus50_mpa": hot_summary.get("muzzle_mean_pressure_mpa")
        if hot_case["target_reached"]
        else None,
        "l_m_minus50_m": cold_length,
        "v_mz_plus20_m_s": normal_case["final_velocity_m_s"],
        "v_mz_plus50_m_s": hot_case["final_velocity_m_s"],
        "l_m_plus20_m": normal_length,
        "l_m_plus50_m": hot_length,
        "p_m_max_minus50_mpa": pressure_values["minus50"],
        "p_m_max_plus20_mpa": normal_summary.get("max_mean_pressure_mpa"),
        "p_m_max_plus50_mpa": hot_summary.get("max_mean_pressure_mpa"),
        "eta_e_plus20": eta,
        "W_pm_plus20_m3": W_pm,
    }
    flags = {
        "target_minus50": cold_case["target_reached"],
        "target_plus20": normal_case["target_reached"],
        "target_plus50": hot_case["target_reached"],
        # Ограничение среднего баллистического давления из методики относится
        # к нормальным условиям выстрела (+20 °C). Остальные температурные
        # значения сохраняются отдельными диагностическими флагами.
        "pressure": pressure_flags["plus20"],
        "pressure_minus50": pressure_flags["minus50"],
        "pressure_plus20": pressure_flags["plus20"],
        "pressure_plus50": pressure_flags["plus50"],
        "muzzle_pressure_hot": (
            metrics["p_muzzle_plus50_mpa"] is not None
            and metrics["p_muzzle_plus50_mpa"] <= experiment.max_muzzle_pressure_hot_mpa
        ),
        "length": length is not None and length <= experiment.max_barrel_length_m,
        "burn_position": eta is not None and eta <= experiment.max_burn_position_ratio,
    }
    margins = {
        # Общий запас по ограничению относится к нормальному режиму.
        "pressure_mpa": (
            experiment.max_pressure_mpa - pressure_values["plus20"]
            if pressure_values["plus20"] is not None
            else None
        ),
        "pressure_minus50_mpa": (
            experiment.max_pressure_mpa - pressure_values["minus50"]
            if pressure_values["minus50"] is not None
            else None
        ),
        "pressure_plus20_mpa": (
            experiment.max_pressure_mpa - pressure_values["plus20"]
            if pressure_values["plus20"] is not None
            else None
        ),
        "pressure_plus50_mpa": (
            experiment.max_pressure_mpa - pressure_values["plus50"]
            if pressure_values["plus50"] is not None
            else None
        ),
        "muzzle_pressure_hot_mpa": (
            experiment.max_muzzle_pressure_hot_mpa - metrics["p_muzzle_plus50_mpa"]
            if metrics["p_muzzle_plus50_mpa"] is not None
            else None
        ),
        "length_m": (
            experiment.max_barrel_length_m - length if length is not None else None
        ),
        "burn_position": (
            experiment.max_burn_position_ratio - eta if eta is not None else None
        ),
    }
    diagnostics = [
        *cold_case["diagnostics"],
        *normal_case["diagnostics"],
        *hot_case["diagnostics"],
    ]
    if not normal_case["target_reached"]:
        diagnostics.append("Нормальная температура: целевая скорость не достигнута в стволе")
    if not hot_case["target_reached"]:
        diagnostics.append("Горячий режим: целевая скорость не достигнута в стволе")
    if eta is None:
        diagnostics.append("Полное сгорание к моменту достижения цели не определено")
    # Для W_pm достижение целевой скорости по-прежнему требуется в нормальном
    # и горячем режимах. Холодный расчёт нужен для диагностических показателей
    # и не вводит отдельного ограничения по среднему давлению или длине W_pm.
    feasible = all(
        flags[name]
        for name in (
            "target_plus20",
            "target_plus50",
            "pressure",
            "muzzle_pressure_hot",
            "length",
            "burn_position",
        )
    )
    status = "feasible" if feasible else "infeasible"
    if (
        cold_case["status"] != "success"
        or normal_case["status"] != "success"
        or hot_case["status"] != "success"
    ):
        status = "calculation_error"
    masses = tuple(experiment.total_charge_kg * value for value in alpha)
    return MixturePoint(
        component_names=names,
        fractions=alpha,
        masses_kg=masses,
        metrics=metrics,
        margins=margins,
        constraint_flags=flags,
        feasible=feasible,
        status=status,
        diagnostics=sorted(set(diagnostics)),
        normal_case=normal_case,
        hot_case=hot_case,
    )


def _metric_difference(
    metric: str,
    base: float | None,
    current: float | None,
    experiment: MixtureSensitivityExperiment,
) -> tuple[float | None, float | None, bool]:
    """Вернуть абсолютное изменение, нормированный эффект и факт критичности."""
    if base is None:
        return None, None, False
    if current is None:
        return None, None, True
    scale = _metric_scale(metric, base, experiment)
    difference = current - base
    return difference, abs(difference) / max(scale, 1e-12), False


def _metric_scale(
    metric: str,
    baseline: float | None,
    experiment: MixtureSensitivityExperiment,
) -> float:
    """Вернуть характерное значение, относительно которого задан порог 5 %."""
    if metric == "W_pm_plus20_m3":
        return max(abs(baseline or 0.0), 1e-12)
    return METRIC_SCALES[metric]


def calculate_relative_effects(
    study_points: Sequence[MixturePoint],
    experiment: MixtureSensitivityExperiment,
) -> list[dict[str, float | None]]:
    """Рассчитать ``R_k(alpha)`` для каждой точки относительно alpha=0."""
    if not study_points or study_points[0].fractions[0] != 0:
        raise SensitivityInputError("Для R_k требуется базовая точка alpha=0")
    baseline = study_points[0]
    rows: list[dict[str, float | None]] = []
    for point in study_points:
        row: dict[str, float | None] = {"alpha": point.fractions[0]}
        for metric in METRIC_KEYS:
            base_value = baseline.metrics.get(metric)
            difference, effect, _ = _metric_difference(
                metric, base_value, point.metrics.get(metric), experiment
            )
            row[f"difference_{metric}"] = difference
            row[f"R_{metric}"] = effect
            row[f"s_{metric}"] = (
                experiment.significance_fraction * _metric_scale(metric, base_value, experiment)
                if base_value is not None
                else None
            )
        rows.append(row)
    return rows


def determine_thresholds(
    study_points: Sequence[MixturePoint],
    experiment: MixtureSensitivityExperiment,
    probe_component: str,
) -> list[dict[str, Any]]:
    """Определить минимальные подтверждённые доли по всем метрикам."""
    if not study_points or study_points[0].fractions[0] != 0:
        raise SensitivityInputError("Для определения alpha_min требуется базовая точка alpha=0")
    base = study_points[0]
    thresholds: list[dict[str, Any]] = []
    critical_flag = {
        "p_max_plus20_mpa": "pressure",
        # Давления при крайних температурах остаются показателями анализа,
        # но не являются отдельными ограничениями допустимости.
        "p_m_max_minus50_mpa": None,
        "p_m_max_plus50_mpa": None,
        "p_muzzle_plus50_mpa": "muzzle_pressure_hot",
        "l_m_plus20_m": "length",
        "eta_e_plus20": "burn_position",
        "W_pm_plus20_m3": None,
    }
    for metric in METRIC_KEYS:
        significant: list[bool] = []
        effects: list[float | None] = []
        differences: list[float | None] = []
        base_value = base.metrics.get(metric)
        for point in study_points:
            difference, effect, missing = _metric_difference(
                metric, base_value, point.metrics.get(metric), experiment
            )
            differences.append(difference)
            effects.append(effect)
            critical = missing
            flag_name = critical_flag[metric]
            if flag_name is not None:
                critical = critical or (
                    point.constraint_flags.get(flag_name, False)
                    != base.constraint_flags.get(flag_name, False)
                )
            significant.append(
                bool(critical or (effect is not None and effect >= experiment.significance_fraction))
            )

        alpha_min: float | None = None
        index_min: int | None = None
        for index in range(1, len(study_points) - 2):
            if all(significant[index : index + 3]):
                alpha_min = study_points[index].fractions[0]
                index_min = index
                break
        effect_at_min = effects[index_min] if index_min is not None else None
        difference_at_min = differences[index_min] if index_min is not None else None
        direction = "none"
        if difference_at_min is not None:
            direction = "increase" if difference_at_min > 0 else "decrease" if difference_at_min < 0 else "none"
        thresholds.append(
            {
                "component": probe_component,
                "metric": metric,
                "alpha_min": alpha_min,
                "confirmed": alpha_min is not None,
                "effect_at_alpha_min": effect_at_min,
                "difference_at_alpha_min": difference_at_min,
                "direction": direction,
                "significance_fraction": experiment.significance_fraction,
                "absolute_threshold": (
                    experiment.significance_fraction
                    * _metric_scale(metric, base_value, experiment)
                    if base_value is not None
                    else None
                ),
                "confirmation_alphas": (
                    [point.fractions[0] for point in study_points[index_min : index_min + 3]]
                    if index_min is not None
                    else []
                ),
                "confirmation_points": 3,
                "baseline_alpha": 0.0,
                "reason": "confirmed_by_two_following_points" if alpha_min is not None else "not_found",
            }
        )
    return thresholds


def run_sensitivity_study(
    base_powder: str,
    probe_powder: str,
    experiment: MixtureSensitivityExperiment | None = None,
) -> SensitivityStudyResult:
    """Провести анализ доли ``probe_powder`` в двухкомпонентной смеси."""
    experiment = experiment or MixtureSensitivityExperiment()
    issues = experiment.validate()
    if issues:
        raise SensitivityInputError("; ".join(issues))
    if not base_powder or not probe_powder or base_powder == probe_powder:
        raise SensitivityInputError("Компоненты пары должны быть двумя разными марками")
    alphas = generate_alpha_grid(experiment.alpha_grid)
    points = [
        evaluate_composition(experiment, (probe_powder, base_powder), (alpha, 1.0 - alpha))
        for alpha in alphas
    ]
    thresholds = determine_thresholds(points, experiment, probe_powder)
    best_point = find_best_feasible_mixture(points)
    threshold_alphas = [
        float(row["alpha_min"])
        for row in thresholds
        if row.get("alpha_min") is not None
    ]
    selected = {0.0}
    if best_point is not None:
        selected.add(best_point.fractions[0])
    # Для каждого контролируемого параметра сохраняем его собственную
    # пограничную точку, а не только самый ранний общий порог.
    selected.update(threshold_alphas)
    diagnostics: list[str] = []
    if best_point is None:
        diagnostics.append("В заданной фиксированной точке допустимое решение не найдено")
    return SensitivityStudyResult(
        experiment=experiment,
        component_names=(probe_powder, base_powder),
        points=points,
        thresholds=thresholds,
        best_point=best_point,
        selected_alphas=tuple(sorted(selected)),
        diagnostics=diagnostics,
    )


def run_pairwise_sensitivity(
    pairs: Iterable[tuple[str, str]],
    experiment: MixtureSensitivityExperiment | None = None,
) -> list[SensitivityStudyResult]:
    """Выполнить анализ для нескольких пар порохов."""
    return [run_sensitivity_study(base, probe, experiment) for base, probe in pairs]


def run_multicomponent_sensitivity(
    component_names: Sequence[str],
    compositions: Iterable[Sequence[float]],
    experiment: MixtureSensitivityExperiment | None = None,
) -> list[MixturePoint]:
    """Рассчитать заданную сетку многокомпонентных составов."""
    experiment = experiment or MixtureSensitivityExperiment()
    issues = experiment.validate()
    if issues:
        raise SensitivityInputError("; ".join(issues))
    return [evaluate_composition(experiment, component_names, composition) for composition in compositions]


def run_multicomponent_grid(
    component_names: Sequence[str],
    step: float,
    experiment: MixtureSensitivityExperiment | None = None,
) -> list[MixturePoint]:
    """Рассчитать полную равномерную сетку состава на симплексе."""
    compositions = generate_composition_grid(len(component_names), step)
    return run_multicomponent_sensitivity(component_names, compositions, experiment)


def find_best_feasible_mixture(points: Sequence[MixturePoint]) -> MixturePoint | None:
    """Найти допустимую точку с минимальным ``W_pm``."""
    feasible = [
        point
        for point in points
        if point.feasible and point.metrics.get("W_pm_plus20_m3") is not None
    ]
    return min(feasible, key=lambda point: float(point.metrics["W_pm_plus20_m3"])) if feasible else None


def estimate_max_effective_components(
    thresholds: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Оценить число компонентов по индивидуальным подтверждённым порогам."""
    # В таблице по одному компоненту есть несколько строк — по одной на
    # контролируемый параметр. Сначала сворачиваем их в один наиболее ранний
    # порог для каждого компонента, и только затем суммируем пороги.
    component_thresholds: dict[str, float] = {}
    for row in thresholds:
        alpha_min = row.get("alpha_min")
        component = str(row.get("component", ""))
        if not row.get("confirmed") or alpha_min is None or not component:
            continue
        value = float(alpha_min)
        if value > 0 and (component not in component_thresholds or value < component_thresholds[component]):
            component_thresholds[component] = value
    values = sorted(component_thresholds.values())
    if not values:
        return {
            "alpha_min": None,
            "theoretical_max_components": None,
            "individual_threshold_max_components": 0,
            "threshold_sum_for_count": 0.0,
            "component_thresholds": {},
        }
    common_step = min(values)
    sum_threshold = 0.0
    count = 0
    for value in values:
        if sum_threshold + value <= 1.0 + 1e-12:
            sum_threshold += value
            count += 1
    return {
        "alpha_min": common_step,
        "theoretical_max_components": math.floor(1.0 / common_step),
        "individual_threshold_max_components": count,
        "threshold_sum_for_count": sum_threshold,
        "component_thresholds": component_thresholds,
    }


def verify_best_point(
    study: SensitivityStudyResult,
    n_cells: int = 600,
    dt_s: float = 5e-7,
) -> dict[str, Any] | None:
    """Повторно проверить лучшее решение с повышенной точностью.

    Основной перебор использует зафиксированные ``n_cells=300`` и ``dt=1e-6``.
    Эта функция намеренно создаёт отдельный входной контракт с более плотной
    сеткой и меньшим шагом времени, не изменяя результат основного исследования.
    """
    if study.best_point is None:
        return None
    if not isinstance(n_cells, int) or n_cells <= study.experiment.n_cells:
        raise SensitivityInputError("n_cells для проверки должен быть больше стандартного")
    if not math.isfinite(dt_s) or dt_s <= 0 or dt_s >= study.experiment.dt_s:
        raise SensitivityInputError("dt_s для проверки должен быть меньше стандартного")

    accurate_experiment = replace(
        study.experiment,
        n_cells=n_cells,
        dt_s=dt_s,
        label=f"{study.experiment.label}:high_accuracy",
    )
    fractions = study.best_point.fractions
    cold_case, _ = _run_case(
        accurate_experiment,
        study.component_names,
        fractions,
        accurate_experiment.cold_temperature_k,
    )
    normal_case, _ = _run_case(
        accurate_experiment,
        study.component_names,
        fractions,
        accurate_experiment.normal_temperature_k,
    )
    hot_case, _ = _run_case(
        accurate_experiment,
        study.component_names,
        fractions,
        accurate_experiment.hot_temperature_k,
    )
    return {
        "component_names": list(study.component_names),
        "fractions": list(fractions),
        "masses_kg": [accurate_experiment.total_charge_kg * value for value in fractions],
        "fixed_parameters": accurate_experiment.fixed_parameters,
        "minus50": cold_case,
        "normal": normal_case,
        "hot": hot_case,
    }


def save_high_accuracy_verification(
    verification: Mapping[str, Any],
    output_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
) -> Path:
    """Сохранить результат единичной проверки лучшего решения."""
    other_dir = output_root / "Other"
    other_dir.mkdir(parents=True, exist_ok=True)
    path = other_dir / "high_accuracy_best.json"
    _write_json(path, verification)
    return path


def variant17_sensitivity_experiment(
    delta_kg_m3: float = 800.0,
    charge_ratio: float = 0.20,
    alpha_grid: Sequence[float] = DEFAULT_ALPHA_GRID,
) -> MixtureSensitivityExperiment:
    """Создать фиксированный эксперимент для варианта №17."""
    return MixtureSensitivityExperiment(
        delta_kg_m3=delta_kg_m3,
        charge_ratio=charge_ratio,
        alpha_grid=tuple(alpha_grid),
        physics=InversePhysicsConfig.engineering(),
        label="variant_17_mixture_sensitivity",
    )


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Записать строки с объединённым набором полей."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for field_name in row:
            if field_name not in fields:
                fields.append(field_name)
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
    serialized = json.dumps(value, ensure_ascii=False, allow_nan=False, default=str).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=6) as stream:
        stream.write(serialized)


def _save_sensitivity_graphs(
    graphs_dir: Path,
    study: SensitivityStudyResult,
) -> None:
    """Сохранить графики зависимости параметров от доли компонента."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    alpha = np.asarray([point.fractions[0] * 100 for point in study.points])
    with plt.rc_context({"font.family": "Times New Roman", "font.size": 10}):
        figure, axes = plt.subplots(2, 3, figsize=(14, 8))
        plots = (
            ("p_m_max_minus50_mpa", "Максимальное давление, −50 °C, МПа", None),
            ("p_m_max_plus20_mpa", "Максимальное давление, +20 °C, МПа", 350.0),
            ("p_m_max_plus50_mpa", "Максимальное давление, +50 °C, МПа", None),
            ("p_muzzle_plus50_mpa", "Дульное давление при +50 °C, МПа", 100.0),
            ("l_m_plus20_m", "Длина ведущей части, м", 7.62),
            ("eta_e_plus20", "Положение полного сгорания", 0.6),
            ("W_pm_plus20_m3", "Объём канала с каморой, м³", None),
        )
        for axis, (metric, label, limit) in zip(axes.flat, plots):
            values = [point.metrics.get(metric) for point in study.points]
            numeric = np.asarray([np.nan if value is None else value for value in values], dtype=float)
            axis.plot(alpha, numeric, "o-", color="#2f5393", linewidth=1.5, markersize=4)
            if limit is not None:
                axis.axhline(limit, color="#c23b3b", linestyle="--", linewidth=1.0)
            axis.set_xlabel("Доля исследуемого компонента, %")
            axis.set_ylabel(label)
            axis.grid(True, linestyle=":")
        figure.suptitle("Чувствительность решения к составу смеси")
        figure.tight_layout()
        figure.savefig(graphs_dir / "parameter_vs_fraction.png", dpi=160)
        plt.close(figure)

        figure, axis = plt.subplots(figsize=(8, 5.5))
        pressure_metrics = (
            ("p_m_max_minus50_mpa", "p_max,−50 °C"),
            ("p_m_max_plus20_mpa", "p_max,+20 °C"),
            ("p_m_max_plus50_mpa", "p_max,+50 °C"),
        )
        feasible = np.asarray([point.feasible for point in study.points])
        pressure_by_stage: dict[str, np.ndarray] = {}
        for index, (metric, label) in enumerate(pressure_metrics):
            pressure = np.asarray(
                [
                    np.nan if point.metrics.get(metric) is None else point.metrics[metric]
                    for point in study.points
                ],
                dtype=float,
            )
            pressure_by_stage[metric] = pressure
            axis.plot(alpha, pressure, "o-", linewidth=1.2, markersize=3, label=label)
        axis.axhline(study.experiment.max_pressure_mpa, color="#c23b3b", linestyle="--", label="Ограничение")
        if np.any(feasible):
            normal_pressure = pressure_by_stage["p_m_max_plus20_mpa"]
            axis.scatter(
                alpha[feasible],
                normal_pressure[feasible],
                color="#18a95c",
                label="Допустимые точки",
                zorder=4,
            )
        axis.set_xlabel("Доля исследуемого компонента, %")
        axis.set_ylabel("Максимальное среднебаллистическое давление, МПа")
        axis.grid(True, linestyle=":")
        axis.legend()
        figure.tight_layout()
        figure.savefig(graphs_dir / "feasible_region.png", dpi=160)
        plt.close(figure)


def save_multicomponent_results(
    points: Sequence[MixturePoint],
    component_names: Sequence[str],
    output_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
) -> Path:
    """Сохранить таблицу и проекцию области допустимых многокомпонентных составов."""
    tables_dir = output_root / "Tables"
    graphs_dir = output_root / "Graphs"
    other_dir = output_root / "Other"
    for directory in (tables_dir, graphs_dir, other_dir):
        directory.mkdir(parents=True, exist_ok=True)

    rows = [point.to_row() for point in points]
    _write_csv(tables_dir / "multicomponent_sensitivity.csv", rows)
    _write_csv(tables_dir / "multicomponent_feasible.csv", [row for row in rows if row["feasible"]])
    best = find_best_feasible_mixture(points)
    _write_json(
        other_dir / "multicomponent_summary.json",
        {
            "component_names": list(component_names),
            "points_count": len(points),
            "best_point": best.to_row() if best else None,
        },
    )

    if points and len(component_names) >= 3:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        x = np.asarray([point.fractions[0] for point in points])
        y = np.asarray([point.fractions[1] for point in points])
        color = np.asarray(
            [
                np.nan if point.metrics.get("W_pm_plus20_m3") is None else point.metrics["W_pm_plus20_m3"]
                for point in points
            ],
            dtype=float,
        )
        figure, axis = plt.subplots(figsize=(7, 6))
        scatter = axis.scatter(x, y, c=color, cmap="viridis", marker="o")
        feasible = np.asarray([point.feasible for point in points])
        if np.any(feasible):
            axis.scatter(x[feasible], y[feasible], facecolors="none", edgecolors="#c23b3b", label="Допустимые")
            axis.legend()
        axis.set_xlabel(f"alpha_1: {component_names[0]}")
        axis.set_ylabel(f"alpha_2: {component_names[1]}")
        axis.set_title("Проекция области трёхкомпонентных составов")
        axis.grid(True, linestyle=":")
        figure.colorbar(scatter, ax=axis, label="W_pm, м³")
        figure.tight_layout()
        figure.savefig(graphs_dir / "multicomponent_feasible_region.png", dpi=160)
        plt.close(figure)
    return output_root


def save_sensitivity_result(
    study: SensitivityStudyResult,
    output_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
) -> Path:
    """Сохранить таблицы, графики, журнал и слои выбранных точек."""
    tables_dir = output_root / "Tables"
    graphs_dir = output_root / "Graphs"
    other_dir = output_root / "Other"
    for directory in (tables_dir, graphs_dir, other_dir):
        directory.mkdir(parents=True, exist_ok=True)

    relative_effects = calculate_relative_effects(study.points, study.experiment)
    point_rows = []
    for point, effects in zip(study.points, relative_effects):
        row = point.to_row()
        row.update({key: value for key, value in effects.items() if key != "alpha"})
        point_rows.append(row)
    candidate_rows = [row for point, row in zip(study.points, point_rows) if point.feasible]
    _write_csv(tables_dir / "mixture_sensitivity.csv", point_rows)
    _write_csv(tables_dir / "mixture_candidates.csv", candidate_rows)
    _write_csv(tables_dir / "feasible_mixtures.csv", [row for row in point_rows if row["feasible"]])
    _write_csv(tables_dir / "alpha_thresholds.csv", study.thresholds)

    _write_json(
        other_dir / "inverse_run_metadata.json",
        {
            "python_version": sys.version,
            "platform": platform.platform(),
            "component_names": list(study.component_names),
            "fixed_parameters": study.experiment.fixed_parameters,
            "physics": study.experiment.physics.to_dict(),
            "significance_fraction": study.experiment.significance_fraction,
        },
    )
    _write_json(other_dir / "sensitivity_summary.json", study.summary())
    (other_dir / "inverse_run.log").write_text(
        "\n".join(
            [
                f"label={study.experiment.label}",
                f"components={study.component_names}",
                f"points={len(study.points)}",
                f"recommended_step={study.recommended_step}",
                f"theoretical_max_components={study.theoretical_max_components}",
                *study.experiment.physics.log_lines(),
                *study.diagnostics,
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    # Полные слои сохраняются только для базовой и выбранных пограничных точек.
    for alpha in study.selected_alphas:
        fractions = (alpha, 1.0 - alpha)
        alpha_label = f"{alpha:.6f}".replace(".", "_")
        for temperature in (study.experiment.normal_temperature_k, study.experiment.hot_temperature_k):
            data = build_mixture_input(
                study.experiment,
                study.component_names,
                fractions,
                temperature,
            )
            result = run_direct_problem(data)
            temperature_label = "normal" if temperature == study.experiment.normal_temperature_k else "hot"
            _write_json_gzip(
                other_dir / f"layers_alpha_{alpha_label}_{temperature_label}.json.gz",
                result.to_dict(include_layers=True),
            )

    _save_sensitivity_graphs(graphs_dir, study)
    return output_root
