"""Расчёт прямой задачи внутренней баллистики.

Модуль отделяет подготовку входных данных, вызов ``pyballistics`` и обработку
расчётных слоёв от точки запуска ``main.py``. Все величины, передаваемые в
библиотеку, задаются в единицах СИ.
"""

from __future__ import annotations

import csv
import gzip
import json
import math
import platform
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

import numpy as np
from pyballistics import __version__ as PYBALLISTICS_VERSION
from pyballistics import get_db_powder, get_full_options, ozvb_lagrange


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS_ROOT = PROJECT_ROOT / "Results" / "Direct problem"
REFERENCE_RESULTS_PATH = DEFAULT_RESULTS_ROOT / "Tables" / "reference_test_results.csv"
GRAVITY = 9.80665
SUPPORTED_STOP_CONDITIONS = frozenset({"t_max", "steps_max", "v_p", "x_p", "p_max"})


@dataclass(frozen=True)
class PowderSpec:
    """Описание одной навески пороха.

    ``dbname`` ссылается на базу данных ``pyballistics``. Поля в ``overrides``
    позволяют явно заменить округлённые справочные параметры методички.
    """

    omega: float
    dbname: str | None = None
    overrides: Mapping[str, float] = field(default_factory=dict)

    def to_options(self) -> dict[str, Any]:
        """Сформировать запись заряда для входного словаря библиотеки."""
        result: dict[str, Any] = {"omega": self.omega}
        if self.dbname is not None:
            result["dbname"] = self.dbname
        result.update(dict(self.overrides))
        return result


@dataclass(frozen=True)
class DirectProblemInput:
    """Полный контракт входных данных прямой задачи."""

    q: float
    d: float
    W_0: float
    powders: tuple[PowderSpec, ...]
    phi_1: float = 1.02
    p_0: float = 30e6
    p_ign_0: float = 5e6
    T_0: float = 293.15
    n_S: float = 1.04
    S: float | None = None
    meta_termo: Mapping[str, Any] = field(
        default_factory=lambda: {"dt": 1e-6, "method": "rk4"}
    )
    meta_lagrange: Mapping[str, Any] = field(
        default_factory=lambda: {"n_cells": 300, "CFL": 0.9}
    )
    heat: Mapping[str, Any] = field(
        default_factory=lambda: {"enabled": False, "heat_barrel": False}
    )
    windage: Mapping[str, Any] = field(
        default_factory=lambda: {"shock_wave": False, "p_0a": 0.0}
    )
    stop_conditions: Mapping[str, Any] = field(
        default_factory=lambda: {"x_p": 5.0, "steps_max": 100_000}
    )
    label: str = "direct_problem"


@dataclass
class DirectProblemResult:
    """Нормализованный результат расчёта или диагностической ошибки."""

    status: str
    stop_reason: str
    execution_time_s: float | None
    layers: list[dict[str, Any]]
    summary: dict[str, Any]
    options: dict[str, Any]
    diagnostics: list[str] = field(default_factory=list)
    error_message: str | None = None

    @property
    def is_success(self) -> bool:
        """Признак корректного численного расчёта."""
        return self.status == "success"

    def to_dict(self, include_layers: bool = True) -> dict[str, Any]:
        """Преобразовать результат в JSON-совместимую структуру."""
        data: dict[str, Any] = {
            "status": self.status,
            "stop_reason": self.stop_reason,
            "execution_time_s": self.execution_time_s,
            "summary": _json_value(self.summary),
            "options": _json_value(self.options),
            "diagnostics": self.diagnostics,
            "error_message": self.error_message,
        }
        if include_layers:
            data["layers"] = _json_value(self.layers)
        return data


class InputValidationError(ValueError):
    """Ошибка входного контракта с набором понятных диагностик."""

    def __init__(self, issues: list[str]):
        self.issues = issues
        super().__init__("; ".join(issues))


def bore_area(d: float, n_S: float = 1.04) -> float:
    """Вычислить площадь канала по коэффициенту нарезного орудия."""
    return n_S * math.pi * d**2 / 4.0


def validate_input(data: DirectProblemInput) -> list[str]:
    """Проверить входные данные до обращения к Cython-коду библиотеки."""
    issues: list[str] = []

    positive_values = {
        "q": data.q,
        "d": data.d,
        "W_0": data.W_0,
        "phi_1": data.phi_1,
        "p_0": data.p_0,
        "p_ign_0": data.p_ign_0,
        "T_0": data.T_0,
        "n_S": data.n_S,
    }
    for name, value in positive_values.items():
        if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            issues.append(f"{name} должен быть конечным положительным числом")

    expected_area = (
        bore_area(data.d, data.n_S)
        if _is_positive_finite(data.d) and _is_positive_finite(data.n_S)
        else None
    )
    if data.S is not None:
        if not isinstance(data.S, (int, float)) or not math.isfinite(data.S) or data.S <= 0:
            issues.append("S должен быть конечным положительным числом")
        elif expected_area is not None and not math.isclose(
            data.S, expected_area, rel_tol=1e-9, abs_tol=1e-15
        ):
            issues.append("S не согласуется с формулой n_S * pi * d**2 / 4")

    if not isinstance(data.powders, (list, tuple)):
        issues.append("powders должен быть списком или кортежем навесок")
        powders: tuple[Any, ...] = ()
    else:
        powders = data.powders
    if not powders:
        issues.append("powders должен содержать хотя бы одну навеску")
    for index, powder in enumerate(powders, start=1):
        if not isinstance(powder, PowderSpec):
            issues.append(f"powders[{index}] должен быть объектом PowderSpec")
            continue
        if not _is_positive_finite(powder.omega):
            issues.append(f"powders[{index}] содержит некорректную массу omega")
        if powder.dbname is None and not powder.overrides:
            issues.append(
                f"powders[{index}] должен содержать dbname или полный набор параметров"
            )
        if powder.dbname is not None:
            try:
                get_db_powder(powder.dbname)
            except Exception as error:  # библиотека использует ValueError для неизвестного имени
                issues.append(f"powders[{index}].dbname: {error}")
        for name, value in powder.overrides.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value):
                issues.append(f"powders[{index}].{name} должен быть конечным числом")

    if not isinstance(data.stop_conditions, Mapping):
        issues.append("stop_conditions должен быть отображением условий")
        stop_conditions: Mapping[str, Any] = {}
    else:
        stop_conditions = data.stop_conditions
    if not stop_conditions:
        issues.append("stop_conditions должен содержать хотя бы одно условие")
    else:
        unknown = set(stop_conditions) - SUPPORTED_STOP_CONDITIONS
        if unknown:
            issues.append(f"неподдерживаемые условия остановки: {sorted(unknown)}")
        for name, value in stop_conditions.items():
            if not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
                issues.append(f"stop_conditions[{name}] должен быть конечным положительным числом")

    meta_lagrange = data.meta_lagrange if isinstance(data.meta_lagrange, Mapping) else {}
    if not isinstance(data.meta_lagrange, Mapping):
        issues.append("meta_lagrange должен быть отображением")
    n_cells = meta_lagrange.get("n_cells")
    if not isinstance(n_cells, int) or n_cells <= 0:
        issues.append("meta_lagrange.n_cells должен быть положительным целым числом")
    cfl = meta_lagrange.get("CFL")
    if not isinstance(cfl, (int, float)) or not math.isfinite(cfl) or not 0 < cfl <= 1:
        issues.append("meta_lagrange.CFL должен находиться в интервале (0, 1]")

    meta_termo = data.meta_termo if isinstance(data.meta_termo, Mapping) else {}
    if not isinstance(data.meta_termo, Mapping):
        issues.append("meta_termo должен быть отображением")
    dt = meta_termo.get("dt")
    if not isinstance(dt, (int, float)) or not math.isfinite(dt) or dt <= 0:
        issues.append("meta_termo.dt должен быть конечным положительным числом")
    if meta_termo.get("method") not in {"euler", "rk2", "rk4"}:
        issues.append("meta_termo.method должен быть euler, rk2 или rk4")

    return issues


def build_options(data: DirectProblemInput) -> dict[str, Any]:
    """Собрать и проверить входной словарь ``pyballistics``."""
    issues = validate_input(data)
    if issues:
        raise InputValidationError(issues)

    area = data.S if data.S is not None else bore_area(data.d, data.n_S)
    options: dict[str, Any] = {
        "powders": [powder.to_options() for powder in data.powders],
        "init_conditions": {
            "q": data.q,
            "d": data.d,
            "W_0": data.W_0,
            "T_0": data.T_0,
            "phi_1": data.phi_1,
            "p_0": data.p_0,
            "n_S": data.n_S,
            # Явная площадь фиксирует формулу варианта независимо от default n_S.
            "S": area,
        },
        "igniter": {"p_ign_0": data.p_ign_0},
        "heat": dict(data.heat),
        "windage": dict(data.windage),
        "meta_termo": dict(data.meta_termo),
        "meta_lagrange": dict(data.meta_lagrange),
        "stop_conditions": dict(data.stop_conditions),
    }

    # Используем публичный валидатор библиотеки до запуска расчёта, чтобы
    # ошибки схемы и несовместимые имена порохов возвращались контролируемо.
    try:
        get_full_options(options)
    except Exception as error:
        raise InputValidationError([str(error)]) from error
    return options


def run_direct_problem(data: DirectProblemInput) -> DirectProblemResult:
    """Безопасно выполнить ``ozvb_lagrange`` и нормализовать его результат."""
    started = time.perf_counter()
    try:
        options = build_options(data)
    except InputValidationError as error:
        return DirectProblemResult(
            status="invalid_input",
            stop_reason="input_validation",
            execution_time_s=time.perf_counter() - started,
            layers=[],
            summary={},
            options={},
            diagnostics=list(error.issues),
            error_message=str(error),
        )

    try:
        raw_result = ozvb_lagrange(options)
    except Exception as error:  # дополнительная защита от исключения за пределами API
        return DirectProblemResult(
            status="error",
            stop_reason="exception",
            execution_time_s=time.perf_counter() - started,
            layers=[],
            summary={},
            options=options,
            diagnostics=["ozvb_lagrange выбросила исключение"],
            error_message=str(error),
        )

    execution_time = _as_float(raw_result.get("execution_time"))
    if execution_time is None:
        execution_time = time.perf_counter() - started
    stop_reason = str(raw_result.get("stop_reason", "unknown"))

    if stop_reason == "error":
        message = str(raw_result.get("error_message", "Неизвестная ошибка pyballistics"))
        return DirectProblemResult(
            status="error",
            stop_reason=stop_reason,
            execution_time_s=execution_time,
            layers=[],
            summary={},
            options=options,
            diagnostics=[message],
            error_message=message,
        )

    raw_layers = raw_result.get("layers")
    if not isinstance(raw_layers, list) or not raw_layers:
        return DirectProblemResult(
            status="invalid_result",
            stop_reason=stop_reason,
            execution_time_s=execution_time,
            layers=[],
            summary={},
            options=options,
            diagnostics=["Результат не содержит непустого списка layers"],
            error_message="Отсутствуют расчётные слои",
        )

    layers = [_copy_layer(layer) for layer in raw_layers]
    diagnostics = _validate_layers(layers, stop_reason)
    diagnostics.extend(_validate_stop_state(layers, stop_reason, data.stop_conditions))
    if diagnostics:
        return DirectProblemResult(
            status="invalid_result",
            stop_reason=stop_reason,
            execution_time_s=execution_time,
            layers=layers,
            summary={},
            options=options,
            diagnostics=diagnostics,
            error_message="; ".join(diagnostics),
        )

    summary = extract_summary(layers, data)
    summary["stop_reason"] = stop_reason
    return DirectProblemResult(
        status="success",
        stop_reason=stop_reason,
        execution_time_s=execution_time,
        layers=layers,
        summary=summary,
        options=options,
        diagnostics=[],
    )


def extract_summary(layers: list[dict[str, Any]], data: DirectProblemInput) -> dict[str, Any]:
    """Извлечь характеристики снаряда, давления и горения из ``layers``."""
    times = np.asarray([layer["t"] for layer in layers], dtype=float)
    projectile_x = np.asarray([layer["x"][-1] for layer in layers], dtype=float)
    projectile_u = np.asarray([layer["u"][-1] for layer in layers], dtype=float)
    pressure_mean = np.asarray([np.mean(layer["p"]) for layer in layers], dtype=float)
    pressure_projectile = np.asarray([layer["p"][-1] for layer in layers], dtype=float)
    pressure_breech = np.asarray([layer["p"][0] for layer in layers], dtype=float)
    pressure_max = np.asarray([np.max(layer["p"]) for layer in layers], dtype=float)

    max_mean_index = int(np.argmax(pressure_mean))
    max_projectile_index = int(np.argmax(pressure_projectile))
    max_breech_index = int(np.argmax(pressure_breech))
    movement_index = _first_index(projectile_u > 1e-9)

    acceleration = np.gradient(projectile_u, times) if len(times) > 1 else np.array([0.0])
    summary: dict[str, Any] = {
        "final_time_s": float(times[-1]),
        "final_time_ms": float(times[-1] * 1e3),
        "final_position_m": float(projectile_x[-1]),
        "final_velocity_m_s": float(projectile_u[-1]),
        "muzzle_mean_pressure_pa": float(pressure_mean[-1]),
        "muzzle_mean_pressure_mpa": float(pressure_mean[-1] / 1e6),
        "max_mean_pressure_pa": float(pressure_mean[max_mean_index]),
        "max_mean_pressure_mpa": float(pressure_mean[max_mean_index] / 1e6),
        "time_max_mean_pressure_ms": float(times[max_mean_index] * 1e3),
        "max_projectile_pressure_pa": float(pressure_projectile[max_projectile_index]),
        "max_projectile_pressure_mpa": float(pressure_projectile[max_projectile_index] / 1e6),
        "time_max_projectile_pressure_ms": float(times[max_projectile_index] * 1e3),
        "max_breech_pressure_pa": float(pressure_breech[max_breech_index]),
        "max_breech_pressure_mpa": float(pressure_breech[max_breech_index] / 1e6),
        "time_max_breech_pressure_ms": float(times[max_breech_index] * 1e3),
        "time_start_movement_ms": (
            float(times[movement_index] * 1e3) if movement_index is not None else None
        ),
        "max_acceleration_m_s2": float(np.max(acceleration)),
        "max_acceleration_g": float(np.max(acceleration) / GRAVITY),
        "stop_reason": "",
    }

    powder_metrics: dict[str, Any] = {}
    full_burn_projectile_masks: list[np.ndarray] = []
    full_burn_breech_masks: list[np.ndarray] = []
    for index, _powder in enumerate(data.powders, start=1):
        z_key = f"z_{index}"
        psi_key = f"psi_{index}"
        if z_key not in layers[0] or psi_key not in layers[0]:
            continue
        z_projectile = np.asarray([layer[z_key][-1] for layer in layers], dtype=float)
        z_breech = np.asarray([layer[z_key][0] for layer in layers], dtype=float)
        psi_projectile = np.asarray([layer[psi_key][-1] for layer in layers], dtype=float)
        psi_breech = np.asarray([layer[psi_key][0] for layer in layers], dtype=float)
        full_burn_projectile_masks.append(psi_projectile >= 1.0 - 1e-10)
        full_burn_breech_masks.append(psi_breech >= 1.0 - 1e-10)
        powder_metrics[f"powder_{index}"] = {
            "z_1_time_projectile_ms": _threshold_time_ms(times, z_projectile, 1.0),
            "z_1_time_breech_ms": _threshold_time_ms(times, z_breech, 1.0),
            "psi_1_time_projectile_ms": _threshold_time_ms(times, psi_projectile, 1.0),
            "psi_1_time_breech_ms": _threshold_time_ms(times, psi_breech, 1.0),
            "position_at_psi_1_projectile_m": _threshold_position(
                projectile_x, psi_projectile, 1.0
            ),
        }

    if full_burn_projectile_masks:
        full_projectile = np.logical_and.reduce(full_burn_projectile_masks)
        full_breech = np.logical_and.reduce(full_burn_breech_masks)
        summary["time_full_burn_projectile_ms"] = _threshold_time_ms(
            times, full_projectile.astype(float), 1.0
        )
        summary["time_full_burn_breech_ms"] = _threshold_time_ms(
            times, full_breech.astype(float), 1.0
        )
        summary["position_at_full_burn_projectile_m"] = _threshold_position(
            projectile_x, full_projectile.astype(float), 1.0
        )
    else:
        summary["time_full_burn_projectile_ms"] = None
        summary["time_full_burn_breech_ms"] = None
        summary["position_at_full_burn_projectile_m"] = None
    summary["powder_metrics"] = powder_metrics
    return summary


def reference_test_input() -> DirectProblemInput:
    """Вернуть тестовую постановку из страниц 84–85 методички.

    Это законченная прямая задача с известными ``W_0``, массой заряда и
    маркой пороха. Она используется как воспроизводимый smoke/integration test
    для актуальной версии ``pyballistics``.
    """
    return DirectProblemInput(
        q=27.3,
        d=0.122,
        W_0=0.01092,
        powders=(PowderSpec(omega=6.3, dbname="17/7"),),
        phi_1=1.02,
        p_0=30e6,
        p_ign_0=1e6,
        T_0=293.15,
        n_S=1.04,
        meta_termo={"dt": 1e-6, "method": "rk4"},
        meta_lagrange={"n_cells": 300, "CFL": 0.9},
        heat={"enabled": False, "heat_barrel": False},
        windage={"shock_wave": False, "p_0a": 0.0},
        stop_conditions={"x_p": 5.0, "steps_max": 100_000},
        label="reference_test_pages_84_85",
    )


def save_direct_result(
    result: DirectProblemResult,
    data: DirectProblemInput,
    output_root: Path = DEFAULT_RESULTS_ROOT,
) -> Path:
    """Сохранить таблицы, графики, JSON и диагностику прямого расчёта."""
    graphs_dir = output_root / "Graphs"
    tables_dir = output_root / "Tables"
    other_dir = output_root / "Other"
    for directory in (graphs_dir, tables_dir, other_dir):
        directory.mkdir(parents=True, exist_ok=True)

    _write_json(other_dir / "direct_input.json", input_to_dict(data))
    _write_json(
        other_dir / "run_metadata.json",
        {
            "python_version": sys.version,
            "platform": platform.platform(),
            "pyballistics_version": PYBALLISTICS_VERSION,
            "label": data.label,
        },
    )
    # Метаданные и сводка остаются быстро читаемыми, а полный набор массивов
    # слоёв хранится сжатым JSON и дополнительно в компактном NPZ.
    _write_json(other_dir / "direct_result.json", result.to_dict(include_layers=False))
    _write_json_gzip(other_dir / "direct_layers.json.gz", result.to_dict(include_layers=True))
    _write_layers_npz(other_dir / "direct_layers.npz", result.layers)
    (other_dir / "direct_run.log").write_text(
        "\n".join(
            [
                f"status={result.status}",
                f"stop_reason={result.stop_reason}",
                f"execution_time_s={result.execution_time_s}",
                f"python_version={platform.python_version()}",
                f"pyballistics_version={PYBALLISTICS_VERSION}",
                *result.diagnostics,
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _write_summary_csv(tables_dir / "direct_summary.csv", result.summary)
    _write_layers_csv(tables_dir / "direct_layers.csv", result.layers, len(data.powders))
    if REFERENCE_RESULTS_PATH.exists() and result.is_success:
        comparison = compare_with_reference(result, REFERENCE_RESULTS_PATH)
        _write_comparison_csv(tables_dir / "reference_comparison.csv", comparison)
    if result.layers:
        _save_graphs(graphs_dir, result.layers, len(data.powders))
    return output_root


def compare_with_reference(
    result: DirectProblemResult,
    reference_path: Path = REFERENCE_RESULTS_PATH,
    relative_tolerance: float = 0.02,
    absolute_tolerance: float = 0.5,
) -> list[dict[str, Any]]:
    """Сравнить итоговые характеристики с таблицей методички.

    Версия библиотеки и округление исходных данных могут давать небольшие
    отличия от таблицы 3.2. Поэтому одновременно проверяются относительный и
    абсолютный допуски; прохождение считается выполненным, если выполнен хотя
    бы один из них.
    """
    rows: list[dict[str, Any]] = []
    with reference_path.open(newline="", encoding="utf-8") as stream:
        for reference in csv.DictReader(stream):
            expected_text = reference.get("one_dimensional", "")
            if expected_text in {"", "-"}:
                continue
            key = reference["comparison_key"]
            actual = _nested_value(result.summary, key)
            expected = float(expected_text)
            actual_float = _as_float(actual)
            if actual_float is None:
                rows.append(
                    {
                        "characteristic": reference["characteristic"],
                        "comparison_key": key,
                        "expected": expected,
                        "actual": "",
                        "absolute_error": "",
                        "relative_error": "",
                        "within_tolerance": False,
                    }
                )
                continue
            absolute_error = abs(actual_float - expected)
            relative_error = absolute_error / max(abs(expected), 1e-12)
            rows.append(
                {
                    "characteristic": reference["characteristic"],
                    "comparison_key": key,
                    "expected": expected,
                    "actual": actual_float,
                    "absolute_error": absolute_error,
                    "relative_error": relative_error,
                    "within_tolerance": (
                        absolute_error <= absolute_tolerance
                        or relative_error <= relative_tolerance
                    ),
                }
            )
    return rows


def input_to_dict(data: DirectProblemInput) -> dict[str, Any]:
    """Сериализовать входной контракт без объектов dataclass."""
    return {
        "q": data.q,
        "d": data.d,
        "W_0": data.W_0,
        "phi_1": data.phi_1,
        "p_0": data.p_0,
        "p_ign_0": data.p_ign_0,
        "T_0": data.T_0,
        "n_S": data.n_S,
        "S": data.S,
        "powders": [
            {"omega": powder.omega, "dbname": powder.dbname, "overrides": dict(powder.overrides)}
            for powder in data.powders
        ],
        "meta_termo": dict(data.meta_termo),
        "meta_lagrange": dict(data.meta_lagrange),
        "heat": dict(data.heat),
        "windage": dict(data.windage),
        "stop_conditions": dict(data.stop_conditions),
        "label": data.label,
    }


def _copy_layer(layer: Mapping[str, Any]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in layer.items():
        if isinstance(value, np.ndarray):
            result[key] = value.astype(float, copy=True)
        elif isinstance(value, (int, float, np.number)):
            result[key] = float(value)
        else:
            result[key] = value
    return result


def _validate_layers(layers: list[dict[str, Any]], stop_reason: str) -> list[str]:
    diagnostics: list[str] = []
    required = {"t", "step_count", "x", "u", "T", "rho", "p"}
    for index, layer in enumerate(layers):
        missing = required - set(layer)
        if missing:
            diagnostics.append(f"слой {index}: отсутствуют поля {sorted(missing)}")
            continue
        for key in ("t", "step_count"):
            if _as_float(layer[key]) is None:
                diagnostics.append(f"слой {index}, поле {key}: нечисловое или не finite значение")
        for key, value in layer.items():
            if isinstance(value, np.ndarray) and (
                not np.issubdtype(value.dtype, np.number) or not np.all(np.isfinite(value))
            ):
                diagnostics.append(f"слой {index}, поле {key}: найдены NaN или бесконечности")
        for key in ("x", "u", "T", "rho", "p"):
            value = layer[key]
            if not isinstance(value, np.ndarray) or value.size == 0:
                diagnostics.append(f"слой {index}, поле {key}: ожидается непустой числовой массив")
        if isinstance(layer["x"], np.ndarray) and layer["x"].size:
            if layer["x"][-1] < 0:
                diagnostics.append(f"слой {index}: координата снаряда отрицательна")
        if isinstance(layer["u"], np.ndarray) and layer["u"].size:
            if layer["u"][-1] < 0:
                diagnostics.append(f"слой {index}: скорость снаряда отрицательна")
        if isinstance(layer["p"], np.ndarray) and layer["p"].size:
            if np.any(layer["p"] < 0):
                diagnostics.append(f"слой {index}: найдено отрицательное давление")
    if stop_reason not in {"t_max", "steps_max", "v_p", "x_p", "p_max", "Unknown"}:
        diagnostics.append(f"неизвестная причина остановки: {stop_reason}")
    times = np.asarray([layer["t"] for layer in layers], dtype=float)
    if np.any(np.diff(times) < 0):
        diagnostics.append("временные слои должны быть неубывающими")
    return diagnostics


def _validate_stop_state(
    layers: list[dict[str, Any]],
    stop_reason: str,
    stop_conditions: Mapping[str, Any],
) -> list[str]:
    """Проверить соответствие причины остановки конечному слою."""
    if not layers:
        return ["отсутствует конечный расчётный слой"]
    last = layers[-1]
    diagnostics: list[str] = []
    if not all(key in last for key in ("x", "u", "p")):
        return ["конечный слой не содержит x, u и p"]
    if not all(isinstance(last[key], np.ndarray) and last[key].size for key in ("x", "u", "p")):
        return ["конечный слой содержит пустые массивы x, u или p"]
    if stop_reason == "x_p" and "x_p" in stop_conditions:
        if last["x"][-1] + 1e-9 < stop_conditions["x_p"]:
            diagnostics.append("расчёт остановлен по x_p до достижения заданной координаты")
    if stop_reason == "v_p" and "v_p" in stop_conditions:
        if last["u"][-1] + 1e-9 < stop_conditions["v_p"]:
            diagnostics.append("расчёт остановлен по v_p до достижения заданной скорости")
    if stop_reason == "p_max" and "p_max" in stop_conditions:
        if np.max(last["p"]) + 1e-9 < stop_conditions["p_max"]:
            diagnostics.append("расчёт остановлен по p_max до достижения заданного давления")
    return diagnostics


def _is_positive_finite(value: Any) -> bool:
    """Проверить скалярное положительное конечное число без исключений."""
    return isinstance(value, (int, float)) and math.isfinite(value) and value > 0


def _first_index(mask: np.ndarray) -> int | None:
    indexes = np.flatnonzero(mask)
    return int(indexes[0]) if indexes.size else None


def _threshold_time_ms(times: np.ndarray, values: np.ndarray, threshold: float) -> float | None:
    index = _first_index(values >= threshold)
    return float(times[index] * 1e3) if index is not None else None


def _threshold_position(
    positions: np.ndarray, values: np.ndarray, threshold: float
) -> float | None:
    index = _first_index(values >= threshold)
    return float(positions[index]) if index is not None else None


def _as_float(value: Any) -> float | None:
    try:
        converted = float(value)
    except (TypeError, ValueError):
        return None
    return converted if math.isfinite(converted) else None


def _json_value(value: Any) -> Any:
    """Рекурсивно преобразовать numpy-типы в JSON-совместимые значения."""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    return value


def _write_json(path: Path, value: Any) -> None:
    path.write_text(
        json.dumps(_json_value(value), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def _write_json_gzip(path: Path, value: Any) -> None:
    """Сохранить полный JSON-результат без создания огромного текстового файла."""
    serialized = json.dumps(
        _json_value(value), ensure_ascii=False, indent=None, allow_nan=False
    ).encode("utf-8")
    with gzip.open(path, "wb", compresslevel=6) as stream:
        stream.write(serialized)


def _write_summary_csv(path: Path, summary: Mapping[str, Any]) -> None:
    rows: list[tuple[str, Any, str]] = []
    units = {
        "final_time_ms": "мс",
        "final_position_m": "м",
        "final_velocity_m_s": "м/с",
        "max_mean_pressure_mpa": "МПа",
        "max_projectile_pressure_mpa": "МПа",
        "max_breech_pressure_mpa": "МПа",
        "time_max_mean_pressure_ms": "мс",
        "time_max_projectile_pressure_ms": "мс",
        "time_max_breech_pressure_ms": "мс",
        "time_start_movement_ms": "мс",
        "time_full_burn_projectile_ms": "мс",
        "time_full_burn_breech_ms": "мс",
        "position_at_full_burn_projectile_m": "м",
        "muzzle_mean_pressure_mpa": "МПа",
        "max_acceleration_g": "g",
        "max_acceleration_m_s2": "м/с²",
    }
    for key, value in summary.items():
        if isinstance(value, Mapping):
            for nested_key, nested_value in _flatten_mapping(value, prefix=key):
                rows.append((nested_key, nested_value, ""))
        else:
            rows.append((key, value, units.get(key, "")))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["parameter", "value", "unit"])
        writer.writerows(rows)


def _flatten_mapping(value: Mapping[str, Any], prefix: str) -> list[tuple[str, Any]]:
    result: list[tuple[str, Any]] = []
    for key, item in value.items():
        full_key = f"{prefix}.{key}"
        if isinstance(item, Mapping):
            result.extend(_flatten_mapping(item, full_key))
        else:
            result.append((full_key, item))
    return result


def _nested_value(value: Mapping[str, Any], dotted_key: str) -> Any:
    """Получить вложенное значение по ключу вида ``a.b.c``."""
    current: Any = value
    for part in dotted_key.split("."):
        if not isinstance(current, Mapping) or part not in current:
            return None
        current = current[part]
    return current


def _write_layers_csv(path: Path, layers: list[dict[str, Any]], powder_count: int) -> None:
    rows: list[dict[str, Any]] = []
    for layer in layers:
        row: dict[str, Any] = {
            "time_s": layer["t"],
            "step_count": layer["step_count"],
            "projectile_position_m": layer["x"][-1],
            "projectile_velocity_m_s": layer["u"][-1],
            "pressure_mean_pa": float(np.mean(layer["p"])),
            "pressure_projectile_pa": layer["p"][-1],
            "pressure_breech_pa": layer["p"][0],
            "pressure_max_pa": float(np.max(layer["p"])),
            "temperature_mean_k": float(np.mean(layer["T"])),
            "wall_temperature_mean_k": float(np.mean(layer["T_w"])),
        }
        for index in range(1, powder_count + 1):
            row[f"z_{index}_projectile"] = layer[f"z_{index}"][-1]
            row[f"psi_{index}_projectile"] = layer[f"psi_{index}"][-1]
            row[f"z_{index}_breech"] = layer[f"z_{index}"][0]
            row[f"psi_{index}_breech"] = layer[f"psi_{index}"][0]
        rows.append(row)
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_comparison_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Записать сравнение расчёта с референсной таблицей."""
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_layers_npz(path: Path, layers: list[dict[str, Any]]) -> None:
    arrays: dict[str, np.ndarray] = {}
    for layer_index, layer in enumerate(layers):
        for key, value in layer.items():
            if isinstance(value, np.ndarray):
                arrays[f"layer_{layer_index:05d}_{key}"] = value
    if arrays:
        np.savez_compressed(path, **arrays)


def _save_graphs(graphs_dir: Path, layers: list[dict[str, Any]], powder_count: int) -> None:
    """Построить чёрно-белые графики основных характеристик."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    times_ms = np.asarray([layer["t"] for layer in layers]) * 1e3
    position = np.asarray([layer["x"][-1] for layer in layers])
    velocity = np.asarray([layer["u"][-1] for layer in layers])
    pressure_mean = np.asarray([np.mean(layer["p"]) for layer in layers]) / 1e6
    pressure_projectile = np.asarray([layer["p"][-1] for layer in layers]) / 1e6
    pressure_breech = np.asarray([layer["p"][0] for layer in layers]) / 1e6
    temperature = np.asarray([np.mean(layer["T"]) for layer in layers])
    wall_temperature = np.asarray([np.mean(layer["T_w"]) for layer in layers])

    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(times_ms, pressure_mean, "k-", label="Среднее давление")
    axis.plot(times_ms, pressure_projectile, "k--", label="Давление у снаряда")
    axis.plot(times_ms, pressure_breech, "k:", label="Давление у дна ствола")
    axis.set_xlabel("Время, мс")
    axis.set_ylabel("Давление, МПа")
    axis.grid(True, linestyle=":")
    axis.legend()
    figure.tight_layout()
    figure.savefig(graphs_dir / "pressure_vs_time.png", dpi=160)
    plt.close(figure)

    figure, velocity_axis = plt.subplots(figsize=(9, 5.5))
    position_axis = velocity_axis.twinx()
    velocity_axis.plot(times_ms, velocity, "k-", label="Скорость снаряда")
    position_axis.plot(times_ms, position, "k--", label="Положение снаряда")
    velocity_axis.set_xlabel("Время, мс")
    velocity_axis.set_ylabel("Скорость, м/с")
    position_axis.set_ylabel("Положение, м")
    velocity_axis.grid(True, linestyle=":")
    figure.tight_layout()
    figure.savefig(graphs_dir / "motion_vs_time.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    for index in range(1, powder_count + 1):
        axis.plot(
            times_ms,
            [layer[f"psi_{index}"][-1] for layer in layers],
            linestyle="-" if index % 2 else "--",
            label=f"Полнота сгорания у снаряда, порох {index}",
        )
        axis.plot(
            times_ms,
            [layer[f"psi_{index}"][0] for layer in layers],
            linestyle=":" if index % 2 else "-.",
            label=f"Полнота сгорания у дна, порох {index}",
        )
    axis.axhline(1.0, color="k", linestyle="--", linewidth=0.8)
    axis.set_xlabel("Время, мс")
    axis.set_ylabel("Относительная полнота сгорания, безразмерная")
    axis.set_ylim(bottom=0)
    axis.grid(True, linestyle=":")
    axis.legend(fontsize=8)
    figure.tight_layout()
    figure.savefig(graphs_dir / "burn_fraction_vs_time.png", dpi=160)
    plt.close(figure)

    figure, axis = plt.subplots(figsize=(9, 5.5))
    axis.plot(times_ms, temperature, "k-", label="Газ")
    axis.plot(times_ms, wall_temperature, "k--", label="Стенка ствола")
    axis.set_xlabel("Время, мс")
    axis.set_ylabel("Температура, К")
    axis.grid(True, linestyle=":")
    axis.legend()
    figure.tight_layout()
    figure.savefig(graphs_dir / "temperature_vs_time.png", dpi=160)
    plt.close(figure)
