"""Построение временных диаграмм для уже найденных баллистических решений.

Модуль не запускает оптимизацию. Он читает три лучшие точки из сохранённой
сводки ``W_pm`` или ``Z_B5``, восстанавливает для них вход прямой задачи,
выполняет только фиксированные расчёты при трёх температурах и строит один
общий график для каждой точки.
"""

from __future__ import annotations

import csv
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from direct_problem import PROJECT_ROOT, DirectProblemResult, run_direct_problem
from inverse_problem import (
    InversePhysicsConfig,
    MixtureSensitivityExperiment,
    build_mixture_input,
)


DEFAULT_INVERSE_RESULTS_ROOT = PROJECT_ROOT / "Results" / "Inverse problem"
WPM_ENGINEERING_RESULTS_SUBROOT = Path("W_pm") / "Physical model"
DEFAULT_TEMPERATURES = (
    ("minus50", -50.0, 223.15),
    ("plus20", 20.0, 293.15),
    ("plus50", 50.0, 323.15),
)
TEMPERATURE_COLORS = {
    "minus50": "#2f5393",
    "plus20": "#18a95c",
    "plus50": "#d47a2c",
}
CATEGORY_ORDER = ("single_component", "two_component", "three_component")
TARGET_VELOCITY_M_S = 700.0
TRAJECTORY_FIGSIZE_INCHES = (10.5, 11)
ZB5_BOTTOM_PRESSURE_LEGEND_CATEGORIES = frozenset(
    {"single_component", "two_component", "three_component"}
)
FULL_BURN_MARKERS = {
    1: "^",  # треугольник основанием вверх
    2: "D",  # ромб
    3: "x",  # крест
}


@dataclass(frozen=True)
class BestSolution:
    """Параметры одной точки из итоговой сводки оптимизатора."""

    criterion: str
    category: str
    component_names: tuple[str, ...]
    fractions: tuple[float, ...]
    delta_kg_m3: float
    charge_ratio: float
    score: float | None
    summary: Mapping[str, Any]

    @property
    def component_label(self) -> str:
        """Вернуть состав с массовыми долями для заголовка графика."""
        parts = [
            f"{name} — {100.0 * fraction:.2f}%"
            for name, fraction in zip(self.component_names, self.fractions)
            if fraction > 1e-12
        ]
        return "; ".join(parts)


def _pressure_curve_legend_kwargs(solution: BestSolution) -> dict[str, Any]:
    """Определить размещение легенды кривых давления для решения."""
    if (
        solution.criterion == "Z_B5"
        and solution.category in ZB5_BOTTOM_PRESSURE_LEGEND_CATEGORIES
    ):
        return {
            "loc": "lower center",
            "bbox_to_anchor": (0.5, 0.02),
        }
    return {"loc": "upper left"}


def _read_json(path: Path) -> dict[str, Any]:
    """Прочитать JSON-сводку и проверить её базовую структуру."""
    if not path.is_file():
        raise FileNotFoundError(f"Не найдена сводка лучших решений: {path}")
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError(f"Сводка должна содержать JSON-объект: {path}")
    return value


def _criterion_results_root(criterion: str, inverse_results_root: Path) -> Path:
    """Вернуть корень актуального профиля расчётов критерия.

    В каталоге W_pm сохранён исторический запуск без теплообмена и
    противодавления. Инженерный batch находится в отдельном профиле
    ``Physical model``; использование старого каталога здесь недопустимо,
    поскольку оно незаметно меняет физическую постановку графиков.
    """
    if criterion == "W_pm":
        return inverse_results_root / WPM_ENGINEERING_RESULTS_SUBROOT
    if criterion == "Z_B5":
        return inverse_results_root / "Z_B5"
    raise ValueError(f"Неизвестный критерий: {criterion}")


def _summary_path(criterion: str, inverse_results_root: Path) -> Path:
    """Вернуть путь к актуальной JSON-сводке критерия."""
    results_root = _criterion_results_root(criterion, inverse_results_root)
    if criterion == "W_pm":
        return results_root / "Other" / "all_compositions_best.json"
    return results_root / "Other" / "Z_B5_best.json"


def _components_from_summary(summary: Mapping[str, Any]) -> tuple[tuple[str, ...], tuple[float, ...]]:
    """Извлечь имена компонентов и доли, сохранив нулевой компонент-контракт.

    Итоговая строка однокомпонентного решения содержит также второй, нулевой
    компонент. Он нужен для совместимости с ``build_mixture_input``, который
    принимает минимум две позиции, а нулевая навеска отбрасывается внутри него.
    """
    names: list[str] = []
    fractions: list[float] = []
    for index in range(1, 10):
        name = summary.get(f"component_{index}")
        fraction = summary.get(f"alpha_{index}")
        if name is None and fraction is None:
            continue
        if name is None or fraction is None:
            raise ValueError(f"Неполное описание компонента {index} в сводке")
        numeric_fraction = float(fraction)
        if not math.isfinite(numeric_fraction) or not 0.0 <= numeric_fraction <= 1.0:
            raise ValueError(f"Некорректная массовая доля компонента {index}")
        names.append(str(name))
        fractions.append(numeric_fraction)

    if len(names) < 2:
        names.append("ДРП")
        fractions.append(0.0)
    total = sum(fractions)
    if not math.isclose(total, 1.0, rel_tol=0.0, abs_tol=1e-7):
        raise ValueError(f"Сумма массовых долей равна {total}, ожидалась 1")
    # Убираем небольшую погрешность сериализации, не меняя физический состав.
    fractions[-1] = 1.0 - sum(fractions[:-1])
    return tuple(names), tuple(fractions)


def parse_best_solutions(payload: Mapping[str, Any], criterion: str) -> list[BestSolution]:
    """Преобразовать поле ``final_summary`` JSON-сводки в список точек."""
    rows = payload.get("final_summary")
    if not isinstance(rows, list):
        raise ValueError(f"В сводке {criterion} отсутствует список final_summary")

    by_category: dict[str, BestSolution] = {}
    for row in rows:
        if not isinstance(row, Mapping):
            continue
        category = str(row.get("summary_category", ""))
        if category not in CATEGORY_ORDER:
            continue
        names, fractions = _components_from_summary(row)
        score_value = row.get("W_pm_plus20_m3" if criterion == "W_pm" else "Z_B5")
        by_category[category] = BestSolution(
            criterion=criterion,
            category=category,
            component_names=names,
            fractions=fractions,
            delta_kg_m3=float(row["Delta_kg_m3"]),
            charge_ratio=float(row["omega_over_q"]),
            score=float(score_value) if score_value is not None else None,
            summary=row,
        )

    missing = [category for category in CATEGORY_ORDER if category not in by_category]
    if missing:
        raise ValueError(f"В сводке {criterion} отсутствуют категории: {', '.join(missing)}")
    return [by_category[category] for category in CATEGORY_ORDER]


def load_best_solutions(
    criterion: str,
    inverse_results_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
) -> tuple[list[BestSolution], dict[str, Any]]:
    """Загрузить лучшие решения и конфигурацию прямого расчёта."""
    payload = _read_json(_summary_path(criterion, inverse_results_root))
    return parse_best_solutions(payload, criterion), payload


def _experiment_for_solution(
    solution: BestSolution,
    payload: Mapping[str, Any],
) -> MixtureSensitivityExperiment:
    """Собрать фиксированный эксперимент из параметров сохранённого batch."""
    config = payload.get("config")
    config = config if isinstance(config, Mapping) else {}
    temperatures = config.get("temperatures_K")
    temperature_values = tuple(float(value) for value in temperatures) if temperatures else ()
    if temperature_values and len(temperature_values) != 3:
        raise ValueError("Сводка должна содержать три температурных режима")
    if temperature_values and tuple(round(value, 2) for value in temperature_values) != tuple(
        round(item[2], 2) for item in DEFAULT_TEMPERATURES
    ):
        raise ValueError("Температурная сетка сводки не совпадает с −50/+20/+50 °C")
    physics_payload = config.get("physics")
    if not isinstance(physics_payload, Mapping):
        raise ValueError(
            "Сводка не содержит физическую конфигурацию инженерного запуска; "
            "график не должен строиться по legacy-результату"
        )
    physics = InversePhysicsConfig.from_dict(physics_payload)
    if not physics.is_engineering:
        raise ValueError(
            "Сводка содержит неинженерную физическую конфигурацию; "
            "ожидались p_0a=101325 Па, shock_wave=True, heat_enabled=True "
            "и heat_barrel=True"
        )

    return MixtureSensitivityExperiment(
        delta_kg_m3=solution.delta_kg_m3,
        charge_ratio=solution.charge_ratio,
        n_cells=int(config.get("n_cells", 300)),
        cfl=float(config.get("CFL", 0.9)),
        dt_s=float(config.get("dt_s", 1e-6)),
        integration_method=str(config.get("integration_method", "rk4")),
        steps_max=int(config.get("steps_max", 100_000)),
        physics=physics,
        label=f"trajectory_{solution.criterion}_{solution.category}",
    )


def _series_from_layers(layers: Sequence[Mapping[str, Any]]) -> dict[str, np.ndarray]:
    """Извлечь временные ряды снаряда и давления из расчётных слоёв."""
    if not layers:
        raise ValueError("Расчёт не содержит слоёв")
    return {
        "time_ms": np.asarray([float(layer["t"]) for layer in layers]) * 1e3,
        "position_m": np.asarray([float(layer["x"][-1]) for layer in layers]),
        "velocity_m_s": np.asarray([float(layer["u"][-1]) for layer in layers]),
        "pressure_mean_mpa": np.asarray(
            [float(np.mean(layer["p"])) for layer in layers]
        )
        / 1e6,
        "pressure_projectile_mpa": np.asarray(
            [float(layer["p"][-1]) for layer in layers]
        )
        / 1e6,
        "pressure_breech_mpa": np.asarray(
            [float(layer["p"][0]) for layer in layers]
        )
        / 1e6,
    }


def _first_index(values: np.ndarray, predicate: Any) -> int | None:
    """Найти первый индекс, удовлетворяющий условию."""
    indices = np.flatnonzero(predicate(values))
    return int(indices[0]) if len(indices) else None


def extract_characteristic_points(
    layers: Sequence[Mapping[str, Any]],
    component_names: Sequence[str] = (),
    target_velocity_m_s: float = TARGET_VELOCITY_M_S,
) -> list[dict[str, Any]]:
    """Определить характерные точки временного процесса.

    В список входят начало движения, максимумы среднего/граничного давления,
    достижение целевой скорости, точки распада зерна ``z=1``, полное сгорание
    компонентов и конечная точка.
    """
    series = _series_from_layers(layers)
    time_ms = series["time_ms"]
    position = series["position_m"]
    velocity = series["velocity_m_s"]
    pressure_mean = series["pressure_mean_mpa"]
    pressure_projectile = series["pressure_projectile_mpa"]
    pressure_breech = series["pressure_breech_mpa"]

    points: list[dict[str, Any]] = []

    def add(event: str, index: int | None, label: str) -> None:
        if index is None:
            return
        points.append(
            {
                "event": event,
                "label": label,
                "index": index,
                "time_ms": float(time_ms[index]),
                "position_m": float(position[index]),
                "velocity_m_s": float(velocity[index]),
                "pressure_mean_mpa": float(pressure_mean[index]),
                "pressure_projectile_mpa": float(pressure_projectile[index]),
                "pressure_breech_mpa": float(pressure_breech[index]),
            }
        )

    add(
        "start_motion",
        _first_index(velocity, lambda values: values > 1e-9),
        "начало движения",
    )
    add(
        "max_mean_pressure",
        int(np.argmax(pressure_mean)),
        "максимум среднего давления",
    )
    add(
        "max_projectile_pressure",
        int(np.argmax(pressure_projectile)),
        "максимум давления у снаряда",
    )
    add(
        "max_breech_pressure",
        int(np.argmax(pressure_breech)),
        "максимум давления у дна каморы",
    )
    add(
        "target_velocity",
        _first_index(velocity, lambda values: values >= target_velocity_m_s - 1e-6),
        f"достижение {target_velocity_m_s:g} м/с",
    )

    for index, component_name in enumerate(component_names, start=1):
        z_key = f"z_{index}"
        psi_key = f"psi_{index}"
        if z_key not in layers[0] or psi_key not in layers[0]:
            continue
        z_projectile = np.asarray(
            [float(layer[z_key][-1]) for layer in layers], dtype=float
        )
        z_breech = np.asarray(
            [float(layer[z_key][0]) for layer in layers], dtype=float
        )
        add(
            f"grain_disintegration_projectile_{index}",
            _first_index(z_projectile, lambda values: values >= 1.0 - 1e-10),
            f"распад порохового зерна: {component_name}",
        )
        add(
            f"grain_disintegration_breech_{index}",
            _first_index(z_breech, lambda values: values >= 1.0 - 1e-10),
            f"распад порохового зерна: {component_name}",
        )
        psi_projectile = np.asarray(
            [float(layer[psi_key][-1]) for layer in layers], dtype=float
        )
        burn_index = _first_index(psi_projectile, lambda values: values >= 1.0 - 1e-10)
        add(
            f"full_burn_component_{index}",
            burn_index,
            f"полное сгорание: {component_name}",
        )

    add("final", len(layers) - 1, "конечная точка расчёта")
    return points


def _write_csv(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    """Записать CSV с объединённым набором полей."""
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def _trajectory_rows(
    layers: Sequence[Mapping[str, Any]],
    component_count: int,
) -> list[dict[str, Any]]:
    """Подготовить компактную таблицу временных рядов для проверки графика."""
    rows: list[dict[str, Any]] = []
    for layer in layers:
        row: dict[str, Any] = {
            "time_s": float(layer["t"]),
            "time_ms": float(layer["t"]) * 1e3,
            "projectile_position_m": float(layer["x"][-1]),
            "projectile_velocity_m_s": float(layer["u"][-1]),
            "pressure_mean_mpa": float(np.mean(layer["p"])) / 1e6,
            "pressure_projectile_mpa": float(layer["p"][-1]) / 1e6,
            "pressure_breech_mpa": float(layer["p"][0]) / 1e6,
            "pressure_max_mpa": float(np.max(layer["p"])) / 1e6,
        }
        for index in range(1, component_count + 1):
            if f"z_{index}" not in layer or f"psi_{index}" not in layer:
                continue
            row[f"z_{index}_projectile"] = float(layer[f"z_{index}"][-1])
            row[f"psi_{index}_projectile"] = float(layer[f"psi_{index}"][-1])
            row[f"z_{index}_breech"] = float(layer[f"z_{index}"][0])
            row[f"psi_{index}_breech"] = float(layer[f"psi_{index}"][0])
        rows.append(row)
    return rows


def _plot_solution(
    solution: BestSolution,
    runs: Mapping[str, DirectProblemResult],
    output_directory: Path,
) -> list[dict[str, Any]]:
    """Построить общий график и сохранить данные одной точки."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    output_directory.mkdir(parents=True, exist_ok=True)
    characteristic_rows: list[dict[str, Any]] = []
    series_by_stage: dict[str, dict[str, np.ndarray]] = {}

    for stage, _temperature_c, _temperature_k in DEFAULT_TEMPERATURES:
        result = runs[stage]
        if not result.is_success:
            raise RuntimeError(
                f"Прямой расчёт {solution.criterion}/{solution.category}/{stage} "
                f"завершился со статусом {result.status}: {result.error_message or result.diagnostics}"
            )
        series_by_stage[stage] = _series_from_layers(result.layers)
        points = extract_characteristic_points(
            result.layers,
            solution.component_names,
        )
        for point in points:
            characteristic_rows.append(
                {
                    "criterion": solution.criterion,
                    "category": solution.category,
                    "stage": stage,
                    "temperature_C": _temperature_c,
                    **point,
                }
            )
        _write_csv(
            output_directory / f"trajectory_{stage}.csv",
            _trajectory_rows(result.layers, len(solution.component_names)),
        )

    figure, axes = plt.subplots(
        3,
        1,
        figsize=TRAJECTORY_FIGSIZE_INCHES,
        sharex=True,
    )
    pressure_axis, velocity_axis, position_axis = axes
    max_time_ms = max(float(values["time_ms"][-1]) for values in series_by_stage.values())
    x_limit = max_time_ms * 1.04 if max_time_ms > 0 else 1.0

    for stage, temperature_c, _temperature_k in DEFAULT_TEMPERATURES:
        values = series_by_stage[stage]
        color = TEMPERATURE_COLORS[stage]
        temperature_label = f"{temperature_c:+g} °C"
        pressure_axis.plot(
            values["time_ms"],
            values["pressure_mean_mpa"],
            color=color,
            linewidth=2.2,
            label=fr"$p_m$, {temperature_label}",
        )
        pressure_axis.plot(
            values["time_ms"],
            values["pressure_projectile_mpa"],
            color=color,
            linestyle="--",
            linewidth=0.9,
            alpha=0.65,
            label=fr"$p_p$, {temperature_label}",
        )
        pressure_axis.plot(
            values["time_ms"],
            values["pressure_breech_mpa"],
            color=color,
            linestyle=":",
            linewidth=0.9,
            alpha=0.65,
            label=fr"$p_b$, {temperature_label}",
        )
        velocity_axis.plot(
            values["time_ms"],
            values["velocity_m_s"],
            color=color,
            linewidth=2.0,
            label=fr"$\upsilon_p$, {temperature_label}",
        )
        position_axis.plot(
            values["time_ms"],
            values["position_m"],
            color=color,
            linewidth=2.0,
            label=fr"$x_p$, {temperature_label}",
        )

        points = [
            point
            for point in characteristic_rows
            if point["stage"] == stage
        ]
        max_pressure = next(
            (point for point in points if point["event"] == "max_mean_pressure"),
            None,
        )
        if max_pressure is not None:
            pressure_axis.scatter(
                max_pressure["time_ms"],
                max_pressure["pressure_mean_mpa"],
                color=color,
                marker="*",
                s=100,
                zorder=5,
            )
        target = next((point for point in points if point["event"] == "target_velocity"), None)
        if target is not None:
            velocity_axis.scatter(
                target["time_ms"],
                target["velocity_m_s"],
                color=color,
                marker="o",
                s=42,
                zorder=5,
            )
            position_axis.scatter(
                target["time_ms"],
                target["position_m"],
                color=color,
                marker="o",
                s=42,
                zorder=5,
            )
        start_motion = next(
            (point for point in points if point["event"] == "start_motion"),
            None,
        )
        if start_motion is not None:
            velocity_axis.scatter(
                start_motion["time_ms"],
                start_motion["velocity_m_s"],
                color=color,
                marker="P",
                s=30,
                zorder=5,
            )
            position_axis.scatter(
                start_motion["time_ms"],
                start_motion["position_m"],
                color=color,
                marker="P",
                s=30,
                zorder=5,
            )

        final = next((point for point in points if point["event"] == "final"), None)
        if final is not None:
            position_axis.scatter(
                final["time_ms"],
                final["position_m"],
                color=color,
                marker="s",
                s=36,
                zorder=5,
            )

    # Маркеры событий давления наносятся на кривую среднего баллистического
    # давления. События распада зерна сохраняются в CSV, но на диаграмме не
    # отображаются.
    for stage, _temperature_c, _temperature_k in DEFAULT_TEMPERATURES:
        color = TEMPERATURE_COLORS[stage]
        points = [point for point in characteristic_rows if point["stage"] == stage]
        for point in points:
            event = str(point["event"])
            if event.startswith("full_burn_component_"):
                pressure_value = point["pressure_mean_mpa"]
                component_index = int(event.rsplit("_", 1)[-1])
                marker = FULL_BURN_MARKERS.get(component_index, "x")
            else:
                continue
            pressure_axis.scatter(
                point["time_ms"],
                pressure_value,
                color=color,
                marker=marker,
                s=58,
                linewidths=1.5,
                zorder=7,
            )

    # Вертикальные линии показывают моменты полного сгорания. Текстовые
    # обозначения этих событий находятся в легенде точек.
    burn_points = [
        point
        for point in characteristic_rows
        if point["event"].startswith("full_burn_component_")
    ]
    used_burn_times: set[tuple[str, float]] = set()
    for point in burn_points:
        key = (point["stage"], round(float(point["time_ms"]), 9))
        if key in used_burn_times:
            continue
        used_burn_times.add(key)
        color = TEMPERATURE_COLORS[point["stage"]]
        pressure_axis.axvline(
            point["time_ms"],
            color=color,
            linestyle="-.",
            linewidth=0.8,
            alpha=0.45,
        )

    pressure_axis.set_ylabel("Давление, МПа")
    velocity_axis.set_ylabel(r"Скорость $\upsilon_p$, м/с")
    position_axis.set_ylabel(r"Координата $x_p$, м")
    position_axis.set_xlabel("Время, мс")
    pressure_axis.set_xlim(0.0, x_limit)
    pressure_curve_legend = None
    for axis in axes:
        axis.grid(True, color="#b7b7b7", linewidth=0.7, alpha=0.7)
        axis.set_axisbelow(True)
        legend_kwargs = (
            _pressure_curve_legend_kwargs(solution)
            if axis is pressure_axis
            else {"loc": "upper left"}
        )
        curve_legend = axis.legend(
            fontsize=8,
            ncol=3,
            framealpha=0.9,
            **legend_kwargs,
        )
        if axis is pressure_axis:
            pressure_curve_legend = curve_legend

    from matplotlib.lines import Line2D

    point_legend_handles = [
        Line2D([], [], color="black", marker="P", linestyle="None", markersize=7,
               label="начало движения"),
        Line2D([], [], color="black", marker="*", linestyle="None", markersize=9,
               label="максимум среднего давления"),
        Line2D([], [], color="black", marker="o", linestyle="None", markersize=7,
               label="достижение 700 м/с"),
        Line2D([], [], color="black", marker="s", linestyle="None", markersize=7,
               label="конечная точка"),
    ]
    if any(
        str(point["event"]).startswith("full_burn_component_")
        for point in characteristic_rows
    ):
        for index, component_name in enumerate(solution.component_names, start=1):
            if index > 3 or solution.fractions[index - 1] <= 1e-12:
                continue
            point_legend_handles.append(
                Line2D(
                    [],
                    [],
                    color="black",
                    marker=FULL_BURN_MARKERS[index],
                    linestyle="None",
                    markersize=7,
                    label=f"полное сгорание: {component_name} (ψ{index}=1)",
                )
            )
    if burn_points:
        point_legend_handles.append(
            Line2D(
                [],
                [],
                color="0.35",
                linestyle="-.",
                linewidth=1.0,
                label="вертикальная линия: момент ψ=1",
            )
        )
    point_legend = pressure_axis.legend(
        handles=point_legend_handles,
        title="Обозначения точек",
        loc="upper right",
        fontsize=7,
        title_fontsize=8,
        framealpha=0.9,
    )
    pressure_axis.add_artist(point_legend)
    if pressure_curve_legend is not None:
        pressure_axis.add_artist(pressure_curve_legend)

    title = (
        f"{solution.criterion}: {solution.category}\n"
        f"{solution.component_label}; Δ={solution.delta_kg_m3:g} кг/м³; "
        f"ω/q={solution.charge_ratio:g}"
    )
    figure.suptitle(title, fontsize=13, fontweight="bold")
    figure.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    figure.savefig(output_directory / "trajectory.png", dpi=180)
    plt.close(figure)

    _write_csv(output_directory / "characteristic_points.csv", characteristic_rows)
    return characteristic_rows


def plot_best_solutions(
    inverse_results_root: Path = DEFAULT_INVERSE_RESULTS_ROOT,
    criteria: Sequence[str] = ("W_pm", "Z_B5"),
) -> list[Path]:
    """Построить графики для всех лучших решений указанных критериев."""
    saved_graphs: list[Path] = []
    for criterion in criteria:
        solutions, payload = load_best_solutions(criterion, inverse_results_root)
        for solution in solutions:
            experiment = _experiment_for_solution(solution, payload)
            runs: dict[str, DirectProblemResult] = {}
            for stage, _temperature_c, temperature_k in DEFAULT_TEMPERATURES:
                data = build_mixture_input(
                    experiment,
                    solution.component_names,
                    solution.fractions,
                    temperature_k,
                )
                runs[stage] = run_direct_problem(data)

            output_directory = (
                _criterion_results_root(criterion, inverse_results_root)
                / "Graphs"
                / "Direct trajectories"
                / solution.category
            )
            _plot_solution(solution, runs, output_directory)
            summary = {
                "criterion": solution.criterion,
                "category": solution.category,
                "component_names": list(solution.component_names),
                "fractions": list(solution.fractions),
                "Delta_kg_m3": solution.delta_kg_m3,
                "omega_over_q": solution.charge_ratio,
                "score": solution.score,
                "physics": payload.get("config", {}).get("physics"),
                "direct_runs": {
                    stage: {
                        "temperature_C": temperature_c,
                        "status": runs[stage].status,
                        "stop_reason": runs[stage].stop_reason,
                        "summary": runs[stage].summary,
                    }
                    for stage, temperature_c, _temperature_k in DEFAULT_TEMPERATURES
                },
            }
            (output_directory / "trajectory_summary.json").write_text(
                json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False),
                encoding="utf-8",
            )
            saved_graphs.append(output_directory / "trajectory.png")
    return saved_graphs


def main() -> int:
    """Запустить построение графиков напрямую из корня проекта."""
    paths = plot_best_solutions()
    for path in paths:
        print(f"График сохранён: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
