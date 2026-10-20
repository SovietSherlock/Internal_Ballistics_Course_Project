"""Лабораторная работа № 2: методы оптимизации.

Файл намеренно отделён от ``main.py`` лабораторной работы № 1. На первом
этапе здесь собраны аналитическая постановка задачи и независимые проверки;
вычислительный эксперимент добавляется последующими этапами.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt


ROOT_DIR = Path(__file__).resolve().parent
LAB2_DIR = ROOT_DIR / "Lab_2"
RESULTS_DIR = LAB2_DIR / "results"
FIGURES_DIR = LAB2_DIR / "figures"

MAIN_A = 1.0
CONTROL_A = 0.0
DEFAULT_RHO = 100.0
FEASIBILITY_TOLERANCE = 1.0e-6
X_BOUNDS = (-2.5, 2.0)
Y_BOUNDS = (-1.5, 3.0)


@dataclass(frozen=True)
class PointValue:
    """Точка и значение исходной функции."""

    x: float
    y: float
    value: float


def objective_function(
    x: float | np.ndarray, y: float | np.ndarray, a: float = MAIN_A
) -> float | np.ndarray:
    """Вычислить исходную безразмерную функцию ``f_a``."""

    value = np.asarray(x * x + y * y + a * (2.0 - np.cos(4.0 * x) - np.cos(4.0 * y)))
    return float(value) if value.ndim == 0 else value


def objective_gradient(x: float, y: float, a: float = MAIN_A) -> np.ndarray:
    """Аналитический градиент ``f_a``."""

    return np.asarray(
        [2.0 * x + 4.0 * a * np.sin(4.0 * x), 2.0 * y + 4.0 * a * np.sin(4.0 * y)],
        dtype=float,
    )


def domain_vertices() -> tuple[tuple[float, float], ...]:
    """Вершины области из трёх попарных пересечений её границ."""

    return ((-2.5, 3.0), (2.0, 3.0), (2.0, -1.5))


def constraint_residuals(x: float, y: float) -> np.ndarray:
    """Вернуть нормированные остатки ограничений в порядке задания."""

    return np.asarray(
        [(x - 2.0) / 4.5, (y - 3.0) / 4.5, (0.5 - x - y) / 9.0],
        dtype=float,
    )


def violation(x: float, y: float) -> float:
    """Вычислить ненормированную сверху величину нарушения ``v``."""

    return float(max(0.0, *constraint_residuals(x, y)))


def is_feasible(x: float, y: float) -> bool:
    """Проверить численную допустимость исходной области."""

    return violation(x, y) <= FEASIBILITY_TOLERANCE


def penalty(x: float, y: float) -> float:
    """Вычислить общий квадратичный штраф ``P``."""

    residuals = constraint_residuals(x, y)
    return float(np.square(np.maximum(0.0, residuals)).sum())


def signed_objective(x: float, y: float, a: float, direction: str) -> float:
    """Вернуть минимизируемую цель ``J_s = s f_a``."""

    if direction not in {"min", "max"}:
        raise ValueError("direction must be 'min' or 'max'")
    sign = 1.0 if direction == "min" else -1.0
    return sign * objective_function(x, y, a)


def penalized_objective(
    x: float,
    y: float,
    a: float,
    direction: str,
    rho: float = DEFAULT_RHO,
) -> float:
    """Вернуть штрафную цель ``F_s = s f_a + rho P``."""

    return signed_objective(x, y, a, direction) + rho * penalty(x, y)


def analytical_control_points() -> dict[str, PointValue]:
    """Аналитические экстремумы ``f_0=x²+y²`` на треугольной области."""

    minimum_x = minimum_y = 0.25
    maximum_x, maximum_y = -2.5, 3.0
    return {
        "min": PointValue(
            minimum_x,
            minimum_y,
            objective_function(minimum_x, minimum_y, CONTROL_A),
        ),
        "max": PointValue(
            maximum_x,
            maximum_y,
            objective_function(maximum_x, maximum_y, CONTROL_A),
        ),
    }


def finite_difference_gradient(
    x: float, y: float, a: float = MAIN_A, step: float = 1.0e-6
) -> np.ndarray:
    """Центральная разность для независимой проверки градиента."""

    dx = (
        objective_function(x + step, y, a) - objective_function(x - step, y, a)
    ) / (2.0 * step)
    dy = (
        objective_function(x, y + step, a) - objective_function(x, y - step, a)
    ) / (2.0 * step)
    return np.asarray([dx, dy], dtype=float)


def _domain_mask(x_values: np.ndarray, y_values: np.ndarray) -> np.ndarray:
    """Маска точек исходной области для графической диагностики."""

    x_grid, y_grid = np.meshgrid(x_values, y_values)
    return (
        (x_grid <= 2.0)
        & (y_grid <= 3.0)
        & (x_grid + y_grid >= 0.5)
    )


def build_preliminary_map(a: float = MAIN_A, nodes: int = 250) -> Path:
    """Построить диагностическую карту функции без участия оптимизаторов."""

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    x_values = np.linspace(*X_BOUNDS, nodes)
    y_values = np.linspace(*Y_BOUNDS, nodes)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    values = objective_function(x_grid, y_grid, a)
    values = np.ma.masked_where(~_domain_mask(x_values, y_values), values)

    figure, axis = plt.subplots(figsize=(8.0, 6.0))
    contour = axis.contourf(x_grid, y_grid, values, levels=30, cmap="viridis")
    axis.plot(
        [vertex[0] for vertex in (*domain_vertices(), domain_vertices()[0])],
        [vertex[1] for vertex in (*domain_vertices(), domain_vertices()[0])],
        color="black",
        linestyle="--",
        linewidth=1.2,
        label="граница области",
    )
    axis.set_xlabel("x (безразмерная величина)")
    axis.set_ylabel("y (безразмерная величина)")
    axis.set_title(f"Предварительная карта $f_a$, a={a:g}")
    axis.legend()
    figure.colorbar(contour, ax=axis, label="$f_a$ (безразмерная величина)")
    figure.tight_layout()
    output_path = FIGURES_DIR / "preliminary_map.png"
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def check_analytical() -> None:
    """Проверить постановку, формулы и контрольные аналитические точки."""

    vertices = domain_vertices()
    assert len(vertices) == 3
    for x, y in vertices:
        assert x <= 2.0 and y <= 3.0 and x + y >= 0.5

    control = analytical_control_points()
    assert np.isclose(control["min"].value, 0.125)
    assert np.isclose(control["max"].value, 15.25)
    assert is_feasible(control["min"].x, control["min"].y)
    assert is_feasible(control["max"].x, control["max"].y)

    test_points: Iterable[tuple[float, float]] = (
        (-1.0, 2.0),
        (0.25, 0.25),
        (1.4, 1.7),
        (2.0, -1.5),
    )
    for x, y in test_points:
        analytical = objective_gradient(x, y, MAIN_A)
        numerical = finite_difference_gradient(x, y, MAIN_A)
        np.testing.assert_allclose(analytical, numerical, rtol=2.0e-5, atol=2.0e-5)

    assert np.isclose(penalty(0.25, 0.25), 0.0)
    assert penalty(0.0, 0.0) > 0.0
    sample_value = objective_function(0.75, 1.0, MAIN_A)
    assert np.isclose(signed_objective(0.75, 1.0, MAIN_A, "min"), sample_value)
    assert np.isclose(signed_objective(0.75, 1.0, MAIN_A, "max"), -sample_value)


def print_analytical_summary() -> None:
    """Вывести проверяемые аналитические сведения для журнала запуска."""

    print("ЛР2: аналитическая постановка проверена")
    print(f"Вершины области: {domain_vertices()}")
    for direction, point in analytical_control_points().items():
        print(
            f"Контроль a=0, {direction}: "
            f"(x, y)=({point.x:g}, {point.y:g}), f={point.value:g}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=("check",),
        nargs="?",
        default="check",
        help="команда первого этапа лабораторной работы",
    )
    args = parser.parse_args()
    if args.command == "check":
        check_analytical()
        preliminary_map = build_preliminary_map()
        print_analytical_summary()
        print(f"Предварительная карта сохранена: {preliminary_map}")


if __name__ == "__main__":
    main()
