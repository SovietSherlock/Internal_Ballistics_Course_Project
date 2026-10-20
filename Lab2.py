"""Лабораторная работа № 2: методы оптимизации.

Файл намеренно отделён от ``main.py`` лабораторной работы № 1. На первом
этапе здесь собраны аналитическая постановка задачи и независимые проверки;
вычислительный эксперимент добавляется последующими этапами.
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable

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
RHO_VALUES = (1.0, 10.0, 100.0)
EVALUATION_BUDGET = 600
FEASIBILITY_TOLERANCE = 1.0e-6
X_BOUNDS = (-2.5, 2.0)
Y_BOUNDS = (-1.5, 3.0)
RUN_SEEDS = (11, 23, 37, 51, 71)
RUN_STARTS = ((-1.0, 2.0), (0.25, 0.25), (1.5, 2.5), (-2.0, 2.75), (1.0, -0.25))
METHOD_NAMES = ("SLSQP-C", "DE-C", "SLSQP-P", "TPE-P")


@dataclass(frozen=True)
class PointValue:
    """Точка и значение исходной функции."""

    x: float
    y: float
    value: float


@dataclass(frozen=True)
class PointMetrics:
    """Полный набор проверяемых величин в одной точке."""

    x: float
    y: float
    f_raw: float
    objective: float
    g1: float
    g2: float
    g3: float
    violation: float
    penalty: float
    feasible: bool
    penalized_objective: float


@dataclass(frozen=True)
class RunSpec:
    """Полное описание одного независимого запуска."""

    phase: str
    method: str
    direction: str
    a: float
    rho: float | None
    run_id: int
    seed: int | None
    start: tuple[float, float] | None

    @property
    def run_key(self) -> str:
        """Стабильный идентификатор запуска для CSV-журналов."""

        rho_part = "none" if self.rho is None else f"{self.rho:g}"
        return (
            f"{self.phase}_{self.direction}_{self.method}"
            f"_a{self.a:g}_rho{rho_part}_run{self.run_id}"
        )

    @property
    def is_penalized(self) -> bool:
        return self.method.endswith("-P")


class BudgetExceeded(RuntimeError):
    """Штатное контролируемое завершение при исчерпании бюджета ``f``."""


@dataclass
class EvaluationBudget:
    """Счётчик реальных вычислений цели и журнал точек одного запуска."""

    spec: RunSpec
    cap: int = EVALUATION_BUDGET
    records: list[dict[str, Any]] | None = None
    iteration_records: list[dict[str, Any]] | None = None
    n_grad: int = 0

    def __post_init__(self) -> None:
        if self.records is None:
            self.records = []
        if self.iteration_records is None:
            self.iteration_records = []

    @property
    def n_eval(self) -> int:
        return len(self.records or [])

    def evaluate(self, point: np.ndarray | Iterable[float]) -> PointMetrics:
        """Вычислить и записать одну реальную оценку ``f``."""

        if self.n_eval >= self.cap:
            raise BudgetExceeded(
                f"{self.spec.run_key}: достигнут бюджет B={self.cap} вычислений f"
            )
        coordinates = np.asarray(point, dtype=float).reshape(-1)
        if coordinates.size != 2 or not np.all(np.isfinite(coordinates)):
            raise ValueError("точка должна содержать две конечные координаты")
        started = time.perf_counter()
        metrics = point_metrics(
            float(coordinates[0]),
            float(coordinates[1]),
            self.spec.a,
            self.spec.direction,
            self.spec.rho or DEFAULT_RHO,
        )
        optimized = (
            metrics.penalized_objective
            if self.spec.is_penalized
            else metrics.objective
        )
        self.records.append(
            {
                "run_key": self.spec.run_key,
                "phase": self.spec.phase,
                "method": self.spec.method,
                "direction": self.spec.direction,
                "a": self.spec.a,
                "rho": self.spec.rho,
                "run_id": self.spec.run_id,
                "seed": self.spec.seed,
                "eval_id": self.n_eval + 1,
                "x": metrics.x,
                "y": metrics.y,
                "f_raw": metrics.f_raw,
                "objective": optimized,
                "g1": metrics.g1,
                "g2": metrics.g2,
                "g3": metrics.g3,
                "violation": metrics.violation,
                "penalty": metrics.penalty,
                "feasible": metrics.feasible,
                "elapsed_s": time.perf_counter() - started,
            }
        )
        return metrics

    def gradient(self, point: np.ndarray) -> np.ndarray:
        """Вернуть аналитический градиент и отдельно учесть его вызов."""

        self.n_grad += 1
        coordinates = np.asarray(point, dtype=float).reshape(-1)
        if self.spec.is_penalized:
            return penalized_gradient(
                float(coordinates[0]),
                float(coordinates[1]),
                self.spec.a,
                self.spec.direction,
                self.spec.rho or DEFAULT_RHO,
            )
        return objective_sign(self.spec.direction) * objective_gradient(
            float(coordinates[0]), float(coordinates[1]), self.spec.a
        )

    def record_iteration(self, iteration: int, point: np.ndarray) -> None:
        """Сохранить callback SLSQP отдельно от истории вызовов ``f``."""

        coordinates = np.asarray(point, dtype=float).reshape(-1).copy()
        self.iteration_records.append(
            {
                "run_key": self.spec.run_key,
                "iteration": iteration,
                "eval_id_at_callback": self.n_eval,
                "x": float(coordinates[0]),
                "y": float(coordinates[1]),
            }
        )


@dataclass(frozen=True)
class OptimizerOutcome:
    """Результат работы библиотечного оптимизатора и его статус."""

    recommendation: PointMetrics | None
    optimizer_success: bool | None
    stop_reason: str
    message: str
    elapsed_s: float


def _optimizer_value(metrics: PointMetrics, spec: RunSpec) -> float:
    """Выбрать именно ту цель, которая передана конкретному оптимизатору."""

    return metrics.penalized_objective if spec.is_penalized else metrics.objective


def _run_slsqp(spec: RunSpec, budget: EvaluationBudget) -> OptimizerOutcome:
    """Запустить один вариант SLSQP с явными ограничениями или штрафом."""

    from scipy.optimize import minimize

    started = time.perf_counter()
    assert spec.start is not None

    def function(point: np.ndarray) -> float:
        return _optimizer_value(budget.evaluate(point), spec)

    def gradient(point: np.ndarray) -> np.ndarray:
        return budget.gradient(point)

    callback_counter = 0

    def callback(point: np.ndarray) -> None:
        nonlocal callback_counter
        callback_counter += 1
        budget.record_iteration(callback_counter, point)

    constraints: tuple[dict[str, Any], ...] = ()
    if spec.method == "SLSQP-C":
        constraints = (
            {
                "type": "ineq",
                "fun": lambda point: float(point[0] + point[1] - 0.5),
                "jac": lambda point: np.asarray([1.0, 1.0]),
            },
        )

    try:
        result = minimize(
            function,
            np.asarray(spec.start, dtype=float),
            jac=gradient,
            method="SLSQP",
            bounds=(X_BOUNDS, Y_BOUNDS),
            constraints=constraints,
            callback=callback,
            options={"maxiter": 10_000, "ftol": 1.0e-9},
        )
    except BudgetExceeded as error:
        return OptimizerOutcome(
            recommendation=None,
            optimizer_success=False,
            stop_reason="budget_exhausted",
            message=str(error),
            elapsed_s=time.perf_counter() - started,
        )
    except Exception as error:  # pragma: no cover - библиотечная граница
        return OptimizerOutcome(
            recommendation=None,
            optimizer_success=False,
            stop_reason="optimizer_exception",
            message=f"{type(error).__name__}: {error}",
            elapsed_s=time.perf_counter() - started,
        )

    recommendation = point_metrics(
        float(result.x[0]),
        float(result.x[1]),
        spec.a,
        spec.direction,
        spec.rho or DEFAULT_RHO,
    )
    return OptimizerOutcome(
        recommendation=recommendation,
        optimizer_success=bool(result.success),
        stop_reason="optimizer_finished" if result.success else "optimizer_failure",
        message=str(result.message),
        elapsed_s=time.perf_counter() - started,
    )


def _run_differential_evolution(
    spec: RunSpec, budget: EvaluationBudget
) -> OptimizerOutcome:
    """Запустить DE-C с явным линейным ограничением и заданными настройками."""

    from scipy.optimize import LinearConstraint, differential_evolution

    started = time.perf_counter()

    def function(point: np.ndarray) -> float:
        return _optimizer_value(budget.evaluate(point), spec)

    try:
        result = differential_evolution(
            function,
            bounds=(X_BOUNDS, Y_BOUNDS),
            constraints=(LinearConstraint(np.asarray([[1.0, 1.0]]), 0.5, np.inf),),
            seed=spec.seed,
            popsize=15,
            maxiter=10_000,
            tol=0.0,
            atol=0.0,
            polish=False,
            workers=1,
            updating="immediate",
        )
    except BudgetExceeded as error:
        return OptimizerOutcome(
            recommendation=None,
            optimizer_success=False,
            stop_reason="budget_exhausted",
            message=str(error),
            elapsed_s=time.perf_counter() - started,
        )
    except Exception as error:  # pragma: no cover - библиотечная граница
        return OptimizerOutcome(
            recommendation=None,
            optimizer_success=False,
            stop_reason="optimizer_exception",
            message=f"{type(error).__name__}: {error}",
            elapsed_s=time.perf_counter() - started,
        )

    recommendation = point_metrics(
        float(result.x[0]),
        float(result.x[1]),
        spec.a,
        spec.direction,
        spec.rho or DEFAULT_RHO,
    )
    return OptimizerOutcome(
        recommendation=recommendation,
        optimizer_success=bool(result.success),
        stop_reason="optimizer_finished" if result.success else "optimizer_failure",
        message=str(result.message),
        elapsed_s=time.perf_counter() - started,
    )


def _run_tpe(spec: RunSpec, budget: EvaluationBudget) -> OptimizerOutcome:
    """Запустить TPE-P: один trial — одна реальная оценка штрафной цели."""

    import optuna

    optuna.logging.set_verbosity(optuna.logging.CRITICAL)
    started = time.perf_counter()
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(
            seed=spec.seed,
            n_startup_trials=20,
        ),
    )

    def trial_objective(trial: optuna.Trial) -> float:
        point = np.asarray(
            [
                trial.suggest_float("x", *X_BOUNDS),
                trial.suggest_float("y", *Y_BOUNDS),
            ],
            dtype=float,
        )
        return _optimizer_value(budget.evaluate(point), spec)

    try:
        study.optimize(
            trial_objective,
            n_trials=10_000,
            n_jobs=1,
            show_progress_bar=False,
        )
    except BudgetExceeded as error:
        recommendation = None
        if study.trials and any(
            trial.state is optuna.trial.TrialState.COMPLETE for trial in study.trials
        ):
            best = study.best_params
            recommendation = point_metrics(
                float(best["x"]),
                float(best["y"]),
                spec.a,
                spec.direction,
                spec.rho or DEFAULT_RHO,
            )
        return OptimizerOutcome(
            recommendation=recommendation,
            optimizer_success=False,
            stop_reason="budget_exhausted",
            message=str(error),
            elapsed_s=time.perf_counter() - started,
        )
    except Exception as error:  # pragma: no cover - библиотечная граница
        return OptimizerOutcome(
            recommendation=None,
            optimizer_success=False,
            stop_reason="optimizer_exception",
            message=f"{type(error).__name__}: {error}",
            elapsed_s=time.perf_counter() - started,
        )

    best = study.best_params
    recommendation = point_metrics(
        float(best["x"]),
        float(best["y"]),
        spec.a,
        spec.direction,
        spec.rho or DEFAULT_RHO,
    )
    return OptimizerOutcome(
        recommendation=recommendation,
        optimizer_success=True,
        stop_reason="optimizer_finished",
        message="TPE завершил заданное число trials",
        elapsed_s=time.perf_counter() - started,
    )


def run_optimizer(spec: RunSpec) -> tuple[EvaluationBudget, OptimizerOutcome]:
    """Создать независимую историю и запустить выбранный метод."""

    if spec.method not in METHOD_NAMES:
        raise ValueError(f"неизвестный метод: {spec.method}")
    budget = EvaluationBudget(spec)
    if spec.method.startswith("SLSQP"):
        outcome = _run_slsqp(spec, budget)
    elif spec.method == "DE-C":
        outcome = _run_differential_evolution(spec, budget)
    else:
        outcome = _run_tpe(spec, budget)
    return budget, outcome


EVALUATION_FIELDS = (
    "run_key",
    "phase",
    "method",
    "direction",
    "a",
    "rho",
    "run_id",
    "seed",
    "eval_id",
    "x",
    "y",
    "f_raw",
    "objective",
    "g1",
    "g2",
    "g3",
    "violation",
    "penalty",
    "feasible",
    "elapsed_s",
)
ITERATION_FIELDS = ("run_key", "iteration", "eval_id_at_callback", "x", "y")
RUN_FIELDS = (
    "run_key",
    "phase",
    "method",
    "direction",
    "a",
    "rho",
    "run_id",
    "seed",
    "start_x",
    "start_y",
    "n_eval",
    "n_grad",
    "elapsed_s",
    "stop_reason",
    "optimizer_success",
    "message",
    "recommendation_x",
    "recommendation_y",
    "recommendation_f_raw",
    "recommendation_objective",
    "recommendation_violation",
    "recommendation_penalty",
    "recommendation_feasible",
    "best_x",
    "best_y",
    "best_f_raw",
    "best_objective",
    "best_violation",
    "best_penalty",
    "best_eval_id",
)


def build_experiment_specs() -> list[RunSpec]:
    """Сформировать ровно 68 независимых запусков из протокола задания."""

    specs: list[RunSpec] = []
    for phase, a, rho_by_method, run_ids in (
        ("main", MAIN_A, DEFAULT_RHO, range(1, 6)),
        ("control", CONTROL_A, DEFAULT_RHO, (1,)),
    ):
        for direction in ("min", "max"):
            for method in METHOD_NAMES:
                for run_id in run_ids:
                    specs.append(
                        RunSpec(
                            phase=phase,
                            method=method,
                            direction=direction,
                            a=a,
                            rho=rho_by_method if method.endswith("-P") else None,
                            run_id=run_id,
                            seed=(RUN_SEEDS[run_id - 1] if method in {"DE-C", "TPE-P"} else None),
                            start=(RUN_STARTS[run_id - 1] if method.startswith("SLSQP") else None),
                        )
                    )

    for rho in (1.0, 10.0):
        for direction in ("min", "max"):
            for run_id in range(1, 6):
                specs.append(
                    RunSpec(
                        phase="penalty",
                        method="SLSQP-P",
                        direction=direction,
                        a=MAIN_A,
                        rho=rho,
                        run_id=run_id,
                        seed=None,
                        start=RUN_STARTS[run_id - 1],
                    )
                )
    return specs


def _package_version(distribution: str) -> str:
    """Получить установленную версию без обращения к сети."""

    try:
        return version(distribution)
    except PackageNotFoundError:
        return "не установлен"


def experiment_config() -> dict[str, Any]:
    """Сформировать самодостаточную конфигурацию воспроизводимого опыта."""

    return {
        "task": {
            "function": "x^2+y^2+a*(2-cos(4*x)-cos(4*y))",
            "main_a": MAIN_A,
            "control_a": CONTROL_A,
            "bounds": {"x": X_BOUNDS, "y": Y_BOUNDS},
            "constraints": ["x<=2", "y<=3", "x+y>=0.5"],
        },
        "contract": {
            "feasibility_tolerance": FEASIBILITY_TOLERANCE,
            "rho_values": RHO_VALUES,
            "main_rho": DEFAULT_RHO,
            "budget_f_evaluations": EVALUATION_BUDGET,
            "parallelism": 1,
            "objective_cache": False,
        },
        "methods": {
            "SLSQP-C": {
                "library": "scipy.optimize.minimize",
                "method": "SLSQP",
                "constraints": "Bounds + x+y>=0.5",
                "maxiter": 10_000,
                "ftol": 1.0e-9,
            },
            "DE-C": {
                "library": "scipy.optimize.differential_evolution",
                "constraints": "Bounds + LinearConstraint",
                "popsize": 15,
                "maxiter": 10_000,
                "tol": 0.0,
                "atol": 0.0,
                "polish": False,
                "workers": 1,
                "updating": "immediate",
            },
            "SLSQP-P": {
                "library": "scipy.optimize.minimize",
                "method": "SLSQP",
                "constraints": "Bounds only; x+y handled by P",
                "maxiter": 10_000,
                "ftol": 1.0e-9,
            },
            "TPE-P": {
                "library": "optuna.TPESampler",
                "suggest": "uniform continuous x,y in Bounds",
                "n_startup_trials": 20,
                "n_jobs": 1,
                "pruning": False,
            },
        },
        "run_matrix": {
            "main": "4 methods x 2 directions x 5 run_id",
            "penalty": "SLSQP-P rho=1,10 x 2 directions x 5 run_id",
            "control": "4 methods x 2 directions x run_id=1",
            "expected_independent_runs": 68,
            "seeds": RUN_SEEDS,
            "starts": RUN_STARTS,
        },
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "numpy": _package_version("numpy"),
            "scipy": _package_version("scipy"),
            "optuna": _package_version("optuna"),
            "matplotlib": _package_version("matplotlib"),
        },
    }


def _write_csv(path: Path, rows: Iterable[dict[str, Any]], fields: Iterable[str]) -> None:
    """Записать CSV без округления и без подстановки фиктивных значений."""

    path.parent.mkdir(parents=True, exist_ok=True)
    field_names = tuple(fields)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=field_names, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({field: ("" if row.get(field) is None else row.get(field)) for field in field_names})


def _metric_row(prefix: str, metrics: PointMetrics | None) -> dict[str, Any]:
    """Развернуть рекомендацию или лучшую точку в поля ``runs.csv``."""

    if metrics is None:
        return {
            f"{prefix}_x": None,
            f"{prefix}_y": None,
            f"{prefix}_f_raw": None,
            f"{prefix}_objective": None,
            f"{prefix}_violation": None,
            f"{prefix}_penalty": None,
            f"{prefix}_feasible": None,
        }
    return {
        f"{prefix}_x": metrics.x,
        f"{prefix}_y": metrics.y,
        f"{prefix}_f_raw": metrics.f_raw,
        f"{prefix}_objective": metrics.objective,
        f"{prefix}_violation": metrics.violation,
        f"{prefix}_penalty": metrics.penalty,
        f"{prefix}_feasible": metrics.feasible,
    }


def _run_row(
    spec: RunSpec,
    budget: EvaluationBudget,
    outcome: OptimizerOutcome,
) -> dict[str, Any]:
    """Собрать агрегированную запись ``runs.csv``."""

    best_record = best_feasible_record(budget.records or [], spec.direction)
    best_metrics = (
        point_metrics(
            float(best_record["x"]),
            float(best_record["y"]),
            spec.a,
            spec.direction,
            spec.rho or DEFAULT_RHO,
        )
        if best_record is not None
        else None
    )
    row: dict[str, Any] = {
        "run_key": spec.run_key,
        "phase": spec.phase,
        "method": spec.method,
        "direction": spec.direction,
        "a": spec.a,
        "rho": spec.rho,
        "run_id": spec.run_id,
        "seed": spec.seed,
        "start_x": spec.start[0] if spec.start is not None else None,
        "start_y": spec.start[1] if spec.start is not None else None,
        "n_eval": budget.n_eval,
        "n_grad": budget.n_grad,
        "elapsed_s": outcome.elapsed_s,
        "stop_reason": outcome.stop_reason,
        "optimizer_success": outcome.optimizer_success,
        "message": outcome.message,
        "best_eval_id": best_record["eval_id"] if best_record is not None else None,
    }
    row.update(_metric_row("recommendation", outcome.recommendation))
    row.update(_metric_row("best", best_metrics))
    return row


def reset_result_files() -> None:
    """Очистить только файлы, создаваемые ЛР2, перед новым запуском."""

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    for filename in (
        "config.json",
        "evaluations.csv",
        "runs.csv",
        "iterations.csv",
        "summary.csv",
    ):
        path = RESULTS_DIR / filename
        if path.exists():
            path.unlink()


def run_all_experiments() -> dict[str, Any]:
    """Выполнить обязательные 68 запусков и сохранить исходные журналы."""

    reset_result_files()
    specs = build_experiment_specs()
    if len(specs) != 68:
        raise AssertionError(f"ожидалось 68 запусков, сформировано {len(specs)}")

    all_evaluations: list[dict[str, Any]] = []
    all_iterations: list[dict[str, Any]] = []
    all_runs: list[dict[str, Any]] = []
    started = time.perf_counter()
    for index, spec in enumerate(specs, start=1):
        budget, outcome = run_optimizer(spec)
        all_evaluations.extend(budget.records or [])
        all_iterations.extend(budget.iteration_records or [])
        all_runs.append(_run_row(spec, budget, outcome))
        print(
            f"[{index:02d}/{len(specs)}] {spec.run_key}: "
            f"n_eval={budget.n_eval}, stop={outcome.stop_reason}"
        )

    _write_csv(RESULTS_DIR / "evaluations.csv", all_evaluations, EVALUATION_FIELDS)
    _write_csv(RESULTS_DIR / "runs.csv", all_runs, RUN_FIELDS)
    _write_csv(RESULTS_DIR / "iterations.csv", all_iterations, ITERATION_FIELDS)
    config = experiment_config()
    config["execution"] = {
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_elapsed_s": time.perf_counter() - started,
        "evaluations_rows": len(all_evaluations),
        "iterations_rows": len(all_iterations),
        "runs_rows": len(all_runs),
    }
    with (RESULTS_DIR / "config.json").open("w", encoding="utf-8") as stream:
        json.dump(config, stream, ensure_ascii=False, indent=2)
        stream.write("\n")
    return config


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


def objective_sign(direction: str) -> float:
    """Вернуть знак минимизируемой цели для направления поиска."""

    if direction not in {"min", "max"}:
        raise ValueError("direction must be 'min' or 'max'")
    return 1.0 if direction == "min" else -1.0


def penalized_gradient(
    x: float,
    y: float,
    a: float,
    direction: str,
    rho: float = DEFAULT_RHO,
) -> np.ndarray:
    """Аналитический градиент штрафной цели без вычисления ``f``."""

    gradient = objective_sign(direction) * objective_gradient(x, y, a)
    residuals = constraint_residuals(x, y)
    residual_gradients = np.asarray(
        [[1.0 / 4.5, 0.0], [0.0, 1.0 / 4.5], [-1.0 / 9.0, -1.0 / 9.0]],
        dtype=float,
    )
    active_residuals = np.maximum(0.0, residuals)
    return gradient + rho * np.sum(
        (2.0 * active_residuals)[:, None] * residual_gradients, axis=0
    )


def point_metrics(
    x: float,
    y: float,
    a: float,
    direction: str,
    rho: float = DEFAULT_RHO,
) -> PointMetrics:
    """Вычислить все показатели точки без добавления её в историю запуска."""

    residuals = constraint_residuals(x, y)
    f_raw = float(objective_function(x, y, a))
    signed = objective_sign(direction) * f_raw
    point_penalty = float(np.square(np.maximum(0.0, residuals)).sum())
    point_violation = float(max(0.0, *residuals))
    return PointMetrics(
        x=float(x),
        y=float(y),
        f_raw=f_raw,
        objective=signed,
        g1=float(residuals[0]),
        g2=float(residuals[1]),
        g3=float(residuals[2]),
        violation=point_violation,
        penalty=point_penalty,
        feasible=point_violation <= FEASIBILITY_TOLERANCE,
        penalized_objective=signed + rho * point_penalty,
    )


def best_feasible_record(
    records: Iterable[dict[str, Any]], direction: str
) -> dict[str, Any] | None:
    """Выбрать лучшую допустимую точку только из реальной истории ``f``."""

    feasible_records = [record for record in records if bool(record["feasible"])]
    if not feasible_records:
        return None
    key = lambda record: float(record["f_raw"])
    return (min if direction == "min" else max)(feasible_records, key=key)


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
    metrics = point_metrics(0.25, 0.25, MAIN_A, "min")
    assert metrics.feasible and np.isclose(metrics.penalty, 0.0)
    violated = point_metrics(0.0, 0.0, MAIN_A, "min")
    assert not violated.feasible and violated.penalty > 0.0
    np.testing.assert_allclose(
        penalized_gradient(0.3, 0.4, MAIN_A, "min", DEFAULT_RHO),
        objective_gradient(0.3, 0.4, MAIN_A),
    )

    synthetic_spec = RunSpec("check", "SLSQP-C", "min", MAIN_A, None, 1, None, None)
    synthetic_budget = EvaluationBudget(synthetic_spec, cap=3)
    for point in ((0.25, 0.25), (0.5, 0.5), (1.0, 1.0)):
        synthetic_budget.evaluate(point)
    try:
        synthetic_budget.evaluate((1.5, 1.5))
    except BudgetExceeded:
        pass
    else:  # pragma: no cover - защита от регрессии счётчика
        raise AssertionError("синтетический бюджет не остановил четвёртую оценку")
    assert synthetic_budget.n_eval == 3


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
        choices=("check", "run"),
        nargs="?",
        default="check",
        help="команда лабораторной работы",
    )
    args = parser.parse_args()
    if args.command == "check":
        check_analytical()
        preliminary_map = build_preliminary_map()
        print_analytical_summary()
        print(f"Предварительная карта сохранена: {preliminary_map}")
    elif args.command == "run":
        run_all_experiments()


if __name__ == "__main__":
    main()
