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
import textwrap
from dataclasses import dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Iterable

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, findfont


ROOT_DIR = Path(__file__).resolve().parent
# В исходном курсовом проекте рядом с кодом лежит каталог источников Lab_2.
# В переносимом архиве этот каталог не нужен: результаты находятся в корне.
LAB2_DIR = ROOT_DIR / "Lab_2" if (ROOT_DIR / "Lab_2").is_dir() else ROOT_DIR
RESULTS_DIR = LAB2_DIR / "results"
FIGURES_DIR = LAB2_DIR / "figures"
PDF_PATH = LAB2_DIR / "report.pdf"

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
                "signed_objective": metrics.objective,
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
    recommendation_source: str = "none"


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
            recommendation=_recommendation_from_history(budget, spec),
            optimizer_success=False,
            stop_reason="budget_exhausted",
            message=str(error),
            elapsed_s=time.perf_counter() - started,
            recommendation_source="best_observed_history",
        )
    except Exception as error:  # pragma: no cover - библиотечная граница
        return OptimizerOutcome(
            recommendation=None,
            optimizer_success=False,
            stop_reason="optimizer_exception",
            message=f"{type(error).__name__}: {error}",
            elapsed_s=time.perf_counter() - started,
        )

    recommendation_record = _history_record_for_point(budget.records or [], result.x)
    source = "optimizer_result_history"
    if recommendation_record is None:
        recommendation = _recommendation_from_history(budget, spec)
        source = "best_observed_history"
    else:
        recommendation = metrics_from_record(recommendation_record, spec)
    return OptimizerOutcome(
        recommendation=recommendation,
        optimizer_success=bool(result.success),
        stop_reason="optimizer_finished" if result.success else "optimizer_failure",
        message=str(result.message),
        elapsed_s=time.perf_counter() - started,
        recommendation_source=source,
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
            recommendation=_recommendation_from_history(budget, spec),
            optimizer_success=False,
            stop_reason="budget_exhausted",
            message=str(error),
            elapsed_s=time.perf_counter() - started,
            recommendation_source="best_observed_history",
        )
    except Exception as error:  # pragma: no cover - библиотечная граница
        return OptimizerOutcome(
            recommendation=None,
            optimizer_success=False,
            stop_reason="optimizer_exception",
            message=f"{type(error).__name__}: {error}",
            elapsed_s=time.perf_counter() - started,
        )

    recommendation_record = _history_record_for_point(budget.records or [], result.x)
    source = "optimizer_result_history"
    if recommendation_record is None:
        recommendation = _recommendation_from_history(budget, spec)
        source = "best_observed_history"
    else:
        recommendation = metrics_from_record(recommendation_record, spec)
    return OptimizerOutcome(
        recommendation=recommendation,
        optimizer_success=bool(result.success),
        stop_reason="optimizer_finished" if result.success else "optimizer_failure",
        message=str(result.message),
        elapsed_s=time.perf_counter() - started,
        recommendation_source=source,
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
        source = "none"
        if study.trials and any(
            trial.state is optuna.trial.TrialState.COMPLETE for trial in study.trials
        ):
            best = study.best_params
            recommendation_record = _history_record_for_point(
                budget.records or [], (best["x"], best["y"])
            )
            if recommendation_record is not None:
                recommendation = metrics_from_record(recommendation_record, spec)
                source = "best_trial_history"
        if recommendation is None:
            recommendation = _recommendation_from_history(budget, spec)
            source = "best_observed_history"
        return OptimizerOutcome(
            recommendation=recommendation,
            optimizer_success=False,
            stop_reason="budget_exhausted",
            message=str(error),
            elapsed_s=time.perf_counter() - started,
            recommendation_source=source,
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
    recommendation_record = _history_record_for_point(
        budget.records or [], (best["x"], best["y"])
    )
    source = "best_trial_history"
    if recommendation_record is None:
        recommendation = _recommendation_from_history(budget, spec)
        source = "best_observed_history"
    else:
        recommendation = metrics_from_record(recommendation_record, spec)
    return OptimizerOutcome(
        recommendation=recommendation,
        optimizer_success=True,
        stop_reason="optimizer_finished",
        message="TPE завершил заданное число trials",
        elapsed_s=time.perf_counter() - started,
        recommendation_source=source,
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
    "signed_objective",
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
    "recommendation_source",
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
    best_metrics = metrics_from_record(best_record, spec) if best_record is not None else None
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
        "recommendation_source": outcome.recommendation_source,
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


def _read_csv(path: Path) -> list[dict[str, str]]:
    """Прочитать сохранённый CSV без запуска вычислительного эксперимента."""

    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def _as_float(value: str | None) -> float | None:
    return None if value in {None, ""} else float(value)


def _as_bool(value: str | None) -> bool:
    return str(value).lower() == "true"


def load_saved_results() -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
    """Загрузить evaluations, runs и iteration trace из результатов на диске."""

    paths = (
        RESULTS_DIR / "evaluations.csv",
        RESULTS_DIR / "runs.csv",
        RESULTS_DIR / "iterations.csv",
    )
    missing = [str(path) for path in paths if not path.exists()]
    if missing:
        raise FileNotFoundError(f"отсутствуют результаты для report: {', '.join(missing)}")
    return tuple(_read_csv(path) for path in paths)  # type: ignore[return-value]


def _grid_values(a: float, nodes: int = 250) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    x_values = np.linspace(*X_BOUNDS, nodes)
    y_values = np.linspace(*Y_BOUNDS, nodes)
    x_grid, y_grid = np.meshgrid(x_values, y_values)
    values = np.asarray(objective_function(x_grid, y_grid, a), dtype=float)
    mask = _domain_mask(x_values, y_values)
    return x_grid, y_grid, np.ma.masked_where(~mask, values), mask


def _plot_domain_boundary(axis: Any) -> None:
    vertices = (*domain_vertices(), domain_vertices()[0])
    axis.plot(
        [vertex[0] for vertex in vertices],
        [vertex[1] for vertex in vertices],
        color="black",
        linestyle="--",
        linewidth=1.1,
        label="граница области",
    )
    axis.set_xlim(X_BOUNDS)
    axis.set_ylim(Y_BOUNDS)
    axis.set_xlabel("x (безразмерная величина)")
    axis.set_ylabel("y (безразмерная величина)")


def _save_figure(figure: Any, filename: str) -> Path:
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    output_path = FIGURES_DIR / filename
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def _figure_domain_and_control() -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    control = analytical_control_points()
    for axis, a, title in zip(axes, (CONTROL_A, MAIN_A), ("Контроль a=0", "Основной случай a=1")):
        x_grid, y_grid, values, _ = _grid_values(a)
        contour = axis.contourf(x_grid, y_grid, values, levels=28, cmap="viridis")
        _plot_domain_boundary(axis)
        if a == CONTROL_A:
            axis.scatter(
                [control["min"].x, control["max"].x],
                [control["min"].y, control["max"].y],
                marker="*",
                s=90,
                color="white",
                edgecolor="black",
                label="аналитические точки a=0",
            )
        axis.set_title(title)
        axis.legend(loc="best", fontsize=8)
        figure.colorbar(contour, ax=axis, label="$f_a$")
    return _save_figure(figure, "figure_01_domain_and_control.png")


def _figure_main_map(runs: list[dict[str, str]]) -> Path:
    figure, axis = plt.subplots(figsize=(8.0, 6.0))
    x_grid, y_grid, values, _ = _grid_values(MAIN_A)
    contour = axis.contourf(x_grid, y_grid, values, levels=30, cmap="viridis")
    _plot_domain_boundary(axis)
    markers = {"SLSQP-C": "o", "DE-C": "s", "SLSQP-P": "^", "TPE-P": "D"}
    styles = {"min": "-", "max": "--"}
    for method, marker in markers.items():
        for direction in ("min", "max"):
            selected = [
                row
                for row in runs
                if row["phase"] == "main"
                and row["method"] == method
                and row["direction"] == direction
                and row["best_x"] != ""
            ]
            if not selected:
                continue
            axis.scatter(
                [float(row["best_x"]) for row in selected],
                [float(row["best_y"]) for row in selected],
                marker=marker,
                facecolors="none" if direction == "max" else "white",
                edgecolors="black",
                s=55,
                label=f"{method}, {direction}",
            )
    axis.set_title("Результаты основного опыта на карте $f_1$")
    axis.legend(fontsize=7, ncol=2)
    figure.colorbar(contour, ax=axis, label="$f_1$")
    return _save_figure(figure, "figure_02_main_results_map.png")


def _figure_slsqp_traces(
    evaluations: list[dict[str, str]], iterations: list[dict[str, str]]
) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    keys = (
        "main_min_SLSQP-C_a1_rhonone_run1",
        "main_min_SLSQP-P_a1_rho100_run1",
    )
    for key, axis in zip(keys, axes):
        eval_rows = [row for row in evaluations if row["run_key"] == key]
        iteration_rows = [row for row in iterations if row["run_key"] == key]
        axis.plot(
            [float(row["x"]) for row in eval_rows],
            [float(row["y"]) for row in eval_rows],
            color="0.65",
            linestyle=":",
            marker=".",
            label="все вызовы f",
        )
        if iteration_rows:
            axis.plot(
                [float(row["x"]) for row in iteration_rows],
                [float(row["y"]) for row in iteration_rows],
                color="black",
                linestyle="--",
                marker="o",
                label="callback-итерации SLSQP",
            )
        _plot_domain_boundary(axis)
        axis.set_title(key.replace("_", " "))
        axis.legend(fontsize=8)
    return _save_figure(figure, "figure_03_evaluation_iteration_trace.png")


def _best_curve(rows: list[dict[str, str]], direction: str) -> tuple[list[int], list[float | None]]:
    ordered = sorted(rows, key=lambda row: int(row["eval_id"]))
    best: float | None = None
    evaluations: list[int] = []
    values: list[float | None] = []
    for row in ordered:
        evaluations.append(int(row["eval_id"]))
        if _as_bool(row["feasible"]):
            current = float(row["f_raw"])
            if best is None or (current < best if direction == "min" else current > best):
                best = current
        values.append(best)
    return evaluations, values


def _figure_convergence(evaluations: list[dict[str, str]], direction: str) -> Path:
    figure, axis = plt.subplots(figsize=(9.0, 5.5))
    line_styles = {"SLSQP-C": "-", "DE-C": "--", "SLSQP-P": "-.", "TPE-P": ":"}
    for method in METHOD_NAMES:
        rows_for_method = [
            row
            for row in evaluations
            if row["phase"] == "main" and row["direction"] == direction and row["method"] == method
        ]
        run_keys = sorted({row["run_key"] for row in rows_for_method})
        for run_index, run_key in enumerate(run_keys, start=1):
            x_values, y_values = _best_curve(
                [row for row in rows_for_method if row["run_key"] == run_key], direction
            )
            numeric_x = [x for x, y in zip(x_values, y_values) if y is not None]
            numeric_y = [y for y in y_values if y is not None]
            if numeric_x:
                axis.plot(
                    numeric_x,
                    numeric_y,
                    linestyle=line_styles[method],
                    color=f"C{list(METHOD_NAMES).index(method)}",
                    alpha=0.45,
                    label=method if run_index == 1 else None,
                )
    axis.set_xlabel("Номер фактического вызова f")
    axis.set_ylabel("Лучшее допустимое исходное f")
    axis.set_title(f"Сходимость допустимого результата: {direction}")
    axis.legend()
    axis.grid(True, linestyle=":", linewidth=0.5)
    return _save_figure(figure, f"figure_04_convergence_{direction}.png")


def _figure_variability(runs: list[dict[str, str]]) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    for axis, direction in zip(axes, ("min", "max")):
        data: list[list[float]] = []
        labels: list[str] = []
        for method in METHOD_NAMES:
            values = [
                float(row["best_f_raw"])
                for row in runs
                if row["phase"] == "main"
                and row["direction"] == direction
                and row["method"] == method
                and row["best_f_raw"] != ""
            ]
            data.append(values)
            labels.append(method)
        axis.boxplot(data, tick_labels=labels, patch_artist=False)
        axis.set_title(f"Разброс пяти запусков: {direction}")
        axis.set_ylabel("Исходное f лучшей допустимой точки")
        axis.tick_params(axis="x", rotation=25)
        axis.grid(True, axis="y", linestyle=":", linewidth=0.5)
    return _save_figure(figure, "figure_05_run_variability.png")


def _figure_rho(runs: list[dict[str, str]]) -> Path:
    figure, axes = plt.subplots(2, 2, figsize=(11.0, 8.0))
    for row_index, direction in enumerate(("min", "max")):
        selected = [
            row
            for row in runs
            if row["method"] == "SLSQP-P"
            and row["direction"] == direction
            and row["a"] == "1.0"
        ]
        for rho in (1.0, 10.0, 100.0):
            rho_rows = [
                row
                for row in selected
                if float(row["rho"]) == rho
                or (rho == 100.0 and row["phase"] == "main" and float(row["rho"]) == rho)
            ]
            if not rho_rows:
                continue
            x_values = [rho] * len(rho_rows)
            axes[row_index, 0].scatter(
                x_values,
                [float(row["recommendation_f_raw"]) for row in rho_rows],
                marker="o",
                facecolors="none" if rho != 100.0 else "black",
                edgecolors="black",
                label=f"rho={rho:g}",
            )
            axes[row_index, 1].scatter(
                x_values,
                [float(row["recommendation_violation"]) for row in rho_rows],
                marker="o",
                facecolors="none" if rho != 100.0 else "black",
                edgecolors="black",
                label=f"rho={rho:g}",
            )
        axes[row_index, 0].set_title(f"{direction}: рекомендация, исходное f")
        axes[row_index, 1].set_title(f"{direction}: рекомендация, нарушение v")
        for axis in axes[row_index]:
            axis.set_xscale("log")
            axis.set_xlabel("rho")
            axis.grid(True, linestyle=":", linewidth=0.5)
            axis.legend(fontsize=8)
    axes[0, 0].set_ylabel("f")
    axes[1, 0].set_ylabel("f")
    axes[0, 1].set_ylabel("v")
    axes[1, 1].set_ylabel("v")
    return _save_figure(figure, "figure_06_penalty_sensitivity.png")


def _figure_summary(runs: list[dict[str, str]]) -> Path:
    figure, axes = plt.subplots(1, 2, figsize=(12.0, 5.0))
    x_positions = np.arange(len(METHOD_NAMES))
    width = 0.36
    for index, direction in enumerate(("min", "max")):
        fractions = []
        costs = []
        for method in METHOD_NAMES:
            selected = [
                row
                for row in runs
                if row["phase"] == "main" and row["direction"] == direction and row["method"] == method
            ]
            fractions.append(
                sum(row["best_f_raw"] != "" for row in selected) / len(selected)
                if selected
                else 0.0
            )
            costs.append(np.mean([int(row["n_eval"]) for row in selected]) if selected else 0.0)
        axes[0].bar(x_positions + (index - 0.5) * width, fractions, width, label=direction)
        axes[1].bar(x_positions + (index - 0.5) * width, costs, width, label=direction)
    axes[0].set_title("Доля запусков с допустимой точкой")
    axes[0].set_ylabel("Доля")
    axes[1].set_title("Средняя фактическая стоимость")
    axes[1].set_ylabel("Среднее число вызовов f")
    for axis in axes:
        axis.set_xticks(x_positions, METHOD_NAMES, rotation=25)
        axis.legend()
        axis.grid(True, axis="y", linestyle=":", linewidth=0.5)
    return _save_figure(figure, "figure_07_summary.png")


def build_summary(runs: list[dict[str, str]]) -> list[dict[str, Any]]:
    """Сформировать сводную таблицу из ``runs.csv`` без новых оценок f."""

    groups: dict[tuple[str, str, str, str], list[dict[str, str]]] = {}
    for row in runs:
        key = (row["phase"], row["method"], row["direction"], row["rho"])
        groups.setdefault(key, []).append(row)
    summary: list[dict[str, Any]] = []
    for (phase, method, direction, rho), rows in sorted(groups.items()):
        values = [float(row["best_f_raw"]) for row in rows if row["best_f_raw"] != ""]
        summary.append(
            {
                "phase": phase,
                "method": method,
                "direction": direction,
                "rho": rho,
                "run_count": len(rows),
                "feasible_count": len(values),
                "feasible_fraction": len(values) / len(rows),
                "mean_n_eval": float(np.mean([int(row["n_eval"]) for row in rows])),
                "mean_best_f_raw": float(np.mean(values)) if values else None,
                "best_best_f_raw": (
                    (min(values) if direction == "min" else max(values)) if values else None
                ),
            }
        )
    return summary


def report_from_saved_results() -> list[Path]:
    """Пересоздать сводку и семь рисунков только по сохранённым данным."""

    evaluations, runs, iterations = load_saved_results()
    summary = build_summary(runs)
    _write_csv(
        RESULTS_DIR / "summary.csv",
        summary,
        (
            "phase",
            "method",
            "direction",
            "rho",
            "run_count",
            "feasible_count",
            "feasible_fraction",
            "mean_n_eval",
            "mean_best_f_raw",
            "best_best_f_raw",
        ),
    )
    generated = [
        _figure_domain_and_control(),
        _figure_main_map(runs),
        _figure_slsqp_traces(evaluations, iterations),
        _figure_convergence(evaluations, "min"),
        _figure_convergence(evaluations, "max"),
        _figure_variability(runs),
        _figure_rho(runs),
        _figure_summary(runs),
    ]
    print(f"Сводка сохранена: {RESULTS_DIR / 'summary.csv'}")
    for path in generated:
        print(f"Рисунок пересоздан: {path}")
    pdf_path = build_pdf_from_saved_results(summary, generated)
    print(f"PDF пересоздан: {pdf_path}")
    return generated


def _pdf_text_page(
    pdf: PdfPages,
    title: str,
    paragraphs: Iterable[str],
    page_number: int,
    *,
    show_page_number: bool = True,
) -> None:
    """Добавить текстовую страницу PDF fallback-сборки."""

    figure = plt.figure(figsize=(8.27, 11.69))
    try:
        findfont("Times New Roman", fallback_to_default=False)
        font_name = "Times New Roman"
    except (ValueError, RuntimeError):
        font_name = "DejaVu Sans"
    title_font = FontProperties(family=font_name, size=16, weight="bold")
    body_font = FontProperties(family=font_name, size=14)
    figure.text(0.5, 0.94, title, ha="center", va="top", fontproperties=title_font)
    y_position = 0.88
    for paragraph in paragraphs:
        for line in textwrap.wrap(paragraph, width=72) or [""]:
            if y_position < 0.09:
                break
            figure.text(0.10, y_position, line, ha="left", va="top", fontproperties=body_font)
            y_position -= 0.034
        y_position -= 0.015
    if show_page_number:
        figure.text(0.5, 0.045, str(page_number), ha="center", va="center", fontproperties=body_font)
    pdf.savefig(figure)
    plt.close(figure)


def _pdf_figure_page(pdf: PdfPages, path: Path, title: str, page_number: int) -> None:
    """Добавить страницу PDF с одним созданным рисунком."""

    figure = plt.figure(figsize=(8.27, 11.69))
    axis = figure.add_axes((0.07, 0.12, 0.86, 0.78))
    axis.imshow(plt.imread(path))
    axis.axis("off")
    figure.text(0.5, 0.95, title, ha="center", va="top", fontsize=14, weight="bold")
    figure.text(0.5, 0.045, str(page_number), ha="center", va="center", fontsize=11)
    pdf.savefig(figure)
    plt.close(figure)


def build_pdf_from_saved_results(
    summary: list[dict[str, Any]], generated: list[Path]
) -> Path:
    """Собрать переносимый PDF из сохранённого отчётного текста и рисунков.

    В окружении проекта нет Pandoc/XeLaTeX, поэтому используется локальный
    Matplotlib PDF backend. Markdown остаётся нормативным исходником отчёта;
    этот fallback не выполняет новый поиск и не обращается к сети.
    """

    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(PDF_PATH) as pdf:
        _pdf_text_page(
            pdf,
            "ЛАБОРАТОРНАЯ РАБОТА № 2",
            [
                "Методы оптимизации: SciPy, Optuna и проверяемое использование LLM",
                "Студент: Барышев Савва; группа СМ6-72",
                "Преподаватель: Товарнов М. С.",
                "Москва, 2026",
            ],
            1,
            show_page_number=False,
        )
        _pdf_text_page(
            pdf,
            "1. Постановка и аналитический контроль",
            [
                "f_a(x,y)=x²+y²+a(2−cos(4x)−cos(4y)); основной случай a=1, контроль a=0.",
                "Область: x≤2, y≤3, x+y≥0,5. Вершины: (−2,5;3), (2;3), (2;−1,5).",
                "Область замкнута и ограничена, функция непрерывна, поэтому экстремумы существуют.",
                "Для a=0: аналитический минимум (0,25;0,25), f=0,125; максимум (−2,5;3), f=15,25.",
                "Градиент: (2x+4a sin(4x), 2y+4a sin(4y)). Численная проверка выполнена командой check.",
            ],
            2,
        )
        _pdf_figure_page(pdf, generated[0], "Рисунок 1 — Область и контрольные функции", 3)
        _pdf_text_page(
            pdf,
            "2. Контракт и эксперимент",
            [
                "g1=(x−2)/4,5; g2=(y−3)/4,5; g3=(0,5−x−y)/9.",
                "v=max(0,g1,g2,g3)≤10⁻⁶; P=sum(max(0,gi)²); F_s=s·f+rho·P.",
                "Использованы SLSQP-C, DE-C, SLSQP-P и TPE-P. Бюджет каждого запуска B=600 фактических вызовов f.",
                "Выполнено 68 независимых запусков: 40 основных, 20 с исследованием rho и 8 контрольных.",
                "Рекомендация оптимизатора и лучшая допустимая точка по всей истории сохраняются отдельно.",
            ],
            4,
        )
        _pdf_figure_page(pdf, generated[1], "Рисунок 2 — Результаты основного опыта", 5)
        _pdf_figure_page(pdf, generated[2], "Рисунок 3 — История вычислений и итераций", 6)
        _pdf_figure_page(pdf, generated[3], "Рисунок 4 — Сходимость минимума", 7)
        _pdf_figure_page(pdf, generated[4], "Рисунок 5 — Сходимость максимума", 8)
        _pdf_figure_page(pdf, generated[5], "Рисунок 6 — Разброс запусков", 9)
        _pdf_figure_page(pdf, generated[6], "Рисунок 7 — Чувствительность к штрафу", 10)
        _pdf_figure_page(pdf, generated[7], "Рисунок 8 — Сводка методов", 11)
        main_rows = [
            row for row in summary if row["phase"] == "main" and row["rho"] in {None, "", 100.0, "100.0"}
        ]
        summary_lines = [
            f"{row['direction']} {row['method']}: допустимые {row['feasible_count']}/{row['run_count']}, "
            f"среднее n_eval={row['mean_n_eval']:.1f}, среднее best f={row['mean_best_f_raw']:.6f}"
            for row in main_rows
        ]
        _pdf_text_page(
            pdf,
            "ЗАКЛЮЧЕНИЕ И ПРОВЕРЯЕМОЕ ИСПОЛЬЗОВАНИЕ LLM",
            [
                *summary_lines,
                "Конечный штраф и success=True не доказывают допустимость или глобальность.",
                "LLM использовалась для обсуждения аналитического контроля и дизайна budget guard; оба предложения проверены check и CSV-журналами.",
                "Полный Markdown-исходник и фактический Lab2.py входят в комплект проекта.",
            ],
            12,
        )
    return PDF_PATH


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


def _history_record_for_point(
    records: Iterable[dict[str, Any]], point: Iterable[float], tolerance: float = 1.0e-12
) -> dict[str, Any] | None:
    """Найти уже записанную оценку, не вызывая исходную функцию повторно."""

    coordinates = np.asarray(tuple(point), dtype=float)
    for record in reversed(list(records)):
        recorded = np.asarray([float(record["x"]), float(record["y"])])
        if np.allclose(recorded, coordinates, rtol=0.0, atol=tolerance):
            return record
    return None


def metrics_from_record(record: dict[str, Any], spec: RunSpec) -> PointMetrics:
    """Восстановить метрики из журнала без нового вычисления ``f``.

    Поле ``f_raw`` и все ограничения берутся из существующей записи
    ``EvaluationBudget``. Это диагностическая финализация рекомендации, а не
    дополнительная оценка и не часть бюджета поиска.
    """

    feasible_value = record["feasible"]
    feasible = (
        feasible_value
        if isinstance(feasible_value, bool)
        else str(feasible_value).lower() == "true"
    )
    signed = record.get("signed_objective")
    signed_value = (
        float(signed)
        if signed not in {None, ""}
        else objective_sign(spec.direction) * float(record["f_raw"])
    )
    return PointMetrics(
        x=float(record["x"]),
        y=float(record["y"]),
        f_raw=float(record["f_raw"]),
        objective=signed_value,
        g1=float(record["g1"]),
        g2=float(record["g2"]),
        g3=float(record["g3"]),
        violation=float(record["violation"]),
        penalty=float(record["penalty"]),
        feasible=feasible,
        penalized_objective=float(record["objective"]),
    )


def _recommendation_from_history(
    budget: EvaluationBudget, spec: RunSpec
) -> PointMetrics | None:
    """Взять лучший завершённый incumbent из истории без нового вызова ``f``."""

    records = budget.records or []
    if not records:
        return None
    record = min(records, key=lambda item: float(item["objective"]))
    return metrics_from_record(record, spec)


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
        choices=("check", "run", "report"),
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
    elif args.command == "report":
        report_from_saved_results()


if __name__ == "__main__":
    main()
