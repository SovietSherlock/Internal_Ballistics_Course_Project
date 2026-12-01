"""Обратная оптимизация по критерию температурной независимости.

Модуль намеренно отделён от ``inverse_optimizer.py``. Обычная обратная задача
минимизирует ``W_pm``, а этот запуск минимизирует максимальное относительное
отклонение требуемой длины ствола от режима ``+20 °C``:

``Z_B5 = J_T_length * W_pm_max``, где
``J_T_length = max_T |(l_m(T) - l_m(+20)) / l_m(+20)|`` и
``W_pm_max = max_T (W_0 + S * l_m(T))``.

Для каждой точки выполняются независимые прямые расчёты при −50, +20 и +50 °C.
Имя модуля и каталога ``Z_B5`` сохранено для совместимости.
"""

from __future__ import annotations

import argparse
import csv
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
from typing import Any, Callable, Mapping, Sequence

from direct_problem import PROJECT_ROOT
from inverse_problem import (
    InversePhysicsConfig,
    MixturePoint,
    MixtureSensitivityExperiment,
    SensitivityInputError,
    _run_case,
    build_mixture_input,
    evaluate_composition,
)
from inverse_optimizer import (
    ALPHA_FINAL_STEP,
    DEFAULT_BATCH_PAIR_FAST_LIMIT,
    DEFAULT_BATCH_SINGLE_FAST_LIMIT,
    DEFAULT_BATCH_TRIPLET_FAST_LIMIT,
    DEFAULT_FAST_PAIR_LIMIT,
    DEFAULT_FINAL_PAIR_LIMIT,
    DEFAULT_FAST_TRIPLET_LIMIT,
    DEFAULT_PAIR_SCREEN_RANDOM_LIMIT,
    DEFAULT_PAIR_SCREEN_RANKED_LIMIT,
    DEFAULT_SCREEN_TOP_POWDERS,
    DEFAULT_SINGLE_FAST_LIMIT,
    DEFAULT_SINGLE_FINAL_STRIDE,
    DEFAULT_SINGLE_FINAL_TOP,
    DEFAULT_PAIR_FINAL_STRIDE,
    DEFAULT_PAIR_FINAL_TOP,
    DEFAULT_PAIR_POWDER_STRIDE,
    DEFAULT_TRIPLET_FINAL_STRIDE,
    DEFAULT_TRIPLET_FINAL_TOP,
    DEFAULT_TRIPLET_SCREEN_RANDOM_LIMIT,
    DEFAULT_TRIPLET_SCREEN_RANKED_LIMIT,
    FAST_ALPHA_STEP,
    PRECISION_CHARGE_RATIO_RADIUS,
    PRECISION_CHARGE_RATIO_STEP,
    PRECISION_DELTA_RADIUS_KG_M3,
    PRECISION_DELTA_STEP_KG_M3,
    PRECISION_TOP_PER_CATEGORY,
    CompositionScreeningResult,
    InverseEvaluation,
    InverseSearchConfig,
    MAX_PRESSURE_MPA,
    ProgressCallback,
    _decode_triplet_vector,
    _decode_vector,
    _encode_evaluation,
    _encode_triplet_evaluation,
    _initial_population,
    _initial_triplet_population,
    _mutate_and_crossover,
    _mutate_and_crossover_triplet,
    _notify_progress,
    _normalize_triplet_fractions,
    _rank_optimization_results,
    _result_component_names,
    _select_every_fourth_powder,
    _select_top_and_stride,
    _screening_pair_vectors,
    _screening_triplet_vectors,
    _select_screening_candidates,
    _screening_config,
    _screening_vectors,
    _write_csv,
    _write_json,
    get_powder_names,
)


ZB5_RESULTS_ROOT = PROJECT_ROOT / "Results" / "Inverse problem" / "Z_B5"
ZB5_TEMPERATURES_C = (-50.0, 20.0, 50.0)
ZB5_TEMPERATURES_K = tuple(value + 273.15 for value in ZB5_TEMPERATURES_C)
ZB5_STAGE_NAMES = ("minus50", "plus20", "plus50")
ZB5_REFERENCE_STAGE = "plus20"
ZB5_CRITERION_NAME = "Z_B5"
ZB5_LENGTH_CRITERION_NAME = "J_T_length"
ZB5_MAX_LENGTH_NAME = "L_max_m"
ZB5_VOLUME_CRITERION_NAME = "W_pm_max_m3"
ZB5_VOLUME_MAX_TEMPERATURE_NAME = "W_pm_max_temperature_C"
ZB5_CRITERION_FORMULA = "J_T_length * W_pm_max_m3"
ZB5_ALGORITHM_VERSION = "zb5_exhaustive_single_grid_with_precision_v3"
ZB5_LOG_FORMAT_VERSION = "functional_stages_v2"

# Диапазон Delta Z_B5 синхронизирован с обычной обратной задачей W_pm.
ZB5_DELTA_MIN_KG_M3 = 200.0
ZB5_DELTA_MAX_KG_M3 = 850.0
ZB5_DELTA_STEP_KG_M3 = 25.0
ZB5_OMEGA_OVER_Q_MIN = 0.075
ZB5_OMEGA_OVER_Q_MAX = 0.425
ZB5_OMEGA_OVER_Q_STEP = 0.025
ZB5_GRAPH_DELTA_TICK_KG_M3 = 50.0
ZB5_GRAPH_OMEGA_OVER_Q_TICK = 0.05


def _zb5_grid_config(config: InverseSearchConfig) -> InverseSearchConfig:
    """Заменить только сетку Delta и omega/q на Z_B5-специфическую."""
    return replace(
        config,
        delta_min_kg_m3=ZB5_DELTA_MIN_KG_M3,
        delta_max_kg_m3=ZB5_DELTA_MAX_KG_M3,
        delta_step_kg_m3=ZB5_DELTA_STEP_KG_M3,
        charge_ratio_min=ZB5_OMEGA_OVER_Q_MIN,
        charge_ratio_max=ZB5_OMEGA_OVER_Q_MAX,
        charge_ratio_step=ZB5_OMEGA_OVER_Q_STEP,
    )


@dataclass(frozen=True)
class ZB5Job:
    """Сериализуемое задание многотемпературного прямого расчёта."""

    component_names: tuple[str, ...]
    fractions: tuple[float, ...]
    delta_kg_m3: float
    charge_ratio: float
    n_cells: int
    cfl: float
    dt_s: float
    integration_method: str
    steps_max: int
    physics: InversePhysicsConfig = field(default_factory=InversePhysicsConfig.engineering)


def _temperature_experiment(
    base: MixtureSensitivityExperiment,
    temperature_k: float,
) -> MixtureSensitivityExperiment:
    """Создать однократный эксперимент для одной температуры."""
    return replace(
        base,
        normal_temperature_k=temperature_k,
        hot_temperature_k=temperature_k,
    )


def _evaluate_zb5_job(job: ZB5Job) -> MixturePoint:
    """Рассчитать одну точку состава на температурной сетке критерия."""
    base = MixtureSensitivityExperiment(
        delta_kg_m3=job.delta_kg_m3,
        charge_ratio=job.charge_ratio,
        n_cells=job.n_cells,
        cfl=job.cfl,
        dt_s=job.dt_s,
        integration_method=job.integration_method,
        steps_max=job.steps_max,
        normal_temperature_k=ZB5_TEMPERATURES_K[1],
        hot_temperature_k=ZB5_TEMPERATURES_K[-1],
        physics=job.physics,
        label="inverse_Z_B5",
    )
    cases = {
        stage: _run_case(
            _temperature_experiment(base, temperature_k),
            job.component_names,
            job.fractions,
            temperature_k,
        )[0]
        for stage, temperature_k in zip(ZB5_STAGE_NAMES, ZB5_TEMPERATURES_K)
    }

    summaries = {stage: case["summary"] for stage, case in cases.items()}
    lengths = {
        stage: cases[stage].get("final_position_m")
        for stage in ZB5_STAGE_NAMES
    }
    velocities = {
        stage: cases[stage].get("final_velocity_m_s")
        for stage in ZB5_STAGE_NAMES
    }
    l_plus20 = lengths["plus20"]
    all_targets_reached = all(
        cases[stage]["target_reached"] for stage in ZB5_STAGE_NAMES
    )
    p_m_max = {
        stage: summaries[stage].get("max_mean_pressure_mpa")
        for stage in ZB5_STAGE_NAMES
    }
    lengths_defined = all(
        value is not None and math.isfinite(float(value))
        for value in lengths.values()
    )
    l_max = (
        max(float(lengths[stage]) for stage in ZB5_STAGE_NAMES)
        if lengths_defined
        else None
    )
    l_max_stage = (
        max(ZB5_STAGE_NAMES, key=lambda stage: float(lengths[stage]))
        if l_max is not None
        else None
    )
    l_max_temperature_c = (
        ZB5_TEMPERATURES_C[ZB5_STAGE_NAMES.index(l_max_stage)]
        if l_max_stage is not None
        else None
    )
    bore_area_m2 = math.pi * base.n_S * base.d**2 / 4.0
    w_pm_values = {
        stage: (
            base.W_0_m3 + bore_area_m2 * float(lengths[stage])
            if all_targets_reached and lengths_defined
            else None
        )
        for stage in ZB5_STAGE_NAMES
    }
    w_pm_defined = all(
        value is not None and math.isfinite(float(value))
        for value in w_pm_values.values()
    )
    w_pm_max = (
        max(float(w_pm_values[stage]) for stage in ZB5_STAGE_NAMES)
        if w_pm_defined
        else None
    )
    w_pm_max_stage = (
        max(ZB5_STAGE_NAMES, key=lambda stage: float(w_pm_values[stage]))
        if w_pm_max is not None
        else None
    )
    w_pm_max_temperature_c = (
        ZB5_TEMPERATURES_C[ZB5_STAGE_NAMES.index(w_pm_max_stage)]
        if w_pm_max_stage is not None
        else None
    )
    j_t_length = (
        max(
            abs((float(lengths[stage]) - float(l_plus20)) / float(l_plus20))
            for stage in ZB5_STAGE_NAMES
        )
        if all_targets_reached
        and lengths_defined
        and l_plus20 is not None
        and math.isfinite(float(l_plus20))
        and float(l_plus20) != 0.0
        else None
    )
    z_b5 = (
        j_t_length * w_pm_max
        if j_t_length is not None and w_pm_max is not None
        else None
    )
    relative_length_deviations = {
        stage: (
            abs((float(lengths[stage]) - float(l_plus20)) / float(l_plus20))
            if lengths_defined
            and l_plus20 is not None
            and math.isfinite(float(l_plus20))
            and float(l_plus20) != 0.0
            else None
        )
        for stage in ZB5_STAGE_NAMES
    }
    burn_position = summaries["plus20"].get("position_at_full_burn_projectile_m")
    eta_e = burn_position / l_plus20 if burn_position is not None and l_plus20 else None
    p_muzzle_plus50 = (
        summaries["plus50"].get("muzzle_mean_pressure_mpa")
        if cases["plus50"]["target_reached"]
        else None
    )
    flags = {
        # Ограничение 350 МПа относится к нормальным условиям (+20 °C).
        # Давления на остальных температурах сохраняются только для анализа.
        "pressure": (
            p_m_max["plus20"] is not None
            and p_m_max["plus20"] <= base.max_pressure_mpa
        ),
        "pressure_minus50": (
            p_m_max["minus50"] is not None
            and p_m_max["minus50"] <= base.max_pressure_mpa
        ),
        "pressure_plus20": (
            p_m_max["plus20"] is not None
            and p_m_max["plus20"] <= base.max_pressure_mpa
        ),
        "pressure_plus50": (
            p_m_max["plus50"] is not None
            and p_m_max["plus50"] <= base.max_pressure_mpa
        ),
        "muzzle_pressure_hot": (
            p_muzzle_plus50 is not None
            and p_muzzle_plus50 <= base.max_muzzle_pressure_hot_mpa
        ),
        "length": l_plus20 is not None and l_plus20 <= base.max_barrel_length_m,
        "burn_position": eta_e is not None and eta_e <= base.max_burn_position_ratio,
        "j_t_length_defined": j_t_length is not None and math.isfinite(j_t_length),
        "w_pm_max_defined": w_pm_max is not None and math.isfinite(w_pm_max),
        "z_b5_defined": z_b5 is not None and math.isfinite(z_b5),
    }
    for stage in ZB5_STAGE_NAMES:
        flags[f"target_{stage}"] = bool(cases[stage]["target_reached"])
        flags[f"pressure_{stage}"] = (
            p_m_max[stage] is not None and p_m_max[stage] <= base.max_pressure_mpa
        )
    diagnostics: list[str] = []
    for stage in ZB5_STAGE_NAMES:
        if not cases[stage]["target_reached"]:
            diagnostics.append(f"Температура {stage}: целевая скорость не достигнута в стволе")
        diagnostics.extend(cases[stage].get("diagnostics", []))
    if j_t_length is None:
        diagnostics.append(
            "Критерий J_T_length не определён из-за отсутствия длины ствола"
        )
    if z_b5 is None:
        diagnostics.append("Критерий Z_B5 не определён из-за отсутствия заснарядного объёма")
    required_target_flags = [f"target_{stage}" for stage in ZB5_STAGE_NAMES]
    feasible = all(
        flags[name]
        for name in required_target_flags
    ) and all(
        flags[name]
        for name in (
            "pressure",
            "muzzle_pressure_hot",
            "length",
            "burn_position",
            "w_pm_max_defined",
            "z_b5_defined",
        )
    )
    status = "feasible" if feasible else "infeasible"
    if any(cases[stage]["status"] != "success" for stage in ZB5_STAGE_NAMES):
        status = "calculation_error"

    metrics: dict[str, float | None] = {
        **{
            f"v_mz_{stage}_m_s": velocities[stage]
            for stage in ZB5_STAGE_NAMES
        },
        **{f"l_m_{stage}_m": lengths[stage] for stage in ZB5_STAGE_NAMES},
        **{
            f"p_m_max_{stage}_mpa": p_m_max[stage]
            for stage in ZB5_STAGE_NAMES
        },
        **{
            f"relative_l_m_deviation_{stage}": relative_length_deviations[stage]
            for stage in ZB5_STAGE_NAMES
        },
        **{
            f"W_pm_{stage}_m3": w_pm_values[stage]
            for stage in ZB5_STAGE_NAMES
        },
        "p_muzzle_plus50_mpa": p_muzzle_plus50,
        "eta_e_plus20": eta_e,
        "W_0_m3": base.W_0_m3,
        ZB5_LENGTH_CRITERION_NAME: j_t_length,
        "abs_J_T_length": j_t_length,
        ZB5_MAX_LENGTH_NAME: l_max,
        "l_m_max_m": l_max,
        "L_max_temperature_C": l_max_temperature_c,
        ZB5_VOLUME_CRITERION_NAME: w_pm_max,
        ZB5_VOLUME_MAX_TEMPERATURE_NAME: w_pm_max_temperature_c,
        ZB5_CRITERION_NAME: z_b5,
        "abs_Z_B5": z_b5,
        # Совместимые имена с обычными таблицами W_pm.
        "p_max_plus20_mpa": p_m_max["plus20"],
    }
    margins = {
        # Общий запас по ограничению относится к нормальному режиму.
        "pressure_mpa": (
            base.max_pressure_mpa - p_m_max["plus20"]
            if p_m_max["plus20"] is not None
            else None
        ),
        **{
            f"pressure_margin_{stage}_mpa": (
                base.max_pressure_mpa - p_m_max[stage]
                if p_m_max[stage] is not None
                else None
            )
            for stage in ZB5_STAGE_NAMES
        },
        # Совместимые имена запасов для трёх прежних температурных колонок.
        "pressure_minus50_mpa": (
            base.max_pressure_mpa - p_m_max["minus50"]
            if p_m_max["minus50"] is not None
            else None
        ),
        "pressure_plus20_mpa": (
            base.max_pressure_mpa - p_m_max["plus20"]
            if p_m_max["plus20"] is not None
            else None
        ),
        "pressure_plus50_mpa": (
            base.max_pressure_mpa - p_m_max["plus50"]
            if p_m_max["plus50"] is not None
            else None
        ),
        "muzzle_pressure_hot_mpa": (
            base.max_muzzle_pressure_hot_mpa - p_muzzle_plus50
            if p_muzzle_plus50 is not None
            else None
        ),
        "length_m": base.max_barrel_length_m - l_plus20 if l_plus20 is not None else None,
        "burn_position": base.max_burn_position_ratio - eta_e if eta_e is not None else None,
    }
    total_charge = base.total_charge_kg
    return MixturePoint(
        component_names=tuple(job.component_names),
        fractions=tuple(job.fractions),
        masses_kg=tuple(total_charge * value for value in job.fractions),
        metrics=metrics,
        margins=margins,
        constraint_flags=flags,
        feasible=feasible,
        status=status,
        diagnostics=sorted(set(diagnostics)),
        normal_case=cases["plus20"],
        hot_case=cases["plus50"],
    )


def _score_zb5_point(point: MixturePoint) -> tuple[float, float]:
    """Рассчитать штрафную функцию для температурной независимости."""
    violations: list[float] = []
    metrics = point.metrics
    for name in ("p_m_max_plus20_mpa",):
        value = metrics.get(name)
        if value is None:
            violations.append(1.0)
        else:
            violations.append(max(0.0, float(value) / MAX_PRESSURE_MPA - 1.0))
    if metrics.get("p_muzzle_plus50_mpa") is None:
        violations.append(1.0)
    else:
        violations.append(max(0.0, float(metrics["p_muzzle_plus50_mpa"]) / 100.0 - 1.0))
    if metrics.get("l_m_plus20_m") is None:
        violations.append(1.0)
    if metrics.get("eta_e_plus20") is None:
        violations.append(1.0)
    target_names = [f"target_{stage}" for stage in ZB5_STAGE_NAMES]
    target_names.extend(("target_minus50", "target_plus20", "target_plus50"))
    for name in (
        *target_names,
        "j_t_length_defined",
        "w_pm_max_defined",
        "z_b5_defined",
    ):
        if name in point.constraint_flags and not point.constraint_flags[name]:
            violations.append(1.0)
    violation = sum(value * value for value in violations)
    criterion = metrics.get(ZB5_CRITERION_NAME)
    if criterion is None:
        criterion = metrics.get("abs_Z_B5")
    criterion_value = float(criterion) if criterion is not None else 0.0
    if point.feasible:
        return criterion_value, violation
    return 1_000.0 + 100.0 * violation + criterion_value, violation


def _decode_zb5_vector(
    vector: Sequence[float],
    component_count: int,
    config: InverseSearchConfig,
) -> tuple[float, float, tuple[float, ...]]:
    """Декодировать DE-вектор пары или тройки."""
    if component_count == 2:
        delta, ratio, alpha = _decode_vector(vector, config)
        return delta, ratio, (alpha, 1.0 - alpha)
    delta, ratio, fractions = _decode_triplet_vector(vector, config)
    return delta, ratio, _normalize_triplet_fractions(fractions[0], fractions[1])


def _zb5_cache_key(
    names: Sequence[str],
    fractions: Sequence[float],
    delta: float,
    ratio: float,
    config: InverseSearchConfig,
) -> tuple[Any, ...]:
    """Сформировать канонический ключ кэша Z_B5."""
    active = tuple(
        sorted(
            (name, round(float(fraction), 12))
            for name, fraction in zip(names, fractions)
            if fraction > 1e-12
        )
    )
    return (
        active,
        round(delta, 9),
        round(ratio, 9),
        config.n_cells,
        round(config.cfl, 9),
        round(config.dt_s, 12),
        config.integration_method,
        config.steps_max,
        ZB5_TEMPERATURES_K,
        config.physics.signature(),
    )


def _canonicalize_zb5_point(
    point: MixturePoint,
    names: Sequence[str],
    fractions: Sequence[float],
) -> MixturePoint:
    values = tuple(float(value) for value in fractions)
    if len(values) == 3:
        values = _normalize_triplet_fractions(values[0], values[1])
    by_name = {name: value for name, value in zip(names, values)}
    canonical_names = tuple(sorted(by_name))
    canonical_fractions = tuple(by_name[name] for name in canonical_names)
    total_charge = sum(point.masses_kg)
    return replace(
        point,
        component_names=canonical_names,
        fractions=canonical_fractions,
        masses_kg=tuple(total_charge * value for value in canonical_fractions),
    )


def _adapt_zb5_point(
    point: MixturePoint,
    names: Sequence[str],
    fractions: Sequence[float],
) -> MixturePoint:
    values = tuple(float(value) for value in fractions)
    if len(values) == 3:
        values = _normalize_triplet_fractions(values[0], values[1])
    total_charge = sum(point.masses_kg)
    return replace(
        point,
        component_names=tuple(names),
        fractions=values,
        masses_kg=tuple(total_charge * value for value in values),
    )


def _evaluate_zb5_vectors(
    vectors: Sequence[Sequence[float]],
    names: Sequence[str],
    config: InverseSearchConfig,
    cache: dict[tuple[Any, ...], MixturePoint],
    executor: Executor | None,
    generation: int,
    source: str,
    cache_lock: threading.Lock | None = None,
) -> list[InverseEvaluation]:
    """Рассчитать пакет проб с общим кэшем Z_B5."""
    component_count = len(names)
    decoded = [_decode_zb5_vector(vector, component_count, config) for vector in vectors]
    missing: dict[tuple[Any, ...], tuple[float, float, tuple[float, ...]]] = {}
    for delta, ratio, fractions in decoded:
        key = _zb5_cache_key(names, fractions, delta, ratio, config)
        if cache_lock:
            with cache_lock:
                present = key in cache
        else:
            present = key in cache
        if not present:
            missing[key] = (delta, ratio, fractions)

    if missing:
        jobs = [
            ZB5Job(
                component_names=tuple(names),
                fractions=item[2],
                delta_kg_m3=item[0],
                charge_ratio=item[1],
                n_cells=config.n_cells,
                cfl=config.cfl,
                dt_s=config.dt_s,
                integration_method=config.integration_method,
                steps_max=config.steps_max,
                physics=config.physics,
            )
            for item in missing.values()
        ]
        if executor:
            futures = [executor.submit(_evaluate_zb5_job, job) for job in jobs]
            points = [future.result() for future in futures]
        else:
            points = [_evaluate_zb5_job(job) for job in jobs]
        canonical = [
            _canonicalize_zb5_point(point, names, item[2])
            for point, item in zip(points, missing.values())
        ]
        if cache_lock:
            with cache_lock:
                cache.update(zip(missing, canonical))
        else:
            cache.update(zip(missing, canonical))

    evaluations: list[InverseEvaluation] = []
    for delta, ratio, fractions in decoded:
        key = _zb5_cache_key(names, fractions, delta, ratio, config)
        if cache_lock:
            with cache_lock:
                cached = cache[key]
        else:
            cached = cache[key]
        point = _adapt_zb5_point(cached, names, fractions)
        score, violation = _score_zb5_point(point)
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


def _encode_zb5_evaluation(
    evaluation: InverseEvaluation,
    config: InverseSearchConfig,
    component_count: int,
) -> tuple[float, ...]:
    if component_count == 2:
        return _encode_evaluation(evaluation, config)
    return _encode_triplet_evaluation(evaluation, config)


def _local_zb5_refinement(
    start: InverseEvaluation,
    names: Sequence[str],
    config: InverseSearchConfig,
    cache: dict[tuple[Any, ...], MixturePoint],
    executor: Executor | None,
    evaluations: list[InverseEvaluation],
    cache_lock: threading.Lock | None,
    fixed_alpha: float | None = None,
) -> InverseEvaluation:
    """Выполнить координатное уточнение по критерию Z_B5."""
    component_count = len(names)
    current = start
    for iteration in range(12):
        encoded = _encode_zb5_evaluation(current, config, component_count)
        candidates: list[tuple[float, ...]] = []
        delta_index = int(encoded[0])
        ratio_index = int(encoded[1])
        for index in (delta_index - 1, delta_index + 1):
            if 0 <= index < len(config.delta_values):
                candidates.append((float(index), encoded[1], *encoded[2:]))
        for index in (ratio_index - 1, ratio_index + 1):
            if 0 <= index < len(config.charge_ratio_values):
                candidates.append((encoded[0], float(index), *encoded[2:]))
        for coordinate in range(2, len(encoded)):
            if fixed_alpha is not None:
                continue
            for direction in (-1.0, 1.0):
                trial = list(encoded)
                trial[coordinate] = min(max(trial[coordinate] + direction * config.alpha_step, 0.0), 1.0)
                candidates.append(tuple(trial))
        probes = _evaluate_zb5_vectors(
            candidates,
            names,
            config,
            cache,
            executor,
            generation=iteration,
            source="hooke_jeeves",
            cache_lock=cache_lock,
        )
        evaluations.extend(probes)
        candidate = min(probes, key=lambda item: item.score, default=current)
        if candidate.score < current.score - 1e-14:
            current = candidate
        else:
            break
    return current


@dataclass
class ZB5OptimizationResult:
    """Результат Z_B5-оптимизации фиксированного состава компонентов."""

    powder_names: tuple[str, ...]
    config: InverseSearchConfig
    evaluations: list[InverseEvaluation]
    history: list[dict[str, Any]]
    best_evaluation: InverseEvaluation
    best_feasible: InverseEvaluation | None
    stop_reason: str
    execution_time_s: float
    evaluation_cache: dict[tuple[Any, ...], MixturePoint] = field(default_factory=dict, repr=False)

    @property
    def powder_a(self) -> str:
        return self.powder_names[0]

    @property
    def powder_b(self) -> str:
        return self.powder_names[1]

    @property
    def powder_c(self) -> str | None:
        return self.powder_names[2] if len(self.powder_names) > 2 else None


@dataclass
class ZB5SingleOptimizationResult:
    """Полная сетка Z_B5 для одного чистого пороха."""

    powder_name: str
    reference_powder: str
    config: InverseSearchConfig
    evaluations: list[InverseEvaluation]
    best_evaluation: InverseEvaluation
    best_feasible: InverseEvaluation | None
    evaluation_cache: dict[tuple[Any, ...], MixturePoint] = field(default_factory=dict, repr=False)

    @property
    def powder_names(self) -> tuple[str, str]:
        return self.powder_name, self.reference_powder

    @property
    def powder_a(self) -> str:
        return self.powder_name

    @property
    def powder_b(self) -> str:
        return self.reference_powder


@dataclass
class ZB5PowderScreeningResult:
    powder_name: str
    best_evaluation: InverseEvaluation
    probes_count: int

    def to_row(self, rank: int) -> dict[str, Any]:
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
            }
        )
        return row


@dataclass
class ZB5ScreeningRun:
    results: list[ZB5PowderScreeningResult]
    top_powders: tuple[str, ...]
    top_n: int
    execution_time_s: float


def _validate_powders(powders: Sequence[str]) -> tuple[str, ...]:
    names = tuple(dict.fromkeys(name.strip() for name in powders if name.strip()))
    if len(names) < 2:
        raise SensitivityInputError("Для Z_B5 нужны минимум два пороха")
    return names


def screen_zb5_powders(
    powders: Sequence[str],
    config: InverseSearchConfig,
    *,
    top_n: int = DEFAULT_SCREEN_TOP_POWDERS,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> ZB5ScreeningRun:
    """Выполнить дешёвый screening по критерию Z_B5."""
    config = _zb5_grid_config(config)
    config.validate()
    names = _validate_powders(powders)
    if not isinstance(top_n, int) or top_n <= 0:
        raise SensitivityInputError("top_n должен быть положительным целым числом")
    started = time.perf_counter()
    screening_config = _screening_config(config)
    vectors = _screening_vectors(screening_config)
    shared_cache = cache if cache is not None else {}
    lock = cache_lock or threading.Lock()
    results: list[ZB5PowderScreeningResult] = []
    reference = names[0]
    _notify_progress(progress_callback, "zb5_screening", 0, len(names), {})
    for name in names:
        probe = names[1] if name == reference else reference
        evaluations = _evaluate_zb5_vectors(
            vectors,
            (name, probe),
            screening_config,
            shared_cache,
            executor,
            generation=0,
            source="zb5_screening",
            cache_lock=lock,
        )
        best = min(evaluations, key=lambda item: item.score)
        results.append(ZB5PowderScreeningResult(name, best, len(evaluations)))
        _notify_progress(
            progress_callback,
            "zb5_screening",
            len(results),
            len(names),
            {
                "powder": name,
                "best_score": best.score,
                "best_z_b5": best.point.metrics.get(ZB5_CRITERION_NAME),
            },
        )
    results.sort(key=lambda item: (item.best_evaluation.score, item.powder_name))
    selected = tuple(item.powder_name for item in results[: min(top_n, len(results))])
    return ZB5ScreeningRun(results, selected, len(selected), time.perf_counter() - started)


def refine_zb5_single_powders(
    powders: Sequence[str],
    all_powders: Sequence[str],
    config: InverseSearchConfig,
    *,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
    progress_callback: ProgressCallback | None = None,
) -> list[ZB5SingleOptimizationResult]:
    """Уточнить чистые пороха на полной сетке Z_B5."""
    config = _zb5_grid_config(config)
    config.validate()
    available = tuple(dict.fromkeys(name.strip() for name in all_powders if name.strip()))
    vectors = [
        (float(delta_index), float(ratio_index), 1.0)
        for delta_index in range(len(config.delta_values))
        for ratio_index in range(len(config.charge_ratio_values))
    ]
    results: list[ZB5SingleOptimizationResult] = []
    _notify_progress(progress_callback, "zb5_single", 0, len(powders), {})
    for name in powders:
        reference = next(item for item in available if item != name)
        evaluations = _evaluate_zb5_vectors(
            vectors,
            (name, reference),
            config,
            cache,
            executor,
            generation=0,
            source="zb5_single_full_grid",
            cache_lock=cache_lock,
        )
        best = min(evaluations, key=lambda item: item.score)
        feasible = min(
            (item for item in evaluations if item.point.feasible),
            key=lambda item: item.score,
            default=None,
        )
        results.append(ZB5SingleOptimizationResult(name, reference, config, evaluations, best, feasible, cache))
        _notify_progress(
            progress_callback,
            "zb5_single",
            len(results),
            len(powders),
            {
                "powder": name,
                "best_score": best.score,
                "best_z_b5": best.point.metrics.get(ZB5_CRITERION_NAME),
            },
        )
    return results


def _run_zb5_single_full_grid(
    powder_name: str,
    reference_powder: str,
    config: InverseSearchConfig,
    *,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
    source: str,
) -> ZB5OptimizationResult:
    """Полностью перебрать базовую или precision-сетку чистого пороха."""
    started = time.perf_counter()
    config.validate()
    vectors = [
        (float(delta_index), float(ratio_index), 1.0)
        for delta_index in range(len(config.delta_values))
        for ratio_index in range(len(config.charge_ratio_values))
    ]
    evaluations = _evaluate_zb5_vectors(
        vectors,
        (powder_name, reference_powder),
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
    return ZB5OptimizationResult(
        powder_names=(powder_name, reference_powder),
        config=config,
        evaluations=evaluations,
        history=[],
        best_evaluation=best,
        best_feasible=feasible,
        stop_reason="full_grid",
        execution_time_s=time.perf_counter() - started,
        evaluation_cache=cache,
    )


def run_zb5_single_full_grid_powders(
    powders: Sequence[str],
    all_powders: Sequence[str],
    config: InverseSearchConfig,
    *,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
    progress_callback: ProgressCallback | None = None,
) -> list[ZB5OptimizationResult]:
    """Выполнить полный перебор 27x15 для выбранных чистых порошков."""
    config = _zb5_grid_config(config)
    config.validate()
    names = tuple(dict.fromkeys(name.strip() for name in powders if name.strip()))
    available = tuple(dict.fromkeys(name.strip() for name in all_powders if name.strip()))
    if not names or len(available) < 2:
        raise SensitivityInputError("Для полного перебора чистых составов нужны пороха")

    def run_one(index: int, components: tuple[str, ...]) -> ZB5OptimizationResult:
        powder_name = components[0]
        reference = next(name for name in available if name != powder_name)
        return _run_zb5_single_full_grid(
            powder_name,
            reference,
            config,
            executor=executor,
            cache=cache,
            cache_lock=cache_lock,
            source="zb5_single_full_grid",
        )

    return _run_zb5_composition_stage(
        [(name,) for name in names],
        "zb5_single_full_grid",
        run_one,
        config.workers,
        progress_callback,
    )


def run_zb5_single_fast_powders(
    powders: Sequence[str],
    all_powders: Sequence[str],
    config: InverseSearchConfig,
    *,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
    progress_callback: ProgressCallback | None = None,
) -> list[ZB5OptimizationResult]:
    """Выполнить быстрый DE для выбранных чистых порохов."""
    config = _zb5_grid_config(config)
    config.validate()
    names = tuple(dict.fromkeys(name.strip() for name in powders if name.strip()))
    available = tuple(dict.fromkeys(name.strip() for name in all_powders if name.strip()))
    if not names or len(available) < 2:
        raise SensitivityInputError("Для быстрого уточнения чистых составов нужны пороха")
    fast_config = _screening_config(config)
    def run_one(index: int, components: tuple[str, ...]) -> ZB5OptimizationResult:
        powder_name = components[0]
        reference = next(name for name in available if name != powder_name)
        return run_zb5_optimization(
            (powder_name, reference),
            replace(fast_config, seed=config.seed + 30_000 + index),
            executor=executor,
            cache=cache,
            cache_lock=cache_lock,
            fixed_alpha=1.0,
        )

    return _run_zb5_composition_stage(
        [(name,) for name in names],
        "zb5_single_de",
        run_one,
        config.workers,
        progress_callback,
    )


def _run_zb5_composition_stage(
    compositions: Sequence[Sequence[str]],
    stage: str,
    runner: Callable[[int, tuple[str, ...]], Any],
    workers: int,
    progress_callback: ProgressCallback | None,
) -> list[Any]:
    """Запустить параллельную Z_B5-стадию с показателем критерия в progressbar."""
    normalized = [tuple(item) for item in compositions]
    _notify_progress(progress_callback, stage, 0, len(normalized), {})
    if not normalized:
        return []
    results: list[Any | None] = [None] * len(normalized)
    with ThreadPoolExecutor(max_workers=min(max(1, workers), len(normalized))) as pool:
        future_to_index = {
            pool.submit(runner, index, composition): index
            for index, composition in enumerate(normalized)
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
                    "best_z_b5": best.point.metrics.get(ZB5_CRITERION_NAME),
                },
            )
    return [result for result in results if result is not None]


def _zb5_screening_from_fast_results(
    powder_names: Sequence[str],
    fast_results: Sequence[ZB5OptimizationResult],
    selected_powders: Sequence[str],
    execution_time_s: float,
) -> ZB5ScreeningRun:
    """Сформировать совместимую сводку порошков из полного single-перебора."""
    ranked = sorted(
        fast_results,
        key=lambda item: (
            (item.best_feasible or item.best_evaluation).score,
            item.powder_a,
        ),
    )
    rows = [
        ZB5PowderScreeningResult(
            powder_name=item.powder_a,
            best_evaluation=item.best_feasible or item.best_evaluation,
            probes_count=len(item.evaluations),
        )
        for item in ranked
    ]
    available = set(powder_names)
    selected = tuple(name for name in selected_powders if name in available)
    return ZB5ScreeningRun(
        results=rows,
        top_powders=selected,
        top_n=len(selected),
        execution_time_s=execution_time_s,
    )


def _zb5_composition_ranking_from_fast_results(
    results: Sequence[ZB5OptimizationResult],
) -> list[CompositionScreeningResult]:
    """Преобразовать предварительную оценку пар или троек в таблицу рангов."""
    ranked = sorted(
        results,
        key=lambda item: (
            (item.best_feasible or item.best_evaluation).score,
            item.powder_names,
        ),
    )
    rows: list[CompositionScreeningResult] = []
    for rank, result in enumerate(ranked, 1):
        best = result.best_feasible or result.best_evaluation
        rows.append(
            CompositionScreeningResult(
                component_names=result.powder_names,
                best_evaluation=best,
                probes_count=len(result.evaluations),
                execution_time_s=result.execution_time_s,
                screening_rank=rank,
                selection_source="fast_de",
            )
        )
    return rows


def _zb5_precision_axis_bounds(
    center: float,
    lower_bound: float,
    upper_bound: float,
    radius: float,
    step: float,
) -> tuple[float, float]:
    """Рассчитать выровненные границы локальной precision-сетки."""
    lower_target = max(lower_bound, center - radius)
    upper_target = min(upper_bound, center + radius)
    lower_index = math.ceil((lower_target - lower_bound) / step - 1e-10)
    upper_index = math.floor((upper_target - lower_bound) / step + 1e-10)
    lower = lower_bound + max(0, lower_index) * step
    upper = lower_bound + max(lower_index, upper_index) * step
    upper = min(upper_bound, upper)
    if upper < lower:
        lower = upper = min(max(center, lower_bound), upper_bound)
    return round(lower, 12), round(upper, 12)


def _zb5_precision_config(
    config: InverseSearchConfig,
    evaluation: InverseEvaluation,
) -> InverseSearchConfig:
    """Сформировать Z_B5-конфигурацию локального точного уточнения."""
    delta_min, delta_max = _zb5_precision_axis_bounds(
        evaluation.delta_kg_m3,
        ZB5_DELTA_MIN_KG_M3,
        ZB5_DELTA_MAX_KG_M3,
        PRECISION_DELTA_RADIUS_KG_M3,
        PRECISION_DELTA_STEP_KG_M3,
    )
    ratio_min, ratio_max = _zb5_precision_axis_bounds(
        evaluation.charge_ratio,
        ZB5_OMEGA_OVER_Q_MIN,
        ZB5_OMEGA_OVER_Q_MAX,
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


def _zb5_precision_refine_result(
    result: ZB5OptimizationResult,
    evaluation: InverseEvaluation,
    category: str,
    source_rank: int,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
) -> ZB5PrecisionRefinementResult:
    """Уточнить один фиксированный состав на точной Z_B5-сетке."""
    started = time.perf_counter()
    names = result.powder_names
    fractions = tuple(evaluation.fractions or evaluation.point.fractions)
    precision_config = _zb5_precision_config(result.config, evaluation)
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
    evaluations = _evaluate_zb5_vectors(
        vectors,
        names,
        precision_config,
        cache,
        executor,
        generation=0,
        source="zb5_precision_refinement",
        cache_lock=cache_lock,
    )
    feasible = [item for item in evaluations if item.point.feasible]
    refined = min(feasible or evaluations, key=lambda item: item.score)
    return ZB5PrecisionRefinementResult(
        category=category,
        source_rank=source_rank,
        source_result=result,
        coarse_evaluation=evaluation,
        refined_evaluation=refined,
        evaluations=evaluations,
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


def _zb5_category_evaluation(
    result: ZB5OptimizationResult,
    component_count: int,
) -> InverseEvaluation | None:
    """Получить оценку результата для конкретной размерности состава."""
    if component_count == 1:
        return result.best_feasible or result.best_evaluation
    return _best_zb5_category(result, component_count)


def _zb5_refine_top_category_results(
    results: Sequence[ZB5OptimizationResult],
    component_count: int,
    category: str,
    *,
    top_n: int,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
    workers: int,
    progress_callback: ProgressCallback | None = None,
) -> list[ZB5PrecisionRefinementResult]:
    """Параллельно уточнить top-N результатов одной Z_B5-категории."""
    candidates = [
        (result, _zb5_category_evaluation(result, component_count))
        for result in results
    ]
    candidates = [item for item in candidates if item[1] is not None]
    ordered = sorted(
        candidates,
        key=lambda item: (
            not item[1].point.feasible,
            item[1].score,
            _result_component_names(item[0]),
        ),
    )[:top_n]
    stage = f"zb5_precision_{category}"
    _notify_progress(progress_callback, stage, 0, len(ordered), {})
    if not ordered:
        return []
    refined: list[ZB5PrecisionRefinementResult | None] = [None] * len(ordered)

    def run(item: tuple[int, tuple[ZB5OptimizationResult, InverseEvaluation]]):
        index, (source_result, evaluation) = item
        return _zb5_precision_refine_result(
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
            pool.submit(run, item): item[0] for item in enumerate(ordered)
        }
        completed = 0
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            item = future.result()
            refined[index] = item
            completed += 1
            _notify_progress(
                progress_callback,
                stage,
                completed,
                len(ordered),
                {
                    "best_z_b5": item.refined_evaluation.point.metrics.get(
                        ZB5_CRITERION_NAME
                    ),
                    "best_score": item.refined_evaluation.score,
                },
            )
    return [item for item in refined if item is not None]


def _refine_top_zb5_single_full_grid_results(
    results: Sequence[ZB5OptimizationResult],
    *,
    top_n: int,
    executor: Executor | None,
    cache: dict[tuple[Any, ...], MixturePoint],
    cache_lock: threading.Lock,
    workers: int,
    progress_callback: ProgressCallback | None = None,
) -> tuple[list[ZB5OptimizationResult], list[ZB5PrecisionRefinementResult]]:
    """Полностью перебрать precision-сетку для лучших чистых порохов."""
    if top_n <= 0:
        raise SensitivityInputError("top_n должен быть положительным целым числом")
    candidates = [
        (result, _zb5_category_evaluation(result, 1))
        for result in results
    ]
    candidates = [item for item in candidates if item[1] is not None]
    ordered = sorted(
        candidates,
        key=lambda item: (
            not item[1].point.feasible,
            item[1].score,
            _result_component_names(item[0]),
        ),
    )[:top_n]
    _notify_progress(
        progress_callback,
        "zb5_single_precision_grid",
        0,
        len(ordered),
        {},
    )
    if not ordered:
        return [], []

    refined_results: list[ZB5OptimizationResult | None] = [None] * len(ordered)
    refinements: list[ZB5PrecisionRefinementResult | None] = [None] * len(ordered)

    def run(
        item: tuple[int, tuple[ZB5OptimizationResult, InverseEvaluation]],
    ) -> tuple[int, ZB5OptimizationResult, ZB5PrecisionRefinementResult]:
        index, (source_result, coarse) = item
        started = time.perf_counter()
        precision_config = _zb5_precision_config(source_result.config, coarse)
        refined_result = _run_zb5_single_full_grid(
            source_result.powder_a,
            source_result.powder_b,
            precision_config,
            executor=executor,
            cache=cache,
            cache_lock=cache_lock,
            source="zb5_single_precision_full_grid",
        )
        refinement = ZB5PrecisionRefinementResult(
            category="single",
            source_rank=int(getattr(source_result, "batch_rank", index + 1)),
            source_result=source_result,
            coarse_evaluation=coarse,
            refined_evaluation=(
                refined_result.best_feasible or refined_result.best_evaluation
            ),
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
                "zb5_single_precision_grid",
                completed,
                len(ordered),
                {
                    "powder": refined_result.powder_a,
                    "source_rank": refinement.source_rank,
                    "evaluations": len(refined_result.evaluations),
                    "best_z_b5": refinement.refined_evaluation.point.metrics.get(
                        ZB5_CRITERION_NAME
                    ),
                    "Delta_kg_m3": refinement.refined_evaluation.delta_kg_m3,
                    "omega_over_q": refinement.refined_evaluation.charge_ratio,
                },
            )
    return (
        [item for item in refined_results if item is not None],
        [item for item in refinements if item is not None],
    )


def _screen_zb5_compositions(
    compositions: Sequence[Sequence[str]],
    config: InverseSearchConfig | None,
    *,
    component_count: int,
    stage: str,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[CompositionScreeningResult]:
    """Проверить пары или тройки на фиксированной грубой Z_B5-сетке."""
    config = config or InverseSearchConfig()
    config = _zb5_grid_config(config)
    config.validate()
    shared_cache = cache if cache is not None else {}
    shared_cache_lock = cache_lock or threading.Lock()
    owns_executor = executor is None and config.workers > 1
    worker_executor = (
        ProcessPoolExecutor(max_workers=config.workers) if owns_executor else executor
    )
    screening_config = _screening_config(config)
    vectors: Sequence[Sequence[float]] = (
        _screening_pair_vectors(screening_config)
        if component_count == 2
        else _screening_triplet_vectors(screening_config)
    )

    def run_one(_index: int, components: tuple[str, ...]) -> CompositionScreeningResult:
        started = time.perf_counter()
        evaluations = _evaluate_zb5_vectors(
            vectors,
            components,
            screening_config,
            shared_cache,
            worker_executor,
            generation=0,
            source=stage,
            cache_lock=shared_cache_lock,
        )
        return CompositionScreeningResult(
            component_names=components,
            best_evaluation=min(evaluations, key=lambda item: item.score),
            probes_count=len(evaluations),
            execution_time_s=time.perf_counter() - started,
        )

    try:
        results = _run_zb5_composition_stage(
            compositions,
            stage,
            run_one,
            config.workers,
            progress_callback,
        )
        results.sort(key=lambda item: (item.best_evaluation.score, item.component_names))
        for rank, item in enumerate(results, 1):
            item.screening_rank = rank
        return results
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)


def screen_zb5_pairs(
    powders: Sequence[str],
    config: InverseSearchConfig | None = None,
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[CompositionScreeningResult]:
    """Ранжировать все уникальные пары отобранных порошков по Z_B5."""
    names = _validate_powders(powders)
    return _screen_zb5_compositions(
        list(combinations(names, 2)),
        config,
        component_count=2,
        stage="zb5_pair_screening",
        executor=executor,
        cache=cache,
        cache_lock=cache_lock,
        progress_callback=progress_callback,
    )


def screen_zb5_triplets(
    powders: Sequence[str],
    config: InverseSearchConfig | None = None,
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
) -> list[CompositionScreeningResult]:
    """Ранжировать все уникальные тройки отобранных порошков по Z_B5."""
    names = _validate_powders(powders)
    return _screen_zb5_compositions(
        list(combinations(names, 3)),
        config,
        component_count=3,
        stage="zb5_triplet_screening",
        executor=executor,
        cache=cache,
        cache_lock=cache_lock,
        progress_callback=progress_callback,
    )


def run_zb5_optimization(
    component_names: Sequence[str],
    config: InverseSearchConfig | None = None,
    *,
    executor: Executor | None = None,
    cache: dict[tuple[Any, ...], MixturePoint] | None = None,
    cache_lock: threading.Lock | None = None,
    progress_callback: ProgressCallback | None = None,
    fixed_alpha: float | None = None,
) -> ZB5OptimizationResult:
    """Запустить DE для фиксированной пары или тройки компонентов."""
    config = config or InverseSearchConfig()
    config = _zb5_grid_config(config)
    config.validate()
    names = tuple(name.strip() for name in component_names)
    if len(names) not in (2, 3) or len(set(names)) != len(names) or any(not name for name in names):
        raise SensitivityInputError("Для Z_B5 нужны две или три разные марки пороха")
    if fixed_alpha is not None and not 0.0 <= fixed_alpha <= 1.0:
        raise SensitivityInputError("Фиксированная массовая доля должна находиться в [0, 1]")
    started = time.perf_counter()
    shared_cache = cache if cache is not None else {}
    lock = cache_lock or threading.Lock()
    owns_executor = executor is None and config.workers > 1
    worker_executor = ProcessPoolExecutor(max_workers=config.workers) if owns_executor else executor
    evaluations: list[InverseEvaluation] = []
    history: list[dict[str, Any]] = []
    component_count = len(names)
    population = (
        _initial_population(config, fixed_alpha=fixed_alpha)
        if component_count == 2
        else _initial_triplet_population(config)
    )
    rng = random.Random(config.seed)
    try:
        current = _evaluate_zb5_vectors(
            population,
            names,
            config,
            shared_cache,
            worker_executor,
            generation=0,
            source="zb5_initial_population",
            cache_lock=lock,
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
                (
                    _mutate_and_crossover(
                        population,
                        index,
                        rng,
                        config,
                        fixed_alpha=fixed_alpha,
                    )
                    if component_count == 2
                    else _mutate_and_crossover_triplet(population, index, rng, config)
                )
                for index in range(config.population_size)
            ]
            trial_evaluations = _evaluate_zb5_vectors(
                trials,
                names,
                config,
                shared_cache,
                worker_executor,
                generation=generation,
                source="zb5_de_trial",
                cache_lock=lock,
            )
            evaluations.extend(trial_evaluations)
            next_population: list[tuple[float, ...]] = []
            next_evaluations: list[InverseEvaluation] = []
            for parent, trial, trial_vector in zip(current, trial_evaluations, trials):
                if trial.score < parent.score - 1e-14:
                    next_population.append(tuple(trial_vector))
                    next_evaluations.append(trial)
                else:
                    next_population.append(_encode_zb5_evaluation(parent, config, component_count))
                    next_evaluations.append(parent)
            current = next_evaluations
            population = next_population
            generation_best = min(current, key=lambda item: item.score)
            if generation_best.score < global_best.score - 1e-14:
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
                best_feasible is None or generation_feasible.score < best_feasible.score
            ):
                best_feasible = generation_feasible
            history.append(
                {
                    "generation": generation,
                    "global_best_score": global_best.score,
                    "best_Z_B5": global_best.point.metrics.get(ZB5_CRITERION_NAME),
                    "best_J_T_length": global_best.point.metrics.get(
                        ZB5_LENGTH_CRITERION_NAME
                    ),
                    "best_L_max_m": global_best.point.metrics.get(ZB5_MAX_LENGTH_NAME),
                    "best_W_0_m3": global_best.point.metrics.get("W_0_m3"),
                    "best_W_pm_max_m3": global_best.point.metrics.get(
                        ZB5_VOLUME_CRITERION_NAME
                    ),
                    "best_W_pm_max_temperature_C": global_best.point.metrics.get(
                        ZB5_VOLUME_MAX_TEMPERATURE_NAME
                    ),
                    **{
                        f"best_l_m_{stage}_m": global_best.point.metrics.get(
                            f"l_m_{stage}_m"
                        )
                        for stage in ZB5_STAGE_NAMES
                    },
                    "cache_size": len(shared_cache),
                    "stall_generations": stall,
                }
            )
            _notify_progress(
                progress_callback,
                "zb5_de",
                generation,
                config.generations,
                {
                    "best_score": global_best.score,
                    "best_z_b5": global_best.point.metrics.get(ZB5_CRITERION_NAME),
                },
            )
            if stall >= config.stall_generations:
                break

        global_best = _local_zb5_refinement(
            global_best,
            names,
            config,
            shared_cache,
            worker_executor,
            evaluations,
            lock,
            fixed_alpha=fixed_alpha,
        )
        if global_best.point.feasible and (
            best_feasible is None or global_best.score < best_feasible.score
        ):
            best_feasible = global_best
        stop_reason = "stall" if history and history[-1]["stall_generations"] >= config.stall_generations else "generations_max"
    finally:
        if owns_executor and worker_executor is not None:
            worker_executor.shutdown(wait=True)
    return ZB5OptimizationResult(
        powder_names=names,
        config=config,
        evaluations=evaluations,
        history=history,
        best_evaluation=global_best,
        best_feasible=best_feasible,
        stop_reason=stop_reason,
        execution_time_s=time.perf_counter() - started,
        evaluation_cache=shared_cache,
    )


def _active_components(evaluation: InverseEvaluation) -> int:
    return sum(value > 1e-12 for value in (evaluation.fractions or evaluation.point.fractions))


def _best_zb5_category(result: ZB5OptimizationResult, component_count: int) -> InverseEvaluation | None:
    candidates = [
        item for item in result.evaluations
        if _active_components(item) == component_count
    ]
    feasible = [item for item in candidates if item.point.feasible]
    return min(feasible or candidates, key=lambda item: item.score, default=None)


@dataclass
class ZB5BatchResult:
    config: InverseSearchConfig
    screening: ZB5ScreeningRun
    single_results: list[ZB5OptimizationResult]
    pair_screening_results: list[CompositionScreeningResult]
    candidate_pairs: list[tuple[str, str]]
    fast_pair_results: list[ZB5OptimizationResult]
    final_pair_results: list[ZB5OptimizationResult]
    triplet_screening_results: list[CompositionScreeningResult]
    candidate_triplets: list[tuple[str, str, str]]
    fast_triplet_results: list[ZB5OptimizationResult]
    final_triplet_results: list[ZB5OptimizationResult]
    final_single_results: list[ZB5OptimizationResult]
    cache_size: int
    execution_time_s: float
    precision_single_results: list["ZB5PrecisionRefinementResult"] = field(default_factory=list)
    precision_pair_results: list["ZB5PrecisionRefinementResult"] = field(default_factory=list)
    precision_triplet_results: list["ZB5PrecisionRefinementResult"] = field(default_factory=list)
    stage_times_s: dict[str, float] = field(default_factory=dict)

    def best_category_candidate(self, count: int) -> tuple[Any, InverseEvaluation] | None:
        candidates: list[tuple[Any, InverseEvaluation]] = []
        precision_results = {
            1: self.precision_single_results,
            2: self.precision_pair_results,
            3: self.precision_triplet_results,
        }[count]
        if precision_results:
            candidates.extend(
                (item.source_result, item.refined_evaluation)
                for item in precision_results
            )
        elif count == 1:
            candidates.extend(
                (item, item.best_feasible or item.best_evaluation)
                for item in (self.final_single_results or self.single_results)
            )
        else:
            for result in self.final_pair_results + self.final_triplet_results:
                evaluation = _best_zb5_category(result, count)
                if evaluation is not None:
                    candidates.append((result, evaluation))
        feasible = [item for item in candidates if item[1].point.feasible]
        return min(feasible or candidates, key=lambda item: item[1].score, default=None)

    def final_summary_rows(self) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for count, category in ((1, "single_component"), (2, "two_component"), (3, "three_component")):
            candidate = self.best_category_candidate(count)
            if candidate is None:
                continue
            result, evaluation = candidate
            names = result.powder_names
            row = evaluation.to_row(names[0], names[1], True, component_names=names)
            row.update(
                {
                    "summary_category": category,
                    "component_count": count,
                    "components": " + ".join(
                        name for name, fraction in zip(names, evaluation.fractions or evaluation.point.fractions)
                        if fraction > 1e-12
                    ),
                    "selected_feasible": evaluation.point.feasible,
                    "Z_B5": evaluation.point.metrics.get(ZB5_CRITERION_NAME),
                    "J_T_length": evaluation.point.metrics.get(ZB5_LENGTH_CRITERION_NAME),
                    "L_max_m": evaluation.point.metrics.get(ZB5_MAX_LENGTH_NAME),
                    "W_0_m3": evaluation.point.metrics.get("W_0_m3"),
                    "W_pm_max_m3": evaluation.point.metrics.get(
                        ZB5_VOLUME_CRITERION_NAME
                    ),
                    "W_pm_max_temperature_C": evaluation.point.metrics.get(
                        ZB5_VOLUME_MAX_TEMPERATURE_NAME
                    ),
                }
            )
            rows.append(row)
        return rows

    def summary(self) -> dict[str, Any]:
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
            names = result.powder_names
            category_rows[label] = evaluation.to_row(
                names[0],
                names[1],
                True,
                component_names=names,
            )
        return {
            "criterion": ZB5_CRITERION_NAME,
            "formula": ZB5_CRITERION_FORMULA,
            "volume_formula": "W_pm(T) = W_0_m3 + S_m2 * l_m(T)",
            "chamber_volume_formula": "W_0_m3 = q * (omega/q) / Delta",
            "bore_area_formula": "S_m2 = pi * n_S * d^2 / 4",
            "criterion_units": "m3",
            "diagnostic_fields": [
                "J_T_length",
                "L_max_m",
                "L_max_temperature_C",
                "W_0_m3",
                "W_pm_max_m3",
                "W_pm_max_temperature_C",
            ],
            "temperatures_C": list(ZB5_TEMPERATURES_C),
            "config": self.config.to_dict(),
            "top_powders": list(self.screening.top_powders),
            "screening_count": len(self.screening.results),
            "single_results_count": len(self.single_results),
            "single_full_grid_count": len(self.single_results),
            "final_single_results_count": len(self.final_single_results),
            "single_precision_grid_count": len(self.precision_single_results),
            "pair_screening_count": len(self.pair_screening_results),
            "candidate_pairs_count": len(self.candidate_pairs),
            "ranked_pairs_count": sum(
                item.selection_source == "ranked" for item in self.pair_screening_results
            ),
            "random_pairs_count": sum(
                item.selection_source == "random" for item in self.pair_screening_results
            ),
            "fast_pairs_count": len(self.fast_pair_results),
            "final_pairs_count": len(self.final_pair_results),
            "triplet_screening_count": len(self.triplet_screening_results),
            "candidate_triplets_count": len(self.candidate_triplets),
            "pair_screening_probes_per_candidate": len(
                _screening_pair_vectors(_screening_config(self.config))
            ),
            "triplet_screening_probes_per_candidate": len(
                _screening_triplet_vectors(_screening_config(self.config))
            ),
            "ranked_triplets_count": sum(
                item.selection_source == "ranked" for item in self.triplet_screening_results
            ),
            "random_triplets_count": sum(
                item.selection_source == "random" for item in self.triplet_screening_results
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
class ZB5PrecisionRefinementResult:
    """Результат локального уточнения одного кандидата по критерию Z_B5."""

    category: str
    source_rank: int
    source_result: ZB5OptimizationResult
    coarse_evaluation: InverseEvaluation
    refined_evaluation: InverseEvaluation
    evaluations: list[InverseEvaluation]
    delta_window: tuple[float, float]
    charge_ratio_window: tuple[float, float]
    execution_time_s: float

    def to_row(self) -> dict[str, Any]:
        """Сериализовать coarse/refined-параметры и диагностические поля."""
        names = self.source_result.powder_names
        row = self.refined_evaluation.to_row(
            names[0], names[1], True, component_names=names
        )
        row.update(
            {
                "precision_category": self.category,
                "precision_source_rank": self.source_rank,
                "coarse_Delta_kg_m3": self.coarse_evaluation.delta_kg_m3,
                "coarse_omega_over_q": self.coarse_evaluation.charge_ratio,
                "coarse_Z_B5": self.coarse_evaluation.point.metrics.get(ZB5_CRITERION_NAME),
                "coarse_J_T_length": self.coarse_evaluation.point.metrics.get(
                    ZB5_LENGTH_CRITERION_NAME
                ),
                "coarse_W_pm_max_m3": self.coarse_evaluation.point.metrics.get(
                    ZB5_VOLUME_CRITERION_NAME
                ),
                "refined_Delta_kg_m3": self.refined_evaluation.delta_kg_m3,
                "refined_omega_over_q": self.refined_evaluation.charge_ratio,
                "refined_Z_B5": self.refined_evaluation.point.metrics.get(ZB5_CRITERION_NAME),
                "refined_J_T_length": self.refined_evaluation.point.metrics.get(
                    ZB5_LENGTH_CRITERION_NAME
                ),
                "refined_W_pm_max_m3": self.refined_evaluation.point.metrics.get(
                    ZB5_VOLUME_CRITERION_NAME
                ),
                "coarse_feasible": self.coarse_evaluation.point.feasible,
                "refined_feasible": self.refined_evaluation.point.feasible,
                "precision_evaluations_count": len(self.evaluations),
                "precision_delta_window": list(self.delta_window),
                "precision_charge_ratio_window": list(self.charge_ratio_window),
                "precision_execution_time_s": self.execution_time_s,
                "precision_refined": True,
            }
        )
        return row


def _run_zb5_stage(
    compositions: Sequence[Sequence[str]],
    stage: str,
    runner: Callable[[int, tuple[str, ...]], ZB5OptimizationResult],
    workers: int,
    progress_callback: ProgressCallback | None,
) -> list[ZB5OptimizationResult]:
    normalized = [tuple(item) for item in compositions]
    _notify_progress(progress_callback, stage, 0, len(normalized), {})
    if not normalized:
        return []
    results: list[ZB5OptimizationResult | None] = [None] * len(normalized)
    with ThreadPoolExecutor(max_workers=min(max(1, workers), len(normalized))) as pool:
        future_to_index = {
            pool.submit(runner, index, composition): index
            for index, composition in enumerate(normalized)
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
                    "best_z_b5": best.point.metrics.get(ZB5_CRITERION_NAME),
                },
            )
    return [item for item in results if item is not None]


def run_all_zb5_compositions(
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
    final_pair_limit: int = 60,
    final_triplet_limit: int = 200,
    single_final_top: int = DEFAULT_SINGLE_FINAL_TOP,
    single_final_stride: int = DEFAULT_SINGLE_FINAL_STRIDE,
    pair_powder_stride: int = DEFAULT_PAIR_POWDER_STRIDE,
    pair_final_top: int = DEFAULT_PAIR_FINAL_TOP,
    pair_final_stride: int = DEFAULT_PAIR_FINAL_STRIDE,
    triplet_final_top: int = DEFAULT_TRIPLET_FINAL_TOP,
    triplet_final_stride: int = DEFAULT_TRIPLET_FINAL_STRIDE,
    precision_top_per_category: int = PRECISION_TOP_PER_CATEGORY,
    progress_callback: ProgressCallback | None = None,
) -> ZB5BatchResult:
    """Выполнить полный пакетный поиск по критерию Z_B5.

    Для чистых порохов выполняется полный перебор базовой сетки 27x15, после
    чего пять лучших составов уточняются полным перебором локальной сетки с
    шагами Delta=1 кг/м³ и omega/q=0,002. Парные и тройные составы сохраняют
    прежний screening/DE/precision-конвейер.
    """
    config = config or InverseSearchConfig()
    config = _zb5_grid_config(config)
    config.validate()
    for value, label in (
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
    ):
        if not isinstance(value, int) or value <= 0:
            raise SensitivityInputError(f"{label} должен быть положительным целым числом")
    all_names = _validate_powders(powders if powders is not None else get_powder_names())
    started = time.perf_counter()
    stage_times: dict[str, float] = {}
    cache: dict[tuple[Any, ...], MixturePoint] = {}
    cache_lock = threading.Lock()
    owns_executor = config.workers > 1
    executor = ProcessPoolExecutor(max_workers=config.workers) if owns_executor else None
    try:
        fast_config = _screening_config(config)

        # 1. Полный перебор базовой сетки для всех выбранных чистых порошков.
        stage_started = time.perf_counter()
        single_names = list(all_names[: min(single_fast_limit, len(all_names))])
        singles = run_zb5_single_full_grid_powders(
            single_names,
            all_names,
            config,
            executor=executor,
            cache=cache,
            cache_lock=cache_lock,
            progress_callback=progress_callback,
        )
        stage_times["single_full_grid"] = time.perf_counter() - stage_started

        ranked_singles = _rank_optimization_results(singles)
        selected_singles = [
            (rank, "top", result)
            for rank, result in ranked_singles[
                : min(single_final_top, len(ranked_singles))
            ]
        ]
        for rank, source, result in selected_singles:
            setattr(result, "batch_rank", rank)
            setattr(result, "selection_source", source)
            setattr(result, "selected_for_final", True)
        final_config = replace(config, alpha_step=ALPHA_FINAL_STEP)

        # 2. Полный перебор точной локальной сетки лучших чистых составов.
        stage_started = time.perf_counter()
        final_singles, precision_single = _refine_top_zb5_single_full_grid_results(
            [result for _, _, result in selected_singles],
            top_n=len(selected_singles),
            executor=executor,
            cache=cache,
            cache_lock=cache_lock,
            workers=config.workers,
            progress_callback=progress_callback,
        )
        for metadata, result in zip(selected_singles, final_singles):
            rank, source, _ = metadata
            setattr(result, "batch_rank", rank)
            setattr(result, "selection_source", source)
            setattr(result, "selected_for_final", True)
        stage_times["single_precision_grid"] = time.perf_counter() - stage_started

        ranked_powder_names = [result.powder_a for _, result in ranked_singles]
        selected_powders = _select_every_fourth_powder(
            ranked_powder_names,
            pair_powder_stride,
        )[:screen_top_n]
        if len(selected_powders) < min(2, len(ranked_powder_names)):
            selected_powders = tuple(ranked_powder_names[:screen_top_n])
        if len(selected_powders) < 2:
            raise SensitivityInputError("Для парного Z_B5-поиска нужны минимум два порошка")
        screening = _zb5_screening_from_fast_results(
            all_names,
            singles,
            selected_powders,
            stage_times["single_full_grid"],
        )

        # 3. Предварительная оценка полного набора пар выбранных порошков.
        pairs = list(combinations(screening.top_powders, 2))[:fast_pair_limit]
        stage_started = time.perf_counter()

        def fast_pair(index: int, names: tuple[str, ...]) -> ZB5OptimizationResult:
            return run_zb5_optimization(
                names,
                replace(fast_config, seed=config.seed + index),
                executor=executor,
                cache=cache,
                cache_lock=cache_lock,
            )

        fast_pairs = _run_zb5_composition_stage(
            pairs,
            "zb5_fast_pairs",
            fast_pair,
            config.workers,
            progress_callback,
        )
        stage_times["pair_fast"] = time.perf_counter() - stage_started
        pair_screening_results = _zb5_composition_ranking_from_fast_results(fast_pairs)
        ranked_pairs = _rank_optimization_results(fast_pairs)
        selected_pairs = _select_top_and_stride(
            ranked_pairs,
            pair_final_top,
            pair_final_stride,
        )[: min(final_pair_limit, len(ranked_pairs))]
        final_pairs_with_scores = [
            (_result_component_names(result), rank, source)
            for rank, source, result in selected_pairs
        ]
        stage_started = time.perf_counter()

        def final_pair(index: int, names: tuple[str, ...]) -> ZB5OptimizationResult:
            return run_zb5_optimization(
                names,
                replace(final_config, seed=config.seed + 10_000 + index),
                executor=executor,
                cache=cache,
                cache_lock=cache_lock,
            )

        final_pairs = _run_zb5_composition_stage(
            [item[0] for item in final_pairs_with_scores],
            "zb5_final_pairs",
            final_pair,
            config.workers,
            progress_callback,
        )
        for metadata, result in zip(final_pairs_with_scores, final_pairs):
            _, rank, source = metadata
            setattr(result, "batch_rank", rank)
            setattr(result, "selection_source", source)
            setattr(result, "selected_for_final", True)
        stage_times["pair_final"] = time.perf_counter() - stage_started

        # 4. Предварительная оценка полного набора троек выбранных порошков.
        triplets = list(combinations(screening.top_powders, 3))[:fast_triplet_limit]
        stage_started = time.perf_counter()

        def fast_triplet(index: int, names: tuple[str, ...]) -> ZB5OptimizationResult:
            return run_zb5_optimization(
                names,
                replace(fast_config, seed=config.seed + 1_000 + index),
                executor=executor,
                cache=cache,
                cache_lock=cache_lock,
            )

        fast_triplets = _run_zb5_composition_stage(
            triplets,
            "zb5_fast_triplets",
            fast_triplet,
            config.workers,
            progress_callback,
        )
        stage_times["triplet_fast"] = time.perf_counter() - stage_started
        triplet_screening_results = _zb5_composition_ranking_from_fast_results(
            fast_triplets
        )
        ranked_triplets = _rank_optimization_results(fast_triplets)
        selected_triplets = _select_top_and_stride(
            ranked_triplets,
            triplet_final_top,
            triplet_final_stride,
        )[: min(final_triplet_limit, len(ranked_triplets))]
        final_triplets_with_scores = [
            (_result_component_names(result), rank, source)
            for rank, source, result in selected_triplets
        ]
        stage_started = time.perf_counter()

        def final_triplet(index: int, names: tuple[str, ...]) -> ZB5OptimizationResult:
            return run_zb5_optimization(
                names,
                replace(final_config, seed=config.seed + 20_000 + index),
                executor=executor,
                cache=cache,
                cache_lock=cache_lock,
            )

        final_triplets = _run_zb5_composition_stage(
            [item[0] for item in final_triplets_with_scores],
            "zb5_final_triplets",
            final_triplet,
            config.workers,
            progress_callback,
        )
        for metadata, result in zip(final_triplets_with_scores, final_triplets):
            _, rank, source = metadata
            setattr(result, "batch_rank", rank)
            setattr(result, "selection_source", source)
            setattr(result, "selected_for_final", True)
        stage_times["triplet_final"] = time.perf_counter() - stage_started

        # 5. Локальное уточнение top-N пар и троек. Для чистых составов
        # precision-перебор выполнен отдельной стадией выше.
        precision_started = time.perf_counter()
        precision_pair = _zb5_refine_top_category_results(
            final_pairs,
            2,
            "pair",
            top_n=precision_top_per_category,
            executor=executor,
            cache=cache,
            cache_lock=cache_lock,
            workers=config.workers,
            progress_callback=progress_callback,
        )
        precision_triplet = _zb5_refine_top_category_results(
            final_triplets,
            3,
            "triplet",
            top_n=precision_top_per_category,
            executor=executor,
            cache=cache,
            cache_lock=cache_lock,
            workers=config.workers,
            progress_callback=progress_callback,
        )
        stage_times["precision_pair_triplet"] = time.perf_counter() - precision_started
        stage_times["precision"] = (
            stage_times["single_precision_grid"]
            + stage_times["precision_pair_triplet"]
        )
        return ZB5BatchResult(
            config=config,
            screening=screening,
            single_results=singles,
            pair_screening_results=pair_screening_results,
            candidate_pairs=pairs,
            fast_pair_results=fast_pairs,
            final_pair_results=final_pairs,
            triplet_screening_results=triplet_screening_results,
            candidate_triplets=triplets,
            fast_triplet_results=fast_triplets,
            final_triplet_results=final_triplets,
            final_single_results=final_singles,
            cache_size=len(cache),
            execution_time_s=time.perf_counter() - started,
            precision_single_results=precision_single,
            precision_pair_results=precision_pair,
            precision_triplet_results=precision_triplet,
            stage_times_s=stage_times,
        )
    finally:
        if owns_executor and executor is not None:
            executor.shutdown(wait=True)


def _format_zb5_number(value: Any, spec: str = ".6g") -> str:
    return "—" if value is None else format(float(value), spec)


def format_zb5_summary_table(rows: Sequence[Mapping[str, Any]]) -> str:
    """Отформатировать финальную сводку температурного критерия."""
    if not rows:
        return "Финальная сводная таблица Z_B5: нет найденных решений."
    labels = {
        "single_component": "Одна компонента",
        "two_component": "Две компоненты",
        "three_component": "Три компоненты",
    }
    table: list[list[str]] = []
    for row in rows:
        names = [row.get("powder_a"), row.get("powder_b"), row.get("powder_c")]
        percentages = row.get("mass_percentages") or []
        composition = ", ".join(
            f"{name}={float(percent):.2f}%"
            for name, percent in zip(names, percentages)
            if name and float(percent) > 1e-12
        )
        table.append(
            [
                labels.get(str(row.get("summary_category")), str(row.get("summary_category"))),
                composition,
                _format_zb5_number(row.get("p_m_max_minus50_mpa"), ".3f"),
                _format_zb5_number(row.get("p_m_max_plus20_mpa"), ".3f"),
                _format_zb5_number(row.get("p_m_max_plus50_mpa"), ".3f"),
                _format_zb5_number(row.get("l_m_minus50_m"), ".3f"),
                _format_zb5_number(row.get("l_m_plus20_m"), ".3f"),
                _format_zb5_number(row.get("l_m_plus50_m"), ".3f"),
                _format_zb5_number(row.get(ZB5_LENGTH_CRITERION_NAME), ".6g"),
                _format_zb5_number(row.get(ZB5_MAX_LENGTH_NAME), ".3f"),
                _format_zb5_number(row.get(ZB5_VOLUME_CRITERION_NAME), ".6g"),
                _format_zb5_number(row.get(ZB5_VOLUME_MAX_TEMPERATURE_NAME), ".1f"),
                _format_zb5_number(row.get(ZB5_CRITERION_NAME), ".6g"),
                "да" if row.get("selected_feasible") else "нет",
            ]
        )
    headers = [
        "Категория",
        "Состав, массовые %",
        "p_m_max −50, МПа",
        "p_m_max +20, МПа",
        "p_m_max +50, МПа",
        "l_m −50, м",
        "l_m +20, м",
        "l_m +50, м",
        "J_T^(L)",
        "L_max, м",
        "W_pm,max, м³",
        "T(W_pm,max), °C",
        "Z_B5",
        "Допустимо",
    ]
    widths = [max(len(headers[i]), *(len(row[i]) for row in table)) for i in range(len(headers))]
    separator = "+-" + "-+-".join("-" * width for width in widths) + "-+"
    lines = ["Финальная сводная таблица Z_B5:", separator]
    lines.append("| " + " | ".join(header.ljust(width) for header, width in zip(headers, widths)) + " |")
    lines.append(separator)
    for row in table:
        lines.append("| " + " | ".join(value.ljust(width) for value, width in zip(row, widths)) + " |")
    lines.append(separator)
    return "\n".join(lines)


def _build_zb5_map_rows(
    result: ZB5OptimizationResult | ZB5SingleOptimizationResult,
    evaluation: InverseEvaluation,
    cache: dict[tuple[Any, ...], MixturePoint],
    executor: Executor | None,
    *,
    map_stage: str = "de",
) -> list[dict[str, Any]]:
    names = result.powder_names
    fractions = tuple(evaluation.fractions or evaluation.point.fractions)
    vectors: list[tuple[float, ...]] = []
    for delta_index in range(len(result.config.delta_values)):
        for ratio_index in range(len(result.config.charge_ratio_values)):
            if len(names) == 2:
                vectors.append((float(delta_index), float(ratio_index), fractions[0]))
            else:
                vectors.append((float(delta_index), float(ratio_index), fractions[0], fractions[1]))
    evaluations = _evaluate_zb5_vectors(
        vectors,
        names,
        result.config,
        cache,
        executor,
        generation=evaluation.generation,
        source="zb5_final_map",
        cache_lock=threading.Lock(),
    )
    rows: list[dict[str, Any]] = []
    for item in evaluations:
        row = item.to_row(names[0], names[1], component_names=names)
        row.update(
            {
                "criterion": ZB5_CRITERION_NAME,
                "criterion_Z_B5": item.point.metrics.get(ZB5_CRITERION_NAME),
                "criterion_J_T_length": item.point.metrics.get(ZB5_LENGTH_CRITERION_NAME),
                "criterion_L_max_m": item.point.metrics.get(ZB5_MAX_LENGTH_NAME),
                "criterion_W_pm_max_m3": item.point.metrics.get(ZB5_VOLUME_CRITERION_NAME),
                "criterion_W_pm_max_temperature_C": item.point.metrics.get(
                    ZB5_VOLUME_MAX_TEMPERATURE_NAME
                ),
                "map_stage": map_stage,
            }
        )
        rows.append(row)
    return rows


def _build_zb5_precision_map_rows(
    refinement: ZB5PrecisionRefinementResult,
) -> list[dict[str, Any]]:
    """Сериализовать уже рассчитанные точки precision-карты Z_B5."""
    names = refinement.source_result.powder_names
    rows: list[dict[str, Any]] = []
    for item in refinement.evaluations:
        row = item.to_row(names[0], names[1], component_names=names)
        row.update(
            {
                "criterion": ZB5_CRITERION_NAME,
                "criterion_Z_B5": item.point.metrics.get(ZB5_CRITERION_NAME),
                "criterion_J_T_length": item.point.metrics.get(ZB5_LENGTH_CRITERION_NAME),
                "criterion_L_max_m": item.point.metrics.get(ZB5_MAX_LENGTH_NAME),
                "criterion_W_pm_max_m3": item.point.metrics.get(ZB5_VOLUME_CRITERION_NAME),
                "criterion_W_pm_max_temperature_C": item.point.metrics.get(
                    ZB5_VOLUME_MAX_TEMPERATURE_NAME
                ),
                "map_stage": "precision",
                "precision_source_rank": refinement.source_rank,
            }
        )
        rows.append(row)
    return rows


def _plot_zb5_map(
    rows: Sequence[Mapping[str, Any]],
    evaluation: InverseEvaluation,
    category: str,
    graphs_dir: Path,
    filename: str,
    title_suffix: str,
) -> None:
    """Построить одну карту критерия Z_B5."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MultipleLocator

    points = [row for row in rows if row.get("criterion_Z_B5") is not None]
    values = [
        row["criterion_Z_B5"]
        for row in points
        if row.get("feasible") is True
    ] or [row["criterion_Z_B5"] for row in points]
    vmin, vmax = (min(values), max(values)) if values else (0.0, 1.0)
    if math.isclose(vmin, vmax):
        vmax = vmin + 1e-9
    feasible_points = [row for row in points if row.get("feasible") is True]
    infeasible_points = [row for row in points if row.get("feasible") is not True]
    figure, axis = plt.subplots(figsize=(9, 6))
    if infeasible_points:
        axis.scatter(
            [row["Delta_kg_m3"] for row in infeasible_points],
            [row["omega_over_q"] for row in infeasible_points],
            color="#bdbdbd",
            edgecolors="#666666",
            marker="s",
            s=180,
            alpha=0.65,
            label="Недопустимые точки",
        )
    plotted_points = feasible_points or points
    artist = axis.scatter(
        [row["Delta_kg_m3"] for row in plotted_points],
        [row["omega_over_q"] for row in plotted_points],
        c=[row["criterion_Z_B5"] for row in plotted_points],
        cmap="viridis",
        vmin=vmin,
        vmax=vmax,
        marker="s",
        s=180,
        label="Допустимые точки" if feasible_points else "Расчётные точки",
    )
    axis.scatter(
        [evaluation.delta_kg_m3],
        [evaluation.charge_ratio],
        marker="*",
        s=280,
        color="#d62728",
        edgecolors="black",
        zorder=5,
    )
    fractions = evaluation.fractions or evaluation.point.fractions
    composition = ", ".join(
        f"{name}: {100.0 * fraction:.2f}%"
        for name, fraction in zip(evaluation.point.component_names, fractions)
        if fraction > 1e-12
    )
    axis.set_title(f"Z_B5: {category} ({title_suffix})\n{composition}")
    axis.set_xlabel(r"$\Delta$, кг/м³")
    axis.set_ylabel(r"$\omega/q$")
    axis.xaxis.set_major_locator(MultipleLocator(ZB5_GRAPH_DELTA_TICK_KG_M3))
    axis.yaxis.set_major_locator(MultipleLocator(ZB5_GRAPH_OMEGA_OVER_Q_TICK))
    axis.grid(True, linestyle=":", alpha=0.5)
    figure.colorbar(artist, ax=axis, label=r"$Z_{B5}$, м³")
    axis.legend(loc="best")
    figure.tight_layout()
    figure.savefig(graphs_dir / filename, dpi=180)
    plt.close(figure)


def _save_zb5_maps(
    result: ZB5BatchResult,
    graphs_dir: Path,
    tables_dir: Path,
    progress_callback: ProgressCallback | None = None,
) -> None:
    precision_groups = {
        1: result.precision_single_results,
        2: result.precision_pair_results,
        3: result.precision_triplet_results,
    }
    selected: list[tuple[int, ZB5PrecisionRefinementResult]] = []
    for count, refinements in precision_groups.items():
        if refinements:
            best = min(
                refinements,
                key=lambda item: (
                    not item.refined_evaluation.point.feasible,
                    item.refined_evaluation.score,
                ),
            )
            selected.append((count, best))

    _notify_progress(progress_callback, "zb5_maps", 0, len(selected) * 2, {})
    if not selected:
        return
    if result.single_results:
        cache = result.single_results[0].evaluation_cache
    elif result.final_pair_results:
        cache = result.final_pair_results[0].evaluation_cache
    else:
        cache = result.final_triplet_results[0].evaluation_cache
    executor = (
        ProcessPoolExecutor(max_workers=result.config.workers)
        if result.config.workers > 1
        else None
    )
    coarse_maps: list[tuple[int, str, InverseEvaluation, list[dict[str, Any]]]] = []
    precision_maps: list[tuple[int, str, InverseEvaluation, list[dict[str, Any]]]] = []
    try:
        for count, refinement in selected:
            category = {
                1: "single_component",
                2: "two_component",
                3: "three_component",
            }[count]
            coarse_title = (
                "полный перебор базовой сетки"
                if count == 1
                else "подробная DE"
            )
            coarse_rows = _build_zb5_map_rows(
                refinement.source_result,
                refinement.coarse_evaluation,
                cache,
                executor,
                map_stage="de",
            )
            coarse_maps.append(
                (count, category, refinement.coarse_evaluation, coarse_rows)
            )
            _notify_progress(
                progress_callback,
                "zb5_maps",
                len(coarse_maps) + len(precision_maps),
                len(selected) * 2,
                {"map_stage": "de", "best_z_b5": refinement.coarse_evaluation.point.metrics.get(ZB5_CRITERION_NAME)},
            )
            precision_rows = _build_zb5_precision_map_rows(refinement)
            precision_maps.append(
                (count, category, refinement.refined_evaluation, precision_rows)
            )
            _notify_progress(
                progress_callback,
                "zb5_maps",
                len(coarse_maps) + len(precision_maps),
                len(selected) * 2,
                {"map_stage": "precision", "best_z_b5": refinement.refined_evaluation.point.metrics.get(ZB5_CRITERION_NAME)},
            )
    finally:
        if executor is not None:
            executor.shutdown(wait=True)

    _write_csv(
        tables_dir / "best_Z_B5_maps.csv",
        [row for _, _, _, rows in coarse_maps for row in rows],
    )
    _write_csv(
        tables_dir / "precision_Z_B5_maps.csv",
        [row for _, _, _, rows in precision_maps for row in rows],
    )
    for coarse, precision in zip(coarse_maps, precision_maps):
        _, category, coarse_evaluation, coarse_rows = coarse
        _, _, precision_evaluation, precision_rows = precision
        _plot_zb5_map(
            coarse_rows,
            coarse_evaluation,
            category,
                graphs_dir,
                f"best_{category}_Z_B5_de_map.png",
                coarse_title,
            )
        _plot_zb5_map(
            precision_rows,
            precision_evaluation,
            category,
            graphs_dir,
            f"best_{category}_Z_B5_precision_map.png",
            "precision-уточнение",
        )


def save_zb5_batch(
    result: ZB5BatchResult,
    output_root: Path = ZB5_RESULTS_ROOT,
    progress_callback: ProgressCallback | None = None,
) -> Path:
    """Сохранить Fast/Final/precision batch Z_B5 и шесть карт."""
    tables_dir = output_root / "Tables"
    graphs_dir = output_root / "Graphs"
    other_dir = output_root / "Other"
    for directory in (tables_dir, graphs_dir, other_dir):
        directory.mkdir(parents=True, exist_ok=True)
    for stale_name in (
        "best_single_component_Z_B5_map.png",
        "best_two_component_Z_B5_map.png",
        "best_three_component_Z_B5_map.png",
    ):
        (graphs_dir / stale_name).unlink(missing_ok=True)
    _write_csv(tables_dir / "powder_screening_Z_B5.csv", [item.to_row(index) for index, item in enumerate(result.screening.results, 1)])
    powder_rows = [
        item.to_row(index) for index, item in enumerate(result.screening.results, 1)
    ]
    _write_csv(tables_dir / "powder_full_grid_results_Z_B5.csv", powder_rows)
    _write_csv(tables_dir / "powder_fast_results_Z_B5.csv", powder_rows)
    single_full_grid_rows = [
        _zb5_result_row(item, "single_full_grid") for item in result.single_results
    ]
    _write_csv(
        tables_dir / "single_full_grid_results_Z_B5.csv",
        single_full_grid_rows,
    )
    # Историческое имя оставлено как alias для внешних потребителей.
    _write_csv(tables_dir / "single_fast_results_Z_B5.csv", single_full_grid_rows)
    _write_csv(
        tables_dir / "single_component_results_Z_B5.csv",
        [
            _zb5_result_row(item, "single_precision_grid")
            for item in result.final_single_results
        ],
    )
    _write_csv(
        tables_dir / "pair_screening_Z_B5.csv",
        [item.to_row() for item in result.pair_screening_results],
    )
    _write_csv(
        tables_dir / "pair_ranking_Z_B5.csv",
        [item.to_row() for item in result.pair_screening_results],
    )
    _write_csv(tables_dir / "pair_fast_results_Z_B5.csv", [_zb5_result_row(item, "fast_pair") for item in result.fast_pair_results])
    _write_csv(tables_dir / "fast_pair_results_Z_B5.csv", [_zb5_result_row(item, "fast_pair") for item in result.fast_pair_results])
    _write_csv(tables_dir / "final_pair_results_Z_B5.csv", [_zb5_result_row(item, "final_pair") for item in result.final_pair_results])
    _write_csv(
        tables_dir / "triplet_screening_Z_B5.csv",
        [item.to_row() for item in result.triplet_screening_results],
    )
    _write_csv(tables_dir / "triplet_ranking_Z_B5.csv", [item.to_row() for item in result.triplet_screening_results])
    _write_csv(tables_dir / "triplet_fast_results_Z_B5.csv", [_zb5_result_row(item, "fast_triplet") for item in result.fast_triplet_results])
    _write_csv(tables_dir / "fast_triplet_results_Z_B5.csv", [_zb5_result_row(item, "fast_triplet") for item in result.fast_triplet_results])
    _write_csv(tables_dir / "final_triplet_results_Z_B5.csv", [_zb5_result_row(item, "final_triplet") for item in result.final_triplet_results])
    precision_results = (
        result.precision_single_results
        + result.precision_pair_results
        + result.precision_triplet_results
    )
    _write_csv(
        tables_dir / "precision_refinement_results_Z_B5.csv",
        [item.to_row() for item in precision_results],
    )
    _write_csv(
        tables_dir / "precision_best_results_Z_B5.csv",
        [
            min(group, key=lambda item: item.refined_evaluation.score).to_row()
            for group in (
                result.precision_single_results,
                result.precision_pair_results,
                result.precision_triplet_results,
            )
            if group
        ],
    )
    _write_csv(tables_dir / "final_summary_Z_B5.csv", result.final_summary_rows())
    _write_json(other_dir / "Z_B5_summary.json", result.summary())
    _write_json(
        other_dir / "Z_B5_metadata.json",
        {
            "criterion": ZB5_CRITERION_NAME,
            "formula": ZB5_CRITERION_FORMULA,
            "volume_formula": "W_pm(T) = W_0_m3 + S_m2 * l_m(T)",
            "chamber_volume_formula": "W_0_m3 = q * (omega/q) / Delta",
            "bore_area_formula": "S_m2 = pi * n_S * d^2 / 4",
            "criterion_units": "m3",
            "diagnostic_fields": [
                "J_T_length",
                "L_max_m",
                "L_max_temperature_C",
                "W_0_m3",
                "W_pm_max_m3",
                "W_pm_max_temperature_C",
            ],
            "temperatures_C": list(ZB5_TEMPERATURES_C),
            "platform": platform.platform(),
            "python_version": sys.version,
            "physics": result.config.physics.to_dict(),
            "config": result.config.to_dict(),
            "algorithm_version": ZB5_ALGORITHM_VERSION,
            "log_format_version": ZB5_LOG_FORMAT_VERSION,
            "single_full_grid_count": len(result.single_results),
            "single_precision_grid_count": len(result.precision_single_results),
            "selected_powders_count": len(result.screening.top_powders),
            "fast_pair_count": len(result.fast_pair_results),
            "final_pair_count": len(result.final_pair_results),
            "fast_triplet_count": len(result.fast_triplet_results),
            "final_triplet_count": len(result.final_triplet_results),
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
        },
    )
    (other_dir / "Z_B5_run.log").write_text(
        "\n".join(
            [
                f"algorithm_version={ZB5_ALGORITHM_VERSION}",
                f"log_format_version={ZB5_LOG_FORMAT_VERSION}",
                f"criterion={ZB5_CRITERION_NAME}",
                f"formula={ZB5_CRITERION_FORMULA}",
                "volume_formula=W_pm(T)=W_0_m3+S_m2*l_m(T)",
                "chamber_volume_formula=W_0_m3=q*(omega/q)/Delta",
                "bore_area_formula=S_m2=pi*n_S*d^2/4",
                "criterion_units=m3",
                "diagnostic_fields=J_T_length,L_max_m,L_max_temperature_C,W_0_m3,W_pm_max_m3,W_pm_max_temperature_C",
                f"temperatures_C={ZB5_TEMPERATURES_C}",
                f"delta_range_kg_m3=({ZB5_DELTA_MIN_KG_M3}, {ZB5_DELTA_MAX_KG_M3})",
                f"delta_step_kg_m3={ZB5_DELTA_STEP_KG_M3}",
                f"charge_ratio_range=({ZB5_OMEGA_OVER_Q_MIN}, {ZB5_OMEGA_OVER_Q_MAX})",
                f"charge_ratio_step={ZB5_OMEGA_OVER_Q_STEP}",
                f"preliminary_powder_evaluations={len(result.screening.results)}",
                f"selected_powders={len(result.screening.top_powders)}",
                f"single_full_grid={len(result.single_results)}",
                f"single_precision_grid={len(result.precision_single_results)}",
                f"preliminary_pair_evaluations={len(result.pair_screening_results)}",
                f"preliminary_pair_searches={len(result.fast_pair_results)}",
                f"evolutionary_pair_searches={len(result.final_pair_results)}",
                f"preliminary_triplet_evaluations={len(result.triplet_screening_results)}",
                f"preliminary_triplet_searches={len(result.fast_triplet_results)}",
                f"evolutionary_triplet_searches={len(result.final_triplet_results)}",
                f"local_refinement_single_results={len(result.precision_single_results)}",
                f"local_refinement_pair_results={len(result.precision_pair_results)}",
                f"local_refinement_triplet_results={len(result.precision_triplet_results)}",
                f"precision_delta_step_kg_m3={PRECISION_DELTA_STEP_KG_M3}",
                f"precision_omega_over_q_step={PRECISION_CHARGE_RATIO_STEP}",
                f"single_coarse_grid_points={len(result.single_results[0].evaluations) if result.single_results else 0}",
                f"single_precision_grid_points={len(result.precision_single_results[0].evaluations) if result.precision_single_results else 0}",
                f"single_final_top={DEFAULT_SINGLE_FINAL_TOP}",
                f"single_final_stride={DEFAULT_SINGLE_FINAL_STRIDE}",
                f"pair_powder_stride={DEFAULT_PAIR_POWDER_STRIDE}",
                f"pair_final_top={DEFAULT_PAIR_FINAL_TOP}",
                f"pair_final_stride={DEFAULT_PAIR_FINAL_STRIDE}",
                f"triplet_final_top={DEFAULT_TRIPLET_FINAL_TOP}",
                f"triplet_final_stride={DEFAULT_TRIPLET_FINAL_STRIDE}",
                f"single_full_grid_time_s={result.stage_times_s.get('single_full_grid', 0.0)}",
                f"single_precision_grid_time_s={result.stage_times_s.get('single_precision_grid', 0.0)}",
                f"preliminary_evaluation_pair_time_s={result.stage_times_s.get('pair_fast', 0.0)}",
                f"evolutionary_search_pair_time_s={result.stage_times_s.get('pair_final', 0.0)}",
                f"preliminary_evaluation_triplet_time_s={result.stage_times_s.get('triplet_fast', 0.0)}",
                f"evolutionary_search_triplet_time_s={result.stage_times_s.get('triplet_final', 0.0)}",
                f"local_refinement_time_s={result.stage_times_s.get('precision', 0.0)}",
                "single_full_grid_complete=true",
                "single_precision_grid_complete=true",
                "preliminary_evaluation_complete=true",
                "evolutionary_search_complete=true",
                "local_refinement_complete=true",
                f"cache_size={result.cache_size}",
                f"execution_time_s={result.execution_time_s}",
                *result.config.physics.log_lines(),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    _save_zb5_maps(result, graphs_dir, tables_dir, progress_callback)
    _notify_progress(progress_callback, "zb5_saving", 0, 1, {})
    _write_json(other_dir / "Z_B5_best.json", result.summary())
    _notify_progress(progress_callback, "zb5_saving", 1, 1, {})
    with (other_dir / "Z_B5_run.log").open("a", encoding="utf-8") as stream:
        stream.write(
            "maps_complete=true\n"
            "saving_complete=true\n"
            "run_complete=true\n"
        )
    return output_root


def _zb5_result_row(result: ZB5OptimizationResult, stage: str) -> dict[str, Any]:
    best = result.best_feasible or result.best_evaluation
    names = result.powder_names
    row = best.to_row(names[0], names[1], True, component_names=names)
    row.update(
        {
            "stage": stage,
            "stop_reason": result.stop_reason,
            "execution_time_s": result.execution_time_s,
            "evaluations_count": len(result.evaluations),
            "criterion": ZB5_CRITERION_NAME,
        }
    )
    for attribute in ("batch_rank", "selection_source", "selected_for_final"):
        if hasattr(result, attribute):
            row[attribute] = getattr(result, attribute)
    return row


def run_zb5_cli(args: argparse.Namespace) -> int:
    """Запустить CLI Z_B5 из ``main.py`` или отдельного файла."""
    from main import ConsoleProgressReporter

    progress = ConsoleProgressReporter()
    config = InverseSearchConfig(
        workers=args.workers,
        seed=args.seed,
        population_size=args.population,
        generations=args.generations,
        differential_weight=args.de_f,
        crossover_probability=args.de_cr,
    )
    print("Сценарий: обратная оптимизация по критерию температурной независимости")
    print(
        "Критерий: Z_B5=J_T_length*W_pm_max, "
        "где J_T_length=max_T |(l_m(T)-l_m(+20))/l_m(+20)|; минимум, м³"
    )
    print("Температуры: -50 °C / +20 °C / +50 °C")
    print(
        "Сетка температурного критерия: "
        f"Delta={ZB5_DELTA_MIN_KG_M3:g}...{ZB5_DELTA_MAX_KG_M3:g} кг/м³, "
        f"шаг Delta={ZB5_DELTA_STEP_KG_M3:g}, "
        f"omega/q={ZB5_OMEGA_OVER_Q_MIN:g}...{ZB5_OMEGA_OVER_Q_MAX:g}, "
        f"шаг omega/q={ZB5_OMEGA_OVER_Q_STEP:g}"
    )
    print(
        "Деления карт температурного критерия: "
        f"Delta={ZB5_GRAPH_DELTA_TICK_KG_M3:g} кг/м³, "
        f"omega/q={ZB5_GRAPH_OMEGA_OVER_Q_TICK:g}"
    )
    print(
        f"Полный перебор singles={args.single_fast_limit} (27x15); "
        f"pairs={args.fast_pair_limit}, triplets={args.fast_triplet_limit}; "
        f"точный перебор singles top={args.single_final_top}; "
        f"эволюционный поиск пар top/stride={args.pair_final_top}/{args.pair_final_stride}, "
        f"triplets top/stride={args.triplet_final_top}/{args.triplet_final_stride}; "
        f"лимиты пар/троек={args.final_pair_limit}/{args.final_triplet_limit}; "
        f"локальное уточнение top/category={args.precision_top_per_category}"
    )
    batch = run_all_zb5_compositions(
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
        f"Точный перебор singles={len(batch.precision_single_results)}; "
        f"эволюционный поиск: pairs={len(batch.final_pair_results)}, "
        f"triplets={len(batch.final_triplet_results)}; "
        f"локальное уточнение pairs/triplets="
        f"{len(batch.precision_pair_results)}/"
        f"{len(batch.precision_triplet_results)}; cache={batch.cache_size}"
    )
    print(f"Общее время: {batch.execution_time_s:.3f} с")
    print(format_zb5_summary_table(batch.final_summary_rows()))
    if not args.no_save:
        output_root = args.output_root or ZB5_RESULTS_ROOT
        saved = save_zb5_batch(batch, output_root, progress_callback=progress)
        progress.finish()
        print(f"Результаты Z_B5 сохранены: {saved}")
    return 0


def _build_cli_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Обратная оптимизация по критерию J_T^(L) (режим inverse-z-b5)"
    )
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--population", type=int, default=16)
    parser.add_argument("--generations", type=int, default=40)
    parser.add_argument("--de-f", type=float, default=0.6)
    parser.add_argument("--de-cr", type=float, default=0.8)
    parser.add_argument("--screen-top-n", type=int, default=DEFAULT_SCREEN_TOP_POWDERS)
    parser.add_argument("--fast-pair-limit", type=int, default=DEFAULT_BATCH_PAIR_FAST_LIMIT)
    parser.add_argument(
        "--single-fast-limit",
        type=int,
        default=DEFAULT_BATCH_SINGLE_FAST_LIMIT,
        help="сколько чистых порошков направить на полный перебор сетки 27x15",
    )
    parser.add_argument("--fast-triplet-limit", type=int, default=DEFAULT_BATCH_TRIPLET_FAST_LIMIT)
    parser.add_argument("--pair-screen-ranked-limit", type=int, default=DEFAULT_PAIR_SCREEN_RANKED_LIMIT)
    parser.add_argument("--pair-screen-random-limit", type=int, default=DEFAULT_PAIR_SCREEN_RANDOM_LIMIT)
    parser.add_argument("--triplet-screen-ranked-limit", type=int, default=DEFAULT_TRIPLET_SCREEN_RANKED_LIMIT)
    parser.add_argument("--triplet-screen-random-limit", type=int, default=DEFAULT_TRIPLET_SCREEN_RANDOM_LIMIT)
    parser.add_argument("--final-pair-limit", type=int, default=60)
    parser.add_argument("--final-triplet-limit", type=int, default=200)
    parser.add_argument(
        "--single-final-top",
        type=int,
        default=DEFAULT_SINGLE_FINAL_TOP,
        help="число лучших чистых составов для полного точного перебора",
    )
    parser.add_argument(
        "--single-final-stride",
        type=int,
        default=DEFAULT_SINGLE_FINAL_STRIDE,
        help="сохранённый параметр совместимости; для singles не используется",
    )
    parser.add_argument("--pair-powder-stride", type=int, default=DEFAULT_PAIR_POWDER_STRIDE)
    parser.add_argument("--pair-final-top", type=int, default=DEFAULT_PAIR_FINAL_TOP)
    parser.add_argument("--pair-final-stride", type=int, default=DEFAULT_PAIR_FINAL_STRIDE)
    parser.add_argument("--triplet-final-top", type=int, default=DEFAULT_TRIPLET_FINAL_TOP)
    parser.add_argument("--triplet-final-stride", type=int, default=DEFAULT_TRIPLET_FINAL_STRIDE)
    parser.add_argument("--precision-top-per-category", type=int, default=PRECISION_TOP_PER_CATEGORY)
    parser.add_argument("--output-root", type=Path, default=None)
    parser.add_argument("--terminal-log", type=Path, default=None)
    parser.add_argument("--no-save", action="store_true")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Самостоятельная точка запуска Z_B5."""
    args = _build_cli_parser().parse_args(argv)
    if args.terminal_log is not None:
        from main import _terminal_log

        with _terminal_log(args.terminal_log):
            return run_zb5_cli(args)
    return run_zb5_cli(args)


if __name__ == "__main__":
    raise SystemExit(main())
