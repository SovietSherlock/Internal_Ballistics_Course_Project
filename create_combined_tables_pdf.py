"""Собрать основные CSV-таблицы курсового проекта в один PDF-отчёт.

Отчёт формируется без внешнего конвертера: таблицы рисуются через Matplotlib
на страницах A3 landscape. Все подписи и значения используют Times New Roman
размером 14 pt. Широкие CSV разбиваются на логические группы столбцов, чтобы
данные оставались читаемыми и при этом полностью попадали в PDF.
"""

from __future__ import annotations

import argparse
import csv
import textwrap
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.font_manager import FontProperties, fontManager


PROJECT_ROOT = Path(__file__).resolve().parent
RESULTS_ROOT = PROJECT_ROOT / "Results"
REFERENCE_CSV = RESULTS_ROOT / "Direct problem" / "Tables" / "Test" / "reference_comparison.csv"
LEGACY_WPM_CSV = RESULTS_ROOT / "Inverse problem" / "Tables" / "final_summary.csv"
WPM_CSV = RESULTS_ROOT / "Inverse problem" / "W_pm" / "Tables" / "final_summary.csv"
ZB5_CSV = RESULTS_ROOT / "Inverse problem" / "Z_B5" / "Tables" / "final_summary_Z_B5.csv"
DEFAULT_OUTPUT = RESULTS_ROOT / "Final report" / "combined_tables_report.pdf"

FONT_SIZE = 14
PAGE_SIZE_A3_LANDSCAPE = (16.535, 11.693)
TIMES_REGULAR = Path(r"C:\Windows\Fonts\times.ttf")
TIMES_BOLD = Path(r"C:\Windows\Fonts\timesbd.ttf")


@dataclass(frozen=True)
class CsvTable:
    """Загруженная таблица с исходными именами столбцов."""

    title: str
    description: str
    source: Path
    columns: tuple[str, ...]
    rows: tuple[dict[str, str], ...]


def _font(path: Path, *, bold: bool = False) -> FontProperties:
    """Загрузить Times New Roman из системного файла шрифта."""
    selected = path if path.exists() else Path()
    if selected.exists():
        fontManager.addfont(str(selected))
        return FontProperties(fname=str(selected), size=FONT_SIZE, weight="bold" if bold else "normal")
    return FontProperties(family="Times New Roman", size=FONT_SIZE, weight="bold" if bold else "normal")


REGULAR_FONT = _font(TIMES_REGULAR)
BOLD_FONT = _font(TIMES_BOLD, bold=True)


def _read_csv(path: Path, title: str, description: str) -> CsvTable:
    """Прочитать CSV в UTF-8 с сохранением порядка столбцов."""
    if not path.is_file():
        raise FileNotFoundError(f"Не найден CSV-файл: {path}")
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = tuple(reader.fieldnames or ())
        rows = tuple({column: row.get(column, "") for column in columns} for row in reader)
    if not columns:
        raise ValueError(f"CSV-файл не содержит заголовка: {path}")
    return CsvTable(title, description, path, columns, rows)


def _choose_wpm_csv() -> Path:
    """Выбрать новый W_pm-путь, а при его отсутствии — старый результат."""
    return WPM_CSV if WPM_CSV.is_file() else LEGACY_WPM_CSV


def load_tables() -> tuple[CsvTable, CsvTable, CsvTable]:
    """Загрузить три таблицы, включаемые в отчёт."""
    return (
        _read_csv(
            REFERENCE_CSV,
            "1. Сравнение с reference-расчётом",
            "Таблица проверяет соответствие прямого расчёта эталонным 1-D данным. "
            "Для каждой характеристики приведены ожидаемое и расчётное значения, "
            "абсолютное и относительное отклонения, а также прохождение допуска.",
        ),
        _read_csv(
            _choose_wpm_csv(),
            "2. Итоговая сводка обычной оптимизации W_pm",
            "Таблица содержит лучшие допустимые одно-, двух- и трёхкомпонентные "
            "составы, найденные обратной оптимизацией по критерию W_pm. "
            "Также приведены параметры точки, баллистические показатели при +20 и +50 °C, "
            "массовые доли и признаки выполнения ограничений.",
        ),
        _read_csv(
            ZB5_CSV,
            "3. Итоговая сводка оптимизации температурной независимости Z_B5",
            "Таблица содержит лучшие составы, найденные по критерию температурной "
            "независимости. Для каждой точки выполнены расчёты при −50, +20 и +50 °C; "
            "используется Z_B5 = (l_m_minus50 − l_m_plus50) / l_m_plus20, "
            "а оптимизируется его модуль |Z_B5|.",
        ),
    )


def _wrap(value: str, width: int = 24) -> str:
    """Перенести длинное значение на несколько строк без потери содержимого."""
    text = str(value).strip()
    if not text:
        return "—"
    return "\n".join(
        textwrap.wrap(
            text,
            width=width,
            break_long_words=True,
            break_on_hyphens=True,
            replace_whitespace=False,
        )
        or [text]
    )


def _column_groups(table: CsvTable) -> list[tuple[str, tuple[str, ...]]]:
    """Разбить широкую таблицу на читаемые логические группы столбцов."""
    columns = set(table.columns)
    if table.title.startswith("1."):
        return [("Все столбцы reference-сравнения", table.columns)]

    is_zb5 = table.title.startswith("3.")
    common = [
        "summary_category",
        "component_count",
        "components",
        "selected_feasible",
        "powder_a",
        "powder_b",
        "powder_c",
        "selected_result_type",
    ]
    search = [
        "Delta_kg_m3",
        "omega_over_q",
        "alpha",
        "score",
        "constraint_violation",
        "generation",
        "source",
        "best",
    ]
    if is_zb5:
        physics = [
            "v_mz_minus50_m_s",
            "v_mz_plus20_m_s",
            "v_mz_plus50_m_s",
            "l_m_minus50_m",
            "l_m_plus20_m",
            "l_m_plus50_m",
            "p_m_max_minus50_mpa",
            "p_m_max_plus20_mpa",
            "p_m_max_plus50_mpa",
            "eta_e_plus20",
        ]
        criterion = ["Z_B5", "abs_Z_B5", "W_pm_plus20_m3"]
        target_flags = [
            "target_reached_minus50",
            "target_reached_plus20",
            "target_reached_plus50",
        ]
    else:
        physics = [
            "v_mz_plus20_m_s",
            "v_mz_plus50_m_s",
            "l_m_plus20_m",
            "l_m_plus50_m",
            "p_m_max_plus20_mpa",
            "p_m_max_plus50_mpa",
            "eta_e_plus20",
            "W_pm_plus20_m3",
        ]
        criterion = []
        target_flags = ["target_reached_plus20", "target_reached_plus50"]
    constraints = [
        "status",
        "feasible",
        "diagnostics",
        *target_flags,
        "pressure_limit_passed",
        "muzzle_pressure_hot_limit_passed",
        "length_limit_passed",
        "burn_position_limit_passed",
    ]
    margins = [
        "pressure_margin_mpa",
        "muzzle_pressure_hot_margin_mpa",
        "length_margin_m",
        "burn_position_margin",
    ]
    component_12 = [
        "component_1",
        "alpha_1",
        "mass_percent_1",
        "omega_1_kg",
        "component_2",
        "alpha_2",
        "mass_percent_2",
        "omega_2_kg",
    ]
    component_3 = ["component_3", "alpha_3", "mass_percent_3", "omega_3_kg"]
    composition = ["mass_fractions", "mass_percentages"]
    groups = [
        ("Идентификация решения и состав", common),
        ("Параметры поиска и служебные поля", search),
        ("Баллистические показатели", physics),
    ]
    if criterion:
        groups.append(("Критерий температурной независимости", criterion))
    groups.extend(
        [
            ("Ограничения и достижение целевой скорости", constraints),
            ("Запасы до ограничений", margins),
            ("Массовые доли компонентов 1 и 2", component_12),
            ("Массовая доля компонента 3", component_3),
            ("Вектор массового состава", composition),
        ]
    )

    result: list[tuple[str, tuple[str, ...]]] = []
    used: set[str] = set()
    for caption, group in groups:
        selected = tuple(column for column in group if column in columns and column not in used)
        if selected:
            max_columns_per_page = 8
            chunks = [
                selected[index : index + max_columns_per_page]
                for index in range(0, len(selected), max_columns_per_page)
            ]
            for chunk_index, chunk in enumerate(chunks, start=1):
                chunk_caption = caption
                if len(chunks) > 1:
                    chunk_caption = f"{caption} (часть {chunk_index}/{len(chunks)})"
                result.append((chunk_caption, chunk))
            used.update(selected)
    remaining = tuple(column for column in table.columns if column not in used)
    if remaining:
        max_columns_per_page = 8
        chunks = [
            remaining[index : index + max_columns_per_page]
            for index in range(0, len(remaining), max_columns_per_page)
        ]
        for chunk_index, chunk in enumerate(chunks, start=1):
            caption = "Дополнительные столбцы исходной таблицы"
            if len(chunks) > 1:
                caption = f"{caption} (часть {chunk_index}/{len(chunks)})"
            result.append((caption, chunk))
    return result


def _column_widths(columns: Sequence[str], rows: Sequence[dict[str, str]]) -> list[float]:
    """Рассчитать относительные ширины столбцов по длине содержимого."""
    weights: list[float] = []
    for column in columns:
        longest = len(column)
        for row in rows:
            longest = max(longest, max((len(line) for line in str(row.get(column, "")).splitlines()), default=0))
        weights.append(float(min(max(longest, 8), 24)))
    total = sum(weights) or 1.0
    return [0.96 * weight / total for weight in weights]


def _draw_page_number(figure: plt.Figure, page_number: int) -> None:
    figure.text(
        0.96,
        0.025,
        f"Страница {page_number}",
        ha="right",
        va="bottom",
        fontproperties=REGULAR_FONT,
    )


def _render_table_page(
    pdf: PdfPages,
    table: CsvTable,
    group_caption: str,
    columns: Sequence[str],
    page_number: int,
) -> int:
    """Добавить одну страницу с группой столбцов таблицы."""
    figure = plt.figure(figsize=PAGE_SIZE_A3_LANDSCAPE)
    figure.text(0.04, 0.945, table.title, fontproperties=BOLD_FONT, va="top")
    figure.text(0.04, 0.905, group_caption, fontproperties=BOLD_FONT, va="top")
    figure.text(
        0.04,
        0.865,
        f"Источник: {table.source.relative_to(PROJECT_ROOT)}",
        fontproperties=REGULAR_FONT,
        va="top",
    )
    figure.text(0.04, 0.825, table.description, fontproperties=REGULAR_FONT, va="top", wrap=True)

    axis = figure.add_axes((0.035, 0.09, 0.93, 0.68))
    axis.axis("off")
    headers = [_wrap(column, 18) for column in columns]
    values = [[_wrap(row.get(column, ""), 24) for column in columns] for row in table.rows]
    rendered = axis.table(
        cellText=values,
        colLabels=headers,
        colWidths=_column_widths(columns, table.rows),
        cellLoc="left",
        colLoc="left",
        loc="upper left",
        bbox=(0, 0, 1, 1),
    )
    rendered.auto_set_font_size(False)
    rendered.set_fontsize(FONT_SIZE)
    rendered.scale(1.0, 1.55)
    for (row_index, column_index), cell in rendered.get_celld().items():
        cell.set_edgecolor("#555555")
        cell.set_linewidth(0.6)
        cell.PAD = 0.12
        if row_index == 0:
            cell.set_facecolor("#D9EAF7")
            cell.set_text_props(fontproperties=BOLD_FONT, va="center")
        else:
            if row_index % 2 == 0:
                cell.set_facecolor("#F5F5F5")
            cell.set_text_props(fontproperties=REGULAR_FONT, va="center")
    _draw_page_number(figure, page_number)
    pdf.savefig(figure, bbox_inches=None)
    plt.close(figure)
    return page_number + 1


def build_pdf(output_path: Path) -> Path:
    """Сформировать единый PDF и вернуть его путь."""
    tables = load_tables()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    matplotlib.rcParams["pdf.fonttype"] = 42
    matplotlib.rcParams["ps.fonttype"] = 42
    matplotlib.rcParams["axes.unicode_minus"] = False
    with PdfPages(output_path) as pdf:
        metadata = pdf.infodict()
        metadata["Title"] = "Сводные таблицы расчётов внутренней баллистики"
        metadata["Author"] = "Internal Ballistics Course Project"
        metadata["Subject"] = "reference_comparison, final_summary, final_summary_Z_B5"

        page_number = 1
        cover = plt.figure(figsize=PAGE_SIZE_A3_LANDSCAPE)
        cover.text(0.08, 0.82, "Сводные таблицы расчётов", fontproperties=BOLD_FONT, va="top")
        cover.text(
            0.08,
            0.75,
            "Внутренняя баллистика ствольных систем",
            fontproperties=REGULAR_FONT,
            va="top",
        )
        cover.text(
            0.08,
            0.65,
            "В отчёт включены три исходные CSV-таблицы: reference-сравнение прямой задачи, "
            "итоговая сводка оптимизации W_pm и итоговая сводка оптимизации Z_B5.",
            fontproperties=REGULAR_FONT,
            va="top",
            wrap=True,
        )
        cover.text(
            0.08,
            0.55,
            "Все таблицы разбиты на логические группы столбцов только для удобства чтения; "
            "значения исходных CSV сохранены полностью.",
            fontproperties=REGULAR_FONT,
            va="top",
            wrap=True,
        )
        cover.text(
            0.08,
            0.45,
            f"Дата формирования: {datetime.now():%d.%m.%Y %H:%M}",
            fontproperties=REGULAR_FONT,
            va="top",
        )
        _draw_page_number(cover, page_number)
        pdf.savefig(cover, bbox_inches=None)
        plt.close(cover)
        page_number += 1

        for table in tables:
            for caption, columns in _column_groups(table):
                page_number = _render_table_page(pdf, table, caption, columns, page_number)
    return output_path


def main(argv: Iterable[str] | None = None) -> int:
    """CLI формирования сводного PDF."""
    parser = argparse.ArgumentParser(description="Собрать CSV-таблицы проекта в единый PDF")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="путь итогового PDF")
    args = parser.parse_args(list(argv) if argv is not None else None)
    output = build_pdf(args.output)
    print(f"PDF сохранён: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
