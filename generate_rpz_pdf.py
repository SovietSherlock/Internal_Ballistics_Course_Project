"""Сборка итоговой расчётно-пояснительной записки в PDF.

Скрипт намеренно читает итоговые JSON/CSV и уже построенные изображения из
каталога ``Results``. Поэтому генерация отчёта не запускает оптимизацию и не
изменяет расчётные артефакты проекта.
"""

from __future__ import annotations

import csv
import base64
from io import BytesIO
import json
import math
import re
import tempfile
from pathlib import Path
from functools import lru_cache
from typing import Any, Iterable, Mapping, Sequence
from xml.sax.saxutils import escape as xml_escape

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pypdf import PdfReader, PdfWriter
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm, mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.graphics import renderPDF
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    Image,
    KeepTogether,
    PageBreak,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)
from reportlab.platypus.doctemplate import PageTemplate
from reportlab.platypus.tableofcontents import TableOfContents
from svglib.svglib import svg2rlg


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "РПЗ ВБ Барышев С.А.pdf"
BODY_OUTPUT = ROOT / ".rpz_body.pdf"
TITLE_PDF = ROOT / "Sources/Титульный лист.pdf"
ASSIGNMENT_PDF = ROOT / "Sources/Задание.pdf"
S = math.pi * 1.04 * 0.1524**2 / 4.0
Q = 43.56
TARGET = 700.0
TEMPERATURES = (-50.0, 20.0, 50.0)


def register_fonts() -> None:
    """Зарегистрировать шрифты Windows; при отсутствии использовать встроенные."""
    font_dir = Path(r"C:\Windows\Fonts")
    files = {
        "Times-Roman": font_dir / "times.ttf",
        "Times-Bold": font_dir / "timesbd.ttf",
        "Times-Italic": font_dir / "timesi.ttf",
        "Times-BoldItalic": font_dir / "timesbi.ttf",
        "Courier-New": font_dir / "cour.ttf",
    }
    for name, path in files.items():
        if path.exists():
            pdfmetrics.registerFont(TTFont(name, str(path)))


register_fonts()


def fnum(value: Any, digits: int = 3) -> str:
    """Форматировать число с десятичной запятой."""
    if value is None or value == "":
        return "—"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(number):
        return "—"
    return f"{number:.{digits}f}".replace(".", ",")


def fpercent(value: Any, digits: int = 2) -> str:
    if value is None or value == "":
        return "—"
    return f"{float(value):.{digits}f}".replace(".", ",") + " %"


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def load_best(criterion: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if criterion == "W_pm":
        payload = read_json(ROOT / "Results/Inverse problem/W_pm/Other/all_compositions_best.json")
    else:
        payload = read_json(ROOT / "Results/Inverse problem/Z_B5/Other/Z_B5_best.json")
    return payload["final_summary"], payload


def category_name(category: str) -> str:
    return {
        "single_component": "1-комп.",
        "two_component": "2-комп.",
        "three_component": "3-комп.",
    }[category]


def composition(row: Mapping[str, Any]) -> str:
    parts: list[str] = []
    for index in range(1, 10):
        name = row.get(f"component_{index}")
        fraction = row.get(f"mass_percent_{index}")
        if name and fraction is not None and float(fraction) > 1e-9:
            parts.append(f"{name} — {fnum(fraction, 1)} %")
    return "; ".join(parts)


def fractions(row: Mapping[str, Any]) -> list[float]:
    result = []
    for index in range(1, 10):
        value = row.get(f"alpha_{index}")
        if value is None:
            break
        result.append(float(value))
    return result


def w0(row: Mapping[str, Any]) -> float:
    return Q * float(row["omega_over_q"]) / float(row["Delta_kg_m3"])


def wpm(row: Mapping[str, Any], length: Any) -> float:
    return w0(row) + S * float(length)


def best_row(rows: Sequence[Mapping[str, Any]], category: str) -> Mapping[str, Any]:
    return next(row for row in rows if row["summary_category"] == category)


def best_by_metric(rows: Sequence[Mapping[str, Any]], metric: str) -> Mapping[str, Any]:
    """Вернуть строку с минимальным числовым значением заданной метрики."""
    return min(rows, key=lambda row: float(row[metric]))


def category_adjective(category: str) -> str:
    """Вернуть согласованное описание категории состава для текста отчёта."""
    return {
        "single_component": "однокомпонентное",
        "two_component": "двухкомпонентное",
        "three_component": "трёхкомпонентное",
    }[category]


matplotlib.rcParams.update({
    "mathtext.fontset": "stix",
    "mathtext.rm": "STIXGeneral",
    "mathtext.it": "STIXGeneral:italic",
    "mathtext.bf": "STIXGeneral:bold",
})


INLINE_MATH_SIZE = 14.0
_INLINE_MATH_SPECS: dict[str, tuple[Any, float, float]] = {}
_INLINE_IMAGE_PATHS: dict[str, str] = {}
_INLINE_MATH_COUNTER = 0
_INLINE_SPACER_DIR = Path(tempfile.gettempdir()) / "rpz_inline_math_spacers"
_INLINE_SPACER_BYTES = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4//8/AwAI/AL+p5qgoAAAAABJRU5ErkJggg=="
)


def normalize_math_formula(formula: str) -> str:
    r"""Нормализовать MathText для единого кегля основных символов.

    ``matplotlib`` по умолчанию набирает содержимое ``\frac`` в textstyle и
    автоматически уменьшает числитель и знаменатель. Для отчёта требуется
    типографика, совпадающая с отдельными формулами: ``\dfrac`` оставляет
    основные символы дроби размером 14 pt, а индексы и степени продолжает
    оформлять уменьшенным кеглем. ``\binom`` заменяется на эквивалентный
    display-style ``\genfrac``.
    """
    normalized = re.sub(r"\\frac(?![A-Za-z])", r"\\dfrac", formula)
    normalized = re.sub(
        r"\\binom\{([^{}]*)\}\{([^{}]*)\}",
        r"\\genfrac{(}{)}{0}{1}{\1}{\2}",
        normalized,
    )
    return normalized


@lru_cache(maxsize=128)
def math_drawing(formula: str, size: float) -> Any:
    """Сформировать векторную MathType-подобную запись формулы.

    Matplotlib MathText используется только как математический рендерер:
    результат сохраняется в SVG и преобразуется в объекты ReportLab через
    svglib, поэтому формула в PDF остаётся векторной, а не растровой.
    """
    figure = plt.figure(figsize=(8, 1), dpi=100)
    figure.text(
        0.01,
        0.05,
        f"${normalize_math_formula(formula)}$",
        fontsize=size,
        color="black",
        fontfamily="STIXGeneral",
    )
    buffer = BytesIO()
    try:
        figure.savefig(
            buffer,
            format="svg",
            transparent=True,
            bbox_inches="tight",
            pad_inches=0.02,
        )
    finally:
        plt.close(figure)
    buffer.seek(0)
    drawing = svg2rlg(BytesIO(buffer.getvalue()))
    if drawing is None:
        raise RuntimeError(f"Не удалось отрисовать формулу: {formula}")
    return drawing


def _register_inline_math(formula: str) -> str:
    """Зарегистрировать векторную inline-формулу и вернуть её идентификатор."""
    global _INLINE_MATH_COUNTER
    key = str(_INLINE_MATH_COUNTER)
    _INLINE_MATH_COUNTER += 1
    drawing = math_drawing(formula, INLINE_MATH_SIZE)
    _INLINE_MATH_SPECS[key] = (drawing, float(drawing.width), float(drawing.height))
    return key


def _canonical_inline_path(path: Any) -> str:
    """Получить стабильный ключ пути для ImageReader на Windows и Unix."""
    if path is None:
        return ""
    try:
        return str(Path(str(path)).resolve()).casefold()
    except (OSError, ValueError):
        return str(path).replace("\\", "/").casefold()


def _inline_spacer_path(key: str) -> Path:
    """Создать прозрачный spacer для резервирования места в Paragraph.

    ReportLab умеет учитывать ширину ``<img>`` при переносе строки. Саму
    невидимую картинку использует только как геометрический резерв; формула
    вместо неё рисуется обработчиком ``Canvas.drawImage``.
    """
    _INLINE_SPACER_DIR.mkdir(parents=True, exist_ok=True)
    path = _INLINE_SPACER_DIR / f"spacer_{key}.png"
    if not path.is_file():
        path.write_bytes(_INLINE_SPACER_BYTES)
    return path


def _install_inline_math_image_handler(canvas: Any) -> None:
    """Отрисовывать MathText через штатный inline-image slot Paragraph.

    ``Paragraph`` сам вычисляет ширину, переносы, baseline и сдвиг текстового
    курсора для ``<img>``. Мы перехватываем только вызов ``drawImage`` для
    наших прозрачных spacer-файлов и заменяем bitmap-операцию на векторный
    ``Drawing`` в тех же координатах и с теми же размерами. Поэтому callback
    больше не вмешивается в состояние ``PDFTextObject``.
    """
    if getattr(canvas, "_rpz_inline_math_handler_installed", False):
        return

    original_draw_image = canvas.drawImage

    def draw_image(
        image: Any,
        x: float,
        y: float,
        width: float | None = None,
        height: float | None = None,
        mask: Any = None,
        preserveAspectRatio: bool = False,
        anchor: str = "c",
        anchorAtXY: bool = False,
        showBoundary: Any = False,
        extraReturn: Any = None,
    ) -> Any:
        key = _INLINE_IMAGE_PATHS.get(
            _canonical_inline_path(getattr(image, "fileName", None))
        )
        if key is None:
            return original_draw_image(
                image,
                x,
                y,
                width,
                height,
                mask,
                preserveAspectRatio,
                anchor,
                anchorAtXY,
                showBoundary,
                extraReturn,
            )

        drawing, drawing_width, drawing_height = _INLINE_MATH_SPECS[key]
        target_width = drawing_width if width is None else float(width)
        target_height = drawing_height if height is None else float(height)
        scale_x = target_width / drawing_width
        scale_y = target_height / drawing_height

        canvas.saveState()
        canvas.translate(float(x), float(y))
        if abs(scale_x - 1.0) > 1e-9 or abs(scale_y - 1.0) > 1e-9:
            canvas.scale(scale_x, scale_y)
        renderPDF.draw(drawing, canvas, 0, 0)
        canvas.restoreState()
        return drawing_width, drawing_height

    canvas.drawImage = draw_image
    canvas._rpz_inline_math_handler_installed = True



class Equation(Flowable):
    """MathType-подобная векторная формула с номером справа."""

    def __init__(self, lines: str | Sequence[str], number: int, size: float = 12.5):
        super().__init__()
        self.lines = [lines] if isinstance(lines, str) else list(lines)
        self.number = number
        # В методичке формулы набраны тем же кеглем, что и основной текст.
        # Переданный старый размер оставлен в сигнатуре для совместимости,
        # но фактический размер формулы фиксирован равным 14 pt.
        self.size = 14
        self.drawings = [math_drawing(str(line), self.size) for line in self.lines]
        self.line_gap = 3
        self.content_height = sum(d.height for d in self.drawings) + self.line_gap * max(0, len(self.drawings) - 1)
        self.height = self.content_height + 8

    def wrap(self, availWidth: float, availHeight: float) -> tuple[float, float]:
        self.width = availWidth
        return availWidth, self.height

    def draw(self) -> None:
        canvas = self.canv
        top = self.height - 4
        for drawing in self.drawings:
            x = (self.width - drawing.width) / 2
            y = top - drawing.height
            renderPDF.draw(drawing, canvas, x, y)
            top = y - self.line_gap
        canvas.setFont("Times-Roman", 14)
        # Для многострочной формулы номер располагается по её вертикальному
        # центру, как в методичке; для однострочной — на базовой линии.
        number_y = 4 + (self.content_height - 14) / 2
        canvas.drawRightString(self.width, number_y, f"({self.number})")


class ReportDocTemplate(BaseDocTemplate):
    """Шаблон A4 с полями по заданию и нумерацией после первых двух страниц."""

    def __init__(self, filename: str, **kwargs: Any):
        super().__init__(filename, pagesize=A4, **kwargs)
        frame = Frame(3 * cm, 2 * cm, A4[0] - 4.5 * cm, A4[1] - 4 * cm, id="normal")
        self.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=draw_page_number)])

    def afterFlowable(self, flowable: Flowable) -> None:
        if not isinstance(flowable, Paragraph):
            return
        style = flowable.style.name
        if style not in {"Heading1", "Heading2"}:
            return
        level = 0 if style == "Heading1" else 1
        text = flowable.getPlainText()
        if text == "Содержание":
            return
        key = f"h{self.page}_{abs(hash(text))}"
        self.canv.bookmarkPage(key)
        self.canv.addOutlineEntry(text, key, level=level, closed=False)
        # Документ строится без двух внешних первых страниц. В итоговом PDF
        # номера страниц и номера в содержании должны учитывать титульник и
        # задание, поэтому к номеру рабочего документа добавляются две страницы.
        self.notify("TOCEntry", (level, text, self.page + 2, key))


def draw_page_number(canvas: Any, doc: Any) -> None:
    """Печатать физический номер страницы итогового PDF."""
    _install_inline_math_image_handler(canvas)
    canvas.saveState()
    canvas.setFont("Times-Roman", 14)
    canvas.drawCentredString(A4[0] / 2, 1.05 * cm, str(canvas.getPageNumber() + 2))
    canvas.restoreState()


styles = getSampleStyleSheet()
BODY = ParagraphStyle(
    "BodyTextRU",
    parent=styles["BodyText"],
    fontName="Times-Roman",
    fontSize=14,
    leading=21,
    alignment=TA_JUSTIFY,
    firstLineIndent=1.25 * cm,
    # Высокие display-style дроби в inline-фрагментах должны увеличивать
    # только соответствующую строку, а не пересекаться с соседними строками.
    autoLeading="max",
    spaceAfter=0,
    allowWidows=0,
    allowOrphans=0,
)
BODY_NO_INDENT = ParagraphStyle(
    "BodyNoIndent",
    parent=BODY,
    firstLineIndent=0,
)
H1 = ParagraphStyle(
    "Heading1",
    parent=styles["Heading1"],
    fontName="Times-Bold",
    fontSize=16,
    leading=24,
    alignment=TA_CENTER,
    firstLineIndent=0,
    spaceBefore=12,
    spaceAfter=10,
    keepWithNext=True,
)
H2 = ParagraphStyle(
    "Heading2",
    parent=styles["Heading2"],
    fontName="Times-Bold",
    fontSize=16,
    leading=24,
    alignment=TA_CENTER,
    firstLineIndent=0,
    spaceBefore=10,
    spaceAfter=8,
    keepWithNext=True,
)
CAPTION = ParagraphStyle(
    "Caption",
    parent=BODY,
    fontName="Times-Roman",
    fontSize=14,
    leading=21,
    alignment=TA_CENTER,
    firstLineIndent=0,
    spaceBefore=4,
    spaceAfter=9,
)
TABLE_CAPTION = ParagraphStyle(
    "TableCaption",
    parent=CAPTION,
    alignment=TA_RIGHT,
    spaceBefore=5,
    spaceAfter=4,
)
SMALL = ParagraphStyle(
    "Small",
    parent=BODY,
    fontSize=9,
    leading=11,
    firstLineIndent=0,
    alignment=TA_LEFT,
)
TOC_STYLE = ParagraphStyle(
    "TOC",
    parent=BODY_NO_INDENT,
    fontName="Times-Roman",
    fontSize=14,
    leading=21,
    leftIndent=0,
    firstLineIndent=0,
)
TOC_STYLE_2 = ParagraphStyle(
    "TOC2",
    parent=TOC_STYLE,
    leftIndent=18,
    fontSize=14,
    leading=21,
)
CODE = ParagraphStyle(
    "Code",
    parent=BODY_NO_INDENT,
    fontName="Courier-New",
    fontSize=7.0,
    leading=8.2,
    alignment=TA_LEFT,
    spaceAfter=0,
)
CODE_HEADING = ParagraphStyle(
    "CodeHeading",
    parent=H2,
    fontName="Times-Bold",
    fontSize=14,
    leading=21,
    spaceBefore=8,
    spaceAfter=6,
)
TASK = ParagraphStyle(
    "TaskItem",
    parent=BODY_NO_INDENT,
    firstLineIndent=0,
    alignment=TA_JUSTIFY,
)
TASK_LIST = ParagraphStyle(
    "TaskList",
    parent=BODY_NO_INDENT,
    fontName="Times-Roman",
    fontSize=14,
    leading=21,
    alignment=TA_JUSTIFY,
    leftIndent=0,
    rightIndent=0,
    firstLineIndent=1.25 * cm,
    spaceBefore=0,
    spaceAfter=0,
)
TASK_BULLET = ParagraphStyle(
    "TaskBullet",
    parent=BODY_NO_INDENT,
    fontName="Times-Roman",
    fontSize=14,
    leading=21,
    alignment=TA_LEFT,
)
TITLE = ParagraphStyle(
    "TitlePage",
    parent=BODY_NO_INDENT,
    fontName="Times-Bold",
    fontSize=14,
    leading=21,
    alignment=TA_CENTER,
    spaceAfter=4,
)


def p(text: str, style: ParagraphStyle = BODY) -> Paragraph:
    """Создать абзац с векторными MathType-подобными inline-формулами."""
    def escape_text(value: str) -> str:
        # Явный маркер переноса используется только в узких табличных
        # заголовках; весь остальной пользовательский текст экранируется как
        # обычный XML-текст Paragraph.
        escaped = xml_escape(value)
        return escaped.replace("&lt;br/&gt;", "<br/>").replace(
            "&lt;br /&gt;", "<br/>"
        )

    markup: list[str] = []
    cursor = 0
    for match in re.finditer(r"\$([^$\n]+)\$", text):
        markup.append(escape_text(text[cursor:match.start()]))
        key = _register_inline_math(match.group(1).strip())
        _, width, height = _INLINE_MATH_SPECS[key]
        spacer_path = _inline_spacer_path(key)
        _INLINE_IMAGE_PATHS[_canonical_inline_path(spacer_path)] = key
        spacer = xml_escape(str(spacer_path).replace("\\", "/"), {
            '"': "&quot;",
        })
        markup.append(
            f'<img src="{spacer}" width="{width:.6f}" '
            f'height="{height:.6f}" valign="middle"/>'
        )
        cursor = match.end()
    markup.append(escape_text(text[cursor:]))
    return Paragraph("".join(markup), style)


def latex_inline(text: str) -> str:
    """Совместимый псевдоним старого API для нового inline-рендера.

    Внутренние вызовы используют ``p`` непосредственно; функция оставлена,
    чтобы внешний код генератора не получил неожиданного удаления LaTeX.
    """
    return text


def heading(text: str, level: int = 1) -> Paragraph:
    return Paragraph(text.replace("&", "&amp;"), H1 if level == 1 else H2)


def table_caption(number: str, text: str) -> Paragraph:
    return p(f"Таблица {number}. {text}", TABLE_CAPTION)


def figure_caption(number: str, text: str) -> Paragraph:
    return p(f"Рисунок {number}. {text}", CAPTION)


CONTENT_WIDTH = A4[0] - 4.5 * cm


def table(
    data: Sequence[Sequence[Any]],
    widths: Sequence[float],
    font_size: float = 14,
    *,
    split_long_words: bool = True,
) -> Table:
    """Создать таблицу с основным шрифтом 14 pt во всех ячейках."""
    # Параметр оставлен для совместимости с вызовами ниже, но оформление
    # отчёта требует единого размера текста внутри таблиц.
    font_size = 14
    converted: list[list[Any]] = []
    for row in data:
        converted.append([
            item if isinstance(item, Flowable) else p(str(item), ParagraphStyle(
                "Cell", parent=BODY_NO_INDENT, fontName="Times-Roman", fontSize=font_size,
                leading=21,
                alignment=TA_CENTER,
                splitLongWords=split_long_words,
            ))
            for item in row
        ])
    result = Table(converted, colWidths=list(widths), repeatRows=1, hAlign="CENTER")
    result.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.45, colors.black),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e9e9e9")),
        ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
        ("TOPPADDING", (0, 0), (-1, -1), 3),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
    ]))
    return result


def captioned_table(
    story: list[Flowable],
    data: Sequence[Sequence[Any]],
    widths: Sequence[float],
    number: str,
    caption: str,
    font_size: float = 14,
    *,
    split_long_words: bool = True,
) -> None:
    """Добавить таблицу вместе с подписью как неделимый блок по возможности."""
    story.append(KeepTogether([
        table_caption(number, caption),
        table(data, widths, font_size, split_long_words=split_long_words),
    ]))


def add_figure(
    story: list[Flowable],
    path: Path,
    number: str,
    caption: str,
    height: float = 8.2 * cm,
    *,
    max_height: float | None = 13.5 * cm,
) -> None:
    """Разместить рисунок на полной ширине текстовой области."""
    from reportlab.lib.utils import ImageReader

    image_width, image_height = ImageReader(str(path)).getSize()
    draw_width = CONTENT_WIDTH
    draw_height = draw_width * image_height / image_width
    # Все текущие графики помещаются в этот предел; ограничение защищает от
    # случайно добавленного портретного изображения.
    if max_height is not None and draw_height > max_height:
        scale = max_height / draw_height
        draw_width *= scale
        draw_height *= scale
    image = Image(str(path), width=draw_width, height=draw_height, hAlign="CENTER")
    story.append(KeepTogether([image, figure_caption(number, caption)]))


def toc(story: list[Flowable]) -> None:
    story.append(heading("Содержание", 1))
    toc_flow = TableOfContents()
    toc_flow.levelStyles = [TOC_STYLE, TOC_STYLE_2]
    toc_flow.dotsMinLevel = 0
    story.append(toc_flow)
    story.append(PageBreak())


def add_text(story: list[Flowable], *paragraphs: str) -> None:
    story.extend(p(text) for text in paragraphs)


def section_intro(story: list[Flowable]) -> None:
    story.append(heading("Введение", 1))
    add_text(
        story,
        "Внутренняя баллистика изучает процессы в заснарядном пространстве ствольной системы от воспламенения метательного заряда до вылета снаряда. В ходе выстрела химическая энергия пороха преобразуется в работу пороховых газов, а снаряд приобретает заданную дульную скорость. В инженерной практике одновременно решаются прямая задача, обратная задача и задача баллистического проектирования [1].",
        "Прямая задача характеризует выстрел при известных геометрии орудия, объёме каморы, массе и составе заряда, начальной температуре и численных параметрах. Она моделирует воспламенение и горение пороха, движение газа и снаряда, изменение давления и расширение заснарядного объёма; искомым объектом является временная и пространственная картина выстрела.",
        "Обратная задача, напротив, по заданным баллистическим требованиям подбирает конструктивные параметры и условия заряжания. Задача баллистического проектирования состоит в выборе наилучшего допустимого решения из множества вариантов; в данной работе варьируются плотность заряжания, относительная масса заряда и массовые доли одной, двух или трёх марок пороха.",
        "Цель работы — разработать воспроизводимый программный комплекс, решить прямую задачу внутренней баллистики и найти баллистические решения для варианта № 17 по целевому критерию минимального полного объёма каморы и канала ствола и альтернативному критерию температурной независимости.",
        "Для достижения цели решаются следующие задачи:",
    )
    for item in (
        "реализация программного алгоритма решения прямой задачи внутренней баллистики с использованием предложенной библиотеки pyballistics с последующей валидацией его работоспособности;",
        "реализация программного алгоритма решения обратной задачи внутренней баллистики и задачи баллистического проектирования по целевому критерию выполняемого варианта;",
        "реализация программного алгоритма решения обратной задачи внутренней баллистики и задачи баллистического проектирования по альтернативному критерию.",
    ):
        story.append(p(f"• {item}", TASK_LIST))


def section_statement(story: list[Flowable]) -> None:
    story.append(heading("1. Постановка задач внутренней баллистики", 1))
    story.append(heading("1.1. Постановка прямой задачи внутренней баллистики", 2))
    add_text(
        story,
        "Прямая задача состоит в определении характеристик выстрела при фиксированных исходных данных. Для каждой расчётной ячейки определяются давление, плотность, скорость газа, внутренняя энергия и степень горения компонентов; для правой границы дополнительно определяются координата, скорость и ускорение снаряда.",
        "В работе используется квазиодномерная лагранжева модель. Ствол заменяется каналом постоянного поперечного сечения, распределённые параметры усредняются по сечению, а расчётная сетка связана с массой газа. Между соседними ячейками не происходит переноса массы; границы ячеек перемещаются под действием разности давлений. Теплопередача к стенкам отключена, волновое сопротивление и внешнее давление не учитываются, что соответствует настройкам выполненных расчётов.",
        r"В математической записи используются следующие параметры физических объектов: массовая координата газа — $m$; площадь поперечного сечения канала — $S$; плотность газа — $\rho$; скорость газа — $u$; давление — $p$; удельная внутренняя энергия — $\varepsilon$; относительная толщина сгоревшего свода компонента — $z_i$; доля сгоревшего пороха — $\psi_i$; сила пороха — $f_i$; показатель адиабаты — $k_i$; плотность пороха — $\delta_i$; коволюм продуктов горения — $b_i$; импульс конца горения — $I_{e,i}$.",
    )
    story.append(p("Система уравнений ниже связывает сохранение массы, движение газа, изменение внутренней энергии, горение каждого компонента и движение снаряда:", BODY))
    for number, formula in enumerate([
        r"\frac{\partial \upsilon}{\partial m}=\frac{\partial}{\partial t}\left(\frac{1}{\rho S}\right),",
        r"\frac{\partial u}{\partial t}+S\frac{\partial p}{\partial m}=0,",
        r"\frac{\partial \varepsilon}{\partial t}+p\frac{\partial (uS)}{\partial m}=-\frac{4q^w}{\rho d},",
        r"\frac{d z_i}{d t}=\frac{p^{\nu_i}}{I_{e,i}}H(z_{e,i}-z_i),",
        r"\varphi_1q\frac{d v_p}{d t}=S(p_p-p_a).",
    ], 1):
        story.append(Equation(formula, number, 14))
    story.append(p(r"В формулах (1)–(5) последовательно записаны закон сохранения массы в массовой координате, уравнение движения газа, энергетическое уравнение с тепловым потоком к стенке, закон горения каждого компонента и движение снаряда с учётом нарезов. Для принятого режима тепловой поток к стенке $q^w=0$, внешнее давление $p_a=0$, однако общий вид модели сохраняется для описания входного контракта библиотеки.", BODY))
    story.append(p("Связь давления, плотности и внутренней энергии продуктов горения задаётся уравнением состояния газовой смеси:", BODY))
    story.append(Equation([
        r"\varepsilon=\frac{p}{k-1}\left[\frac{1}{\rho}-\sum_{i=1}^{N}\frac{C_i(1-\psi_i)}{\delta_i}-\sum_{i=1}^{N}C_i\psi_i b_i\right]",
        r"+\sum_{i=1}^{N}\frac{C_i(1-\psi_i)f_i}{k_i-1}.",
    ], 6, 14))
    story.append(p("Показатель адиабаты продуктов горения и массовая доля каждой марки вычисляются по текущему состоянию компонентов смеси:", BODY))
    story.append(Equation(r"k=1+\frac{\sum_{i=1}^{N}C_i\psi_iR_i}{\sum_{i=1}^{N}\frac{C_i\psi_iR_i}{k_i-1}},", 7, 14))
    story.append(Equation(r"C_i=\frac{\omega_i}{\sum_{j=1}^{N}\omega_j},\qquad \sum_{i=1}^{N}C_i=1.", 8, 14))
    story.append(p("Уравнение состояния (6) учитывает объём конденсированной фазы и коволюм продуктов горения. Показатель адиабаты смеси (7) и массовые доли компонентов (8) пересчитываются по текущему состоянию горения. Поэтому многокомпонентный заряд не заменяется усреднённым порохом: для каждой марки отдельно хранятся масса, закон горения и параметры продуктов, а связь между компонентами осуществляется общим давлением.", BODY))
    story.append(p("Для описания геометрического закона горения пороха используется функция относительной массы сгоревшего пороха через толщину сгоревшего свода:", BODY))
    story.append(Equation([
        r"\psi_i(z_i)=\kappa_{1,i}z_i(1+\lambda_{1,i}z_i)H(1-z_i)",
        r"+\left[\psi_{s,i}+\kappa_{2,i}(z_i-1)(1+\lambda_{2,i}(z_i-1))\right]",
        r"\cdot H(z_i-1)H(z_{e,i}-z_i).",
    ], 9, 14))
    story.append(p(r"Функция $H$ ограничивает изменение $z_i$ после достижения конца горения. Именно поэтому моменты $z=1$ и $\psi=1$ могут различаться для различных марок смеси: физически распад геометрического зерна не всегда совпадает с полным выгоранием массы.", BODY))
    story.append(p(r"Начальные условия задаются до начала движения снаряда: скорость газа $u=0$, скорость снаряда $v_p=0$, координата снаряда $x_p=0$, основная навеска не сгорела, а воспламенитель создаёт начальное давление $p_{ign,0}$. Левая граница ствола неподвижна; в лагранжевой реализации это достигается специальной граничной массой. На правой границе располагается дно снаряда, которое входит в общую систему подвижных перегородок. Расчёт завершается при достижении скорости снаряда $v_p=700\ \mathrm{м/с}$, выходе снаряда за допустимую длину или исчерпании числа шагов. После этого для обновления скорости границ ячеек и координат узлов применяется разностная запись:", BODY))
    story.append(Equation([
        r"\upsilon_i^{n+1}=\upsilon_i^n-\tau^nS_i^n\frac{p_{i+1/2}^n-p_{i-1/2}^n}{0{,}5(m_{i+1/2}+m_{i-1/2})+q_i},",
        r"x_i^{n+1}=x_i^n+\tau^n\upsilon_i^{n+1}.",
    ], 10, 14))
    story.append(p("Плотность газа в новой конфигурации определяется сохранённой массой ячейки и её новым геометрическим объёмом:", BODY))
    story.append(Equation([
        r"\rho_{i+1/2}^{n+1}=\frac{3m_{i+1/2}}{(x_{i+1}^{n+1}-x_i^{n+1})}",
        r"\cdot\frac{1}{S_i^{n+1}+S_{i+1}^{n+1}+\sqrt{S_i^{n+1}S_{i+1}^{n+1}}}.",
    ], 11, 14))
    story.append(p("Изменение удельной внутренней энергии учитывает работу давления и теплоотдачу к стенке:", BODY))
    story.append(Equation([
        r"\varepsilon_{i+1/2}^{n+1}=\varepsilon_{i+1/2}^{n}-\tau^n\left[p_{i+1/2}^n\frac{S_{i+1}^{n+1}\upsilon_{i+1}^{n+1}-S_i^{n+1}\upsilon_i^{n+1}}{m_{i+1/2}}+\frac{4q^w_{i+1/2}}{\rho_{i+1/2}^{n+1}d_{i+1/2}^{n+1}}\right].",
    ], 12, 14))
    story.append(p("Толщина сгоревшего свода каждой марки обновляется независимо, но скорость горения определяется общим давлением в ячейке:", BODY))
    story.append(Equation([
        r"z_{i+1/2,j}^{n+1}=z_{i+1/2,j}^{n}+\tau^n\frac{(p_{i+1/2}^n)^{\nu_j}}{I_{e,j}}",
        r"\cdot H(z_{e,j}-z_{i+1/2,j}^{n}).",
    ], 13, 14))
    story.append(p("После обновления энергии и параметров горения новое давление восстанавливается из уравнения состояния:", BODY))
    story.append(Equation([
        r"p_{i+1/2}^{n+1}=\frac{(k-1)\left[\varepsilon_{i+1/2}^{n+1}-\sum_j\frac{C_j(1-\psi_j^{n+1})f_j}{k_j-1}\right]}{\left[\frac{1}{\rho_{i+1/2}^{n+1}}-\sum_j\frac{C_j(1-\psi_j^{n+1})}{\delta_j}-\sum_jC_j\psi_j^{n+1}b_j\right]}.",
    ], 14, 14))
    story.append(p("Формулы (10)–(15) задают последовательность одного временного шага: сначала обновляются скорости границ, затем координаты, плотность, энергия и параметры горения, после чего давление восстанавливается из уравнения состояния. Пространственная сетка является массовой, поэтому контактные границы отслеживаются без эйлерова переноса массы.", BODY))
    story.append(p("Для обеспечения устойчивости явной схемы шаг времени выбирается по условию Куранта—Фридрихса—Леви; скорость звука определяется той же термодинамической моделью:", BODY))
    story.append(Equation([
        r"\tau^{n+1}=CFL\min_i\frac{x_{i+1}^n-x_i^n}{|\upsilon_{i+1/2}^n|+c_{i+1/2}^n},",
        r"c_{i+1/2}^n=\rho^{-1}\sqrt{\frac{kp}{\frac{1}{\rho}-\sum_j\frac{C_j(1-\psi_j)}{\delta_j}-\sum_jC_j\psi_jb_j}}.",
    ], 15, 14))
    story.append(p(r"Шаг времени выбирается по условию Куранта—Фридрихса—Леви (15). В проекте используются число Куранта $CFL=0{,}9$, 300 расчётных ячеек, начальный шаг времени $dt=10^{-6}\ \mathrm{с}$ и схема RK4 термодинамического интегратора. Для предварительной оценки большого числа вариантов применяются 120 ячеек и $dt=2\cdot10^{-6}\ \mathrm{с}$, а результаты, включаемые в итоговое сравнение, пересчитываются с полной точностью.", BODY))

    story.append(heading("1.2. Постановка обратной задачи внутренней баллистики", 2))
    add_text(
        story,
        r"Обратная задача использует прямой расчёт как вложенный вычислительный оператор. На вход оптимизатору подаются плотность заряжания $\Delta$, относительная масса заряда $\omega/q$, перечень марок пороха и их массовые доли $C_i$. Для каждой точки вычисляются масса заряда, объём каморы и три прямых решения при температурах $-50$, $+20$ и $+50\ ^\circ\mathrm{C}$.",
        r"Масса пороха и начальный объём каморы определяются выражениями (16) и (17). Площадь канала для нарезного орудия вычисляется с коэффициентом площади $n_S=1{,}04$. В случае двух компонентов массовая доля второго компонента равна $C_2=1-C_1$, а в случае трёх компонентов массовая доля третьего компонента равна $C_3=1-C_1-C_2$; после декодирования отрицательные или ненормируемые векторы отбрасываются.",
    )
    story.append(p("Масса заряда и объём каморы для выбранной точки поиска вычисляются по формулам:", BODY))
    story.append(Equation(r"\omega=q\left(\frac{\omega}{q}\right),", 16, 14))
    story.append(Equation(r"W_0=\frac{\omega}{\Delta}=\frac{q(\omega/q)}{\Delta}.", 17, 14))
    story.append(p("Площадь поперечного сечения нарезного канала определяется исходным калибром и коэффициентом площади по формуле (18); результат приведён в м²:", BODY))
    story.append(Equation(r"S=n_S\frac{\pi d^2}{4}=0{,}018971128017.", 18, 14))
    story.append(p(r"Прямой расчёт для каждой температуры возвращает состояние, причину остановки и сводку характеристик. Состав считается достигшим цели, если расчёт завершён по условию $v_p$, конечная скорость не ниже $700\ \mathrm{м/с}$, а координата снаряда не превышает $7{,}62\ \mathrm{м}$. Для целевого критерия минимального полного объёма холодный режим сохраняется как диагностический, а ограничения допустимости применяются к нормальному и горячему режимам согласно постановке проекта.", BODY))

    story.append(heading("1.3. Постановка задачи баллистического проектирования", 2))
    add_text(story, "Целевой критерий варианта № 17 — минимизация полного объёма каморы и канала ствола при нормальной температуре. В дальнейшем этот физический объект обозначается символом $W_{pm}$; символ используется только внутри математических выражений, а в пояснительном тексте называется полным объёмом каморы и канала ствола.")
    story.append(p(r"Для целевого критерия сначала вычисляется объём каморы $W_0$, затем к нему добавляется объём канала до точки достижения требуемой скорости. Целевая функция минимизирует полученный полный объём при температуре $+20\ ^\circ\mathrm{C}$:", BODY))
    story.append(Equation(r"W_{pm}=W_0+S l_m(+20\,^{\circ}\mathrm{C})\rightarrow\min.", 19, 14))
    story.append(p(r"Здесь $W_{pm}$ — полный объём каморы и канала ствола, $W_0$ — объём каморы, $S$ — площадь поперечного сечения канала, а $l_m(+20\ ^\circ\mathrm{C})$ — длина ведущей части до достижения скорости $700\ \mathrm{м/с}$ при нормальной температуре. Допустимое решение должно одновременно удовлетворять ограничениям по давлению, длине и положению полного сгорания.", BODY))
    story.append(p("Альтернативный критерий предназначен для поиска температурно независимого баллистического решения. Сначала для трёх температур определяется относительное отклонение длины от нормального режима:", BODY))
    story.append(Equation(
        r"J_T^{(L)}=\max_{T\in\{-50,+20,+50\}\,^{\circ}\mathrm{C}}\left|\frac{l_m(T)-l_m(+20\,^{\circ}\mathrm{C})}{l_m(+20\,^{\circ}\mathrm{C})}\right|.",
        20,
        14,
    ))
    story.append(p(r"В формуле $J_T^{(L)}$ — максимальное относительное отклонение требуемой длины ствола, $l_m(T)$ — длина при температуре $T$, а $l_m(+20\ ^\circ\mathrm{C})$ — базовая длина. Для исключения искусственного преимущества чрезмерно большой каморы отдельно выбирается максимальный полный объём по температурным режимам:", BODY))
    story.append(Equation(r"W_{pm,\max}=\max\{W_{pm}(-50\,^{\circ}\mathrm{C}),W_{pm}(+20\,^{\circ}\mathrm{C}),W_{pm}(+50\,^{\circ}\mathrm{C})\}.", 21, 14))
    story.append(p(r"Здесь $W_{pm,\max}$ — наибольший полный объём каморы и канала среди трёх температурных режимов. Итоговый альтернативный критерий является произведением температурного отклонения длины на этот масштаб объёма:", BODY))
    story.append(Equation(r"Z_{B5}=J_T^{(L)}W_{pm,\max}\rightarrow\min.", 22, 14))
    story.append(p(r"Таким образом, $Z_{B5}$ — критерий температурной независимости, имеющий размерность объёма. Ограничения допустимости одинаково проверяются численно: скорость должна быть достигнута в требуемых режимах; $p_{m,\max,+20} \leq 350\ \mathrm{МПа}$; $p_{mz,+50} \leq 100\ \mathrm{МПа}$; $l_m(+20) \leq 7{,}62\ \mathrm{м}$; $\eta_{e,+20} \leq 0{,}6$. Максимальные давления при $-50$ и $+50\ ^\circ\mathrm{C}$ сохраняются для анализа температурного влияния, но ограничение $350\ \mathrm{МПа}$ применяется только при $+20\ ^\circ\mathrm{C}$. Сравнение решений по целевому полному объёму и по критерию температурной независимости выполняется раздельно.", BODY))


def section_initial_data(story: list[Flowable]) -> None:
    """Добавить описание и таблицу исходных данных варианта № 17."""
    story.append(heading("1.4. Исходные данные варианта № 17", 2))
    add_text(
        story,
        "Исходные данные варианта № 17 взяты из таблицы 4.1 методического пособия [1] и уточнены требованиями текущего курсового проекта. Они задают геометрию орудия, массу снаряда, требуемую скорость и физические параметры начального состояния, одинаковые для последующих расчётов прямой и обратной задач.",
        "В качестве нормального режима принимается температура +20 °C. Для анализа температурного влияния и расчёта критерия $Z_{B5}$ дополнительно рассматриваются режимы −50 и +50 °C. Начальные параметры $p_0$, $p_{ign,0}$ и $\varphi_1$ определяют условия страгивания снаряда и работы нарезов, а ограничения задают область допустимых баллистических решений.",
        "В таблице 1 приведены исходные данные варианта, физические ограничения и диапазоны параметров, используемые при поиске по критериям $W_{pm}$ и $Z_{B5}$. Значения указаны в единицах, передаваемых в расчётную модель.",
    )
    data = [
        ["Группа", "Параметр", "Обозначение", "Значение"],
        ["Геометрия", "Калибр орудия", r"$d$", "152,4 мм (0,1524 м)"],
        ["Геометрия", "Площадь канала", r"$S$", f"{fnum(S, 12)} м²"],
        ["Снаряд", "Масса снаряда", r"$q$", f"{fnum(Q, 2)} кг"],
        ["Снаряд", "Требуемая дульная скорость", r"$v_{pm}$", "700 м/с"],
        ["Модель", "Тип орудия", "—", "НР — нарезное"],
        ["Модель", "Математическая модель", "—", "КМ — квазиодномерная; `ozvb_lagrange`"],
        ["Режим", "Температуры расчёта", r"$T$", "−50, +20 и +50 °C"],
        ["Режим", "Нормальная температура", r"$T_0$", "+20 °C"],
        ["Начальное состояние", "Давление форсирования", r"$p_0$", "30 МПа"],
        ["Начальное состояние", "Давление воспламенителя", r"$p_{ign,0}$", "5 МПа"],
        ["Начальное состояние", "Коэффициент учёта нарезов", r"$\varphi_1$", "1,02"],
        ["Ограничение", "Максимальное давление при +20 °C", r"$p_{m,\max,+20}$", "≤ 350 МПа"],
        ["Ограничение", "Максимальная длина ведущей части", r"$l_m$", "≤ 7,62 м (= 50d)"],
        ["Ограничение", "Положение полного сгорания", r"$\eta_{e,+20}$", "≤ 0,6"],
        ["Ограничение", "Дульное давление при +50 °C", r"$p_{mz,+50}$", "≤ 100 МПа"],
        ["Оптимизация", "Диапазон плотности заряжания", r"$\Delta$", "200…850 кг/м³; шаг 25 кг/м³"],
        ["Оптимизация", "Диапазон относительной массы заряда", r"$\omega/q$", "0,075…0,425; шаг 0,025"],
    ]
    captioned_table(
        story,
        data,
        [2.8 * cm, 5.2 * cm, 2.8 * cm, 5.7 * cm],
        "1",
        "Исходные данные и ограничения варианта № 17",
        14.0,
        split_long_words=False,
    )


def section_software(story: list[Flowable]) -> None:
    story.append(heading("2. Программная реализация", 1))
    story.append(heading("2.1. Архитектура программного комплекса", 2))
    add_text(
        story,
        "Программный комплекс разделён на уровни. Модуль direct_problem.py формирует входной контракт, проверяет физические параметры, вызывает ozvb_lagrange и нормализует массив расчётных слоёв. Модуль inverse_problem.py переводит параметры состава в навески, выполняет температурные расчёты и вычисляет метрики. Модули inverse_optimizer.py и inverse_optimizer_Z_B5.py реализуют поиск по целевому полному объёму и по критерию температурной независимости соответственно. Точка main.py предоставляет CLI, а solution_trajectories.py строит графики только по уже сохранённым лучшим решениям.",
        r"Входные данные передаются в единицах СИ. Для каждого порошка библиотека получает массу $\omega_i$ и марку из базы данных; нулевые доли не передаются в расчёт, но сохраняются в сводках для воспроизводимости состава. Итоги записываются в CSV и JSON, а временные ряды — в CSV/NPZ и изображения PNG. Версия зависимости закреплена как pyballistics==1.2.1 в pyproject.toml и uv.lock [4].",
    )
    story.append(heading("2.2. Валидация прямого расчёта", 2))
    add_text(
        story,
        r"До запуска обратного поиска выполнена воспроизводимая тестовая задача со страниц 84–85 методического пособия [1]: $d=0{,}122\ \mathrm{м}$, $q=27{,}3\ \mathrm{кг}$, $W_0=0{,}01092\ \mathrm{м^3}$, 6,3 кг пороха 17/7, $p_{ign,0}=1\ \mathrm{МПа}$ и остановка при $x_p=5\ \mathrm{м}$. Для каждой характеристики сравниваются эталонное одномерное значение, расчёт проекта, абсолютное и относительное отклонения. В итоговую таблицу включены только численные показатели; логический столбец прохождения допуска исключён в соответствии с требованиями к отчёту.",
        "Валидация является интеграционной: она одновременно проверяет подготовку словаря pyballistics, вызов численного ядра, извлечение давления на границах, обработку горения и сохранение результатов. Графики тестовой задачи приведены после таблицы 2; они показывают рост скорости, максимум давления до вылета и движение снаряда.",
     )
    validation_content(story)
    story.append(heading("2.3. Оптимизационный алгоритм", 2))
    add_text(
        story,
        "Для нелинейной функции цели используется вариант дифференциальной эволюции со случайной базовой особью, разностной мутацией и биномиальным скрещиванием [2]. Метод выбран потому, что значение целевой функции получается после отдельного численного решения прямой задачи, может быть недифференцируемым около границ допустимости и содержит дискретные узлы плотности заряжания и относительной массы заряда.",
        "Для однокомпонентного решения особь содержит два индекса расчётной сетки. Для двухкомпонентного решения добавляется одна независимая массовая доля, а для трёхкомпонентного — две; последняя доля определяется остатком. Вектор проектных параметров записывается следующим образом:",
    )
    story.append(Equation([
        r"x=(i_{\Delta},i_{\omega/q},C_1),\qquad N=2,",
        r"x=(i_{\Delta},i_{\omega/q},C_1,C_2),\qquad N=3.",
    ], 23, 14))
    story.append(p(r"Здесь $i_\Delta$ и $i_{\omega/q}$ — индексы узлов сеток плотности заряжания и относительной массы заряда, а $C_1$ и $C_2$ — независимые массовые доли. Перед оценкой особи индексы ограничиваются диапазонами, а доли нормируются так, чтобы сумма массовых долей была равна единице.", BODY))
    story.append(p("При мутации для целевой особи выбираются три различные особи $r_1$, $r_2$ и $r_3$. Разностный вектор строится как прибавление к базовой особи масштабированной разности двух других особей:", BODY))
    story.append(Equation(
        r"v_i=x_{r_1}+F(x_{r_2}-x_{r_3}),\qquad r_1\ne r_2\ne r_3\ne i.",
        24,
        14,
    ))
    story.append(p("В формуле $F=0{,}6$ — коэффициент масштабирования разности. Затем выполняется биномиальное скрещивание: каждая координата берётся из мутантного вектора с вероятностью $CR$, а одна случайная координата $j_{rand}$ принудительно передаётся из него, чтобы пробная особь отличалась от родительской:", BODY))
    story.append(Equation([
        r"u_{ij}=v_{ij},\qquad \operatorname{rand}_j\leq CR\ \vee\ j=j_{\mathrm{rand}},",
        r"u_{ij}=x_{ij},\qquad \operatorname{rand}_j>CR,\quad j\ne j_{\mathrm{rand}}.",
    ], 25, 14))
    story.append(p("После прямого расчёта пробная особь сравнивается с родительской. Жадный отбор сохраняет более низкое значение функции цели:", BODY))
    story.append(Equation([
        r"x_i^{g+1}=u_i,\qquad F(u_i)\leq F(x_i^g),",
        r"x_i^{g+1}=x_i^g,\qquad F(u_i)>F(x_i^g).",
    ], 26, 14))
    story.append(p("Для недопустимой точки используется штраф. Он складывается из квадратов нормированных превышений ограничений и дополнительного единичного нарушения, если целевая скорость не достигнута. Поэтому любая допустимая точка имеет приоритет над недопустимой, а величина штрафа сохраняет направление поиска к границе допустимой области:", BODY))
    story.append(Equation([
        r"V=\sum_j r_j^2,",
        r"r_j=\max\left(0,\frac{y_j}{y_{j,\mathrm{lim}}}-1\right),",
        r"F(x)=W_{pm}+1000+100V\quad (x\notin\mathcal{D}).",
    ], 27, 14))
    story.append(p(r"В эволюционном поиске пар и троек используются $F=0{,}6$, $CR=0{,}8$, 16 особей, до 40 поколений, остановка после восьми поколений без улучшения и начальное состояние генератора случайных чисел $seed=17$. Для чистых составов случайный поиск не применяется: базовая сетка $\Delta$ и $\omega/q$ перебирается полностью. Пять лучших чистых составов, а также три лучшие пары и тройки проходят уточнение на локальной сетке: шаг по плотности заряжания составляет $1\ \mathrm{кг/м^3}$, шаг по относительной массе заряда — $0{,}002$, размеры окна равны соответственно $\pm25\ \mathrm{кг/м^3}$ и $\pm0{,}025$. Локальное уточнение согласуется с методом прямого поиска Хука—Дживса [3].", BODY))
    story.append(heading("2.4. Пакетный конвейер и взаимодействие прямой и обратной задач", 2))
    add_text(
        story,
        r"Вычислительный процесс работает детерминированно. Для всех 102 доступных марок чистого состава выполняется полный перебор базовой сетки $27\times15$ при стандартной численной точности. Он нужен для корректного ранжирования порошков и формирования списка кандидатов. Для пар и троек сохраняется предварительная оценка с уменьшенной численной точностью: 120 ячеек, шаг времени $2\cdot10^{-6}\ \mathrm{с}$, 12 особей и 15 поколений.",
        "После ранжирования выбираются марки с позициями 4, 8, 12, ..., 100. Регулярный шаг четыре выбран потому, что он равномерно покрывает весь ранжированный список: в выборку попадают не только первые позиции, но и представители середины и конца списка. При 102 исходных марках последняя допустимая позиция равна 100, поэтому получается 25 марок. Такой отбор уменьшает риск сформировать пары и тройки только из близких по свойствам лидеров и одновременно ограничивает число комбинаций.",
    )
    add_text(
        story,
        r"Для всех типов смесей базовые сетки плотности заряжания и относительной массы заряда одинаковы: $\Delta=200\ldots850\ \mathrm{кг/м^3}$ с шагом $25\ \mathrm{кг/м^3}$ (27 узлов) и $\omega/q=0{,}075\ldots0{,}425$ с шагом $0{,}025$ (15 узлов). Такой диапазон охватывает рабочие значения плотности и относительной массы заряда, а шаг обеспечивает приемлемый компромисс между покрытием области поиска и числом дорогостоящих прямых расчётов.",
        r"Для однокомпонентных смесей массовая доля фиксирована: $C_1=1$. Поэтому отдельная сетка состава не нужна; перебираются только 27 узлов $\Delta$ и 15 узлов $\omega/q$. Для двухкомпонентных смесей используются $C_1\in[0,1]$ и $C_2=1-C_1$. Для первоначальной оценки влияния состава рассматриваются граничные и промежуточные точки $C_1=0;\ 0{,}25;\ 0{,}50;\ 0{,}75;\ 1$, после чего перспективные варианты уточняются дифференциальной эволюцией и локальным поиском с шагом $\Delta C=0{,}002$. Граничные точки сохраняют случаи чистых компонентов, а промежуточные точки характеризуют влияние состава.",
        r"Для трёхкомпонентных смесей независимыми координатами являются $C_1$ и $C_2$, третья доля определяется как $C_3=1-C_1-C_2$ при ограничениях $C_i\geq0$ и $\sum_iC_i=1$. Для первоначальной оценки рассматриваются вершины симплекса, попарные смеси с долями 0,5, равные доли 1/3 и несколько несимметричных точек с шагом 0,25. Это позволяет представить чистые компоненты, пары и равномерный трёхкомпонентный состав перед последующим эволюционным поиском; локальное уточнение выполняется с шагом 0,002 по независимым долям.",
        r"После отбора пяти лучших чистых точек и трёх лучших точек каждой смешанной категории выполняется локальное уточнение: радиус по $\Delta$ равен $25\ \mathrm{кг/м^3}$ при шаге $1\ \mathrm{кг/м^3}$, радиус по $\omega/q$ равен $0{,}025$ при шаге $0{,}002$. Для чистых составов это полное перечисление локальной сетки, а для пар и троек — уточнение фиксированных долей. Такой подход позволяет уточнить положение минимума и не изменяет алгоритм смешанных ветвей.",
    )
    story.append(p("Из 25 выбранных марок строятся все пары без повторений. Количество пар определяется числом сочетаний:", BODY))
    story.append(Equation(r"N_2=\binom{25}{2}=\frac{25\cdot24}{2}=300.", 28, 14))
    story.append(p("Тройки формируются аналогично: каждая тройка содержит три различные марки, а порядок марок не создаёт нового состава. Поэтому количество троек равно:", BODY))
    story.append(Equation(r"N_3=\binom{25}{3}=\frac{25\cdot24\cdot23}{3\cdot2\cdot1}=2300.", 29, 14))
    story.append(p("Для двухкомпонентной смеси третья доля не нужна, поскольку вторая доля является остатком. Для трёхкомпонентной смеси остаточная доля вычисляется после выбора первых двух:", BODY))
    story.append(Equation(r"C_3=1-C_1-C_2.", 30, 14))
    story.append(p(r"На всех 300 парах и 2300 тройках выполняется предварительная оценка с уменьшенной численной точностью. Затем для отобранных кандидатов запускается дифференциальная эволюция с 300 ячейками, шагом $10^{-6}\ \mathrm{с}$, 16 особями и 40 поколениями. В этот поиск для пар передаются 45 лучших и каждая 17-я оставшаяся позиция; для троек — 135 лучших и каждая 33-я оставшаяся позиция. Такое правило сохраняет лидеров ранжирования и выборочно представляет оставшийся список.", BODY))
    story.append(p(r"Пять лучших чистых составов после полного coarse-перебора и три лучшие пары и тройки после эволюционного поиска проходят полное локальное уточнение соответствующей сетки. Используется одна и та же физическая модель; для чистых составов перебираются все точки локального окна, а для пар и троек фиксируются найденные доли. В итоговые таблицы попадают результаты после уточнения, пересчитанные с 300 ячейками и шагом времени $10^{-6}\ \mathrm{с}$. Повторяющиеся физические точки переиспользуются через канонический кэш, а прямые расчёты выполняются пулом из 16 процессов.", BODY))
    story.append(p("В задаче минимизации полного объёма каждая оценка использует три температурных прямых расчёта для диагностических рядов, а целевая величина берётся из нормального режима. В задаче температурной независимости все три режима входят в целевую функцию: из длин $l_m(T)$ вычисляются относительное отклонение, максимальный полный объём и их произведение. Обратная задача не содержит самостоятельной упрощённой баллистической формулы — она многократно вызывает один и тот же проверенный решатель прямой задачи.", BODY))


def validation_content(story: list[Flowable]) -> None:
    add_text(story, "В таблице 2 приведено полное численное сравнение с эталонным одномерным расчётом. Относительное отклонение в таблице дано в процентах; логические статусы и текстовые отметки прохождения допуска не включены.")
    rows = read_csv(ROOT / "Results/Direct problem/Tables/Test/reference_comparison.csv")
    data = [["Характеристика", "Эталон", "Расчёт", "Абс. отклонение", "Отн. отклонение, %"]]
    for row in rows:
        data.append([
            row["Характеристика"],
            row["Ожидаемое значение (1-D)"],
            row["Расчётное значение"],
            row["Абсолютное отклонение"],
            fpercent(float(row["Относительное отклонение"]) * 100, 4),
        ])
    captioned_table(
        story,
        data,
        [5.3 * cm, 2.2 * cm, 2.2 * cm, 2.6 * cm, 3.2 * cm],
        "2",
        "Численное сравнение с эталонной прямой задачей",
        8.0,
    )
    story.append(Spacer(1, 4 * mm))
    story.append(p("Максимальное относительное отклонение в представленной таблице составляет 0,2810 % для положения снаряда при полном сгорании. Все 14 численных сравнений находятся в пределах допусков, использованных автоматической проверкой проекта.", BODY))
    graph_dir = ROOT / "Results/Direct problem/Graphs/Test"
    story.append(p("На рисунке 1 представлены временные зависимости давления и скорости в тестовой задаче.", BODY))
    add_figure(story, graph_dir / "pressure_vs_time.png", "1", "Давление и скорость в тестовой прямой задаче", 7.0 * cm)
    story.append(p("На рисунке 2 представлены движение снаряда и дополнительные характеристики расчётного процесса.", BODY))
    add_figure(story, graph_dir / "motion_vs_time.png", "2", "Движение снаряда в тестовой прямой задаче", 7.0 * cm)


def wpm_section(story: list[Flowable], start_figure: int) -> int:
    story.append(heading("3.1. Итоговые решения по полному объёму каморы и канала ствола", 2))
    rows, payload = load_best("W_pm")
    add_text(
        story,
        "По целевому критерию полного объёма каморы и канала ствола выполнено сравнение трёх категорий состава: одна, две и три марки пороха. В таблице 3 приведены только лучшие допустимые точки каждой категории, выбранные после уточнения. Сравнение выполняется внутри данного критерия и не используется для ранжирования решений по температурной независимости.",
    )
    data = [[
        "Категория",
        "Состав",
        r"$\Delta$, кг/м³",
        r"$\omega/q$",
        r"$W_0$, м³",
        r"$l_m^{+20}$, м",
        r"$W_{pm}^{+20}$, м³",
        r"$p_{m,\max}^{+20}$, МПа",
    ]]
    for row in rows:
        data.append([
            category_name(row["summary_category"]), composition(row), fnum(row["Delta_kg_m3"], 0), fnum(row["omega_over_q"], 3),
            fnum(w0(row), 4), fnum(row["l_m_plus20_m"], 3), fnum(row["W_pm_plus20_m3"], 5), fnum(row["p_m_max_plus20_mpa"], 2),
        ])
    captioned_table(
        story,
        data,
        [2.5*cm, 2.9*cm, 2.15*cm, 1.5*cm, 1.7*cm, 1.4*cm, 2.2*cm, 2.05*cm],
        "3",
        r"Лучшие решения по полному объёму каморы и канала ствола при $+20\,^{\circ}\mathrm{C}$",
        7.0,
    )
    story.append(Spacer(1, 3*mm))
    story.append(p("Температурная диагностика тех же трёх решений приведена в таблице 4. В отличие от целевой функции, значения полного объёма при −50 и +50 °C здесь не меняют ранжирование, а показывают чувствительность найденного состава.", BODY))
    data = [["Категория", r"$T$, °C", r"$v_{mz}$, м/с", r"$l_m(T)$, м", r"$p_{m,\max}(T)$, МПа", r"$p_{mz}(T)$, МПа", r"$W_{pm}(T)$, м³"]]
    for row in rows:
        for temp, length_key, velocity_key, pressure_key, muzzle_key in [
            (-50, "l_m_minus50_m", "v_mz_minus50_m_s", "p_m_max_minus50_mpa", None),
            (20, "l_m_plus20_m", "v_mz_plus20_m_s", "p_m_max_plus20_mpa", None),
            (50, "l_m_plus50_m", "v_mz_plus50_m_s", "p_m_max_plus50_mpa", "p_muzzle_plus50_mpa"),
        ]:
            row_values = [category_name(row["summary_category"]), f"${temp:+d}$", fnum(row[velocity_key], 2), fnum(row[length_key], 3), fnum(row[pressure_key], 2), fnum(row.get(muzzle_key) if muzzle_key else None, 2), fnum(wpm(row, row[length_key]), 5)]
            data.append(row_values)
    captioned_table(
        story,
        data,
        [3.0*cm, 1.55*cm, 1.7*cm, 1.6*cm, 2.2*cm, 2.1*cm, 3.3*cm],
        "4",
        "Температурные характеристики лучших решений по полному объёму",
        8.2,
    )
    story.append(Spacer(1, 3*mm))
    best = best_by_metric(rows, "W_pm_plus20_m3")
    story.append(p(f"Лучшим по полному объёму является {category_adjective(best['summary_category'])} решение {composition(best)}. При $\\Delta={fnum(best['Delta_kg_m3'], 0)}$ кг/м³ и $\\omega/q={fnum(best['omega_over_q'], 3)}$ получено значение полного объёма при +20 °C {fnum(best['W_pm_plus20_m3'], 6)} м³, максимальное среднебаллистическое давление при +20 °C {fnum(best['p_m_max_plus20_mpa'], 3)} МПа и относительное положение полного сгорания {fnum(best['eta_e_plus20'], 3)}. Значения при −50 и +50 °C приведены в таблице 4 и на графиках траекторий; они не смешиваются с критерием температурной независимости.", BODY))
    graph_dir = ROOT / "Results/Inverse problem/W_pm/Graphs"
    story.append(p("Перед локальным уточнением приведены карты полной дифференциальной эволюции. Они показывают точки, рассмотренные в основном эволюционном поиске, разделяют допустимые и недопустимые решения и отмечают лучшую найденную точку каждой категории.", BODY))
    for category, label in [("single_component", "однокомпонентного"), ("two_component", "двухкомпонентного"), ("three_component", "трёхкомпонентного")]:
        path = graph_dir / f"best_{category}_de_map.png"
        story.append(p(f"На рисунке {start_figure} представлена карта полной дифференциальной эволюции для {label} решения по полному объёму каморы и канала ствола.", BODY))
        add_figure(story, path, str(start_figure), f"Карта полной дифференциальной эволюции для лучшего {label} состава по полному объёму", 8.2 * cm)
        start_figure += 1
    story.append(p("На следующих картах показано локальное уточнение лучших точек на более плотной сетке плотности заряжания и относительной массы заряда.", BODY))
    for category, label in [("single_component", "однокомпонентного"), ("two_component", "двухкомпонентного"), ("three_component", "трёхкомпонентного")]:
        path = graph_dir / f"best_{category}_precision_map.png"
        story.append(p(f"На рисунке {start_figure} представлена итоговая карта уточнения для {label} решения по полному объёму каморы и канала ствола.", BODY))
        add_figure(story, path, str(start_figure), f"Карта уточнения полного объёма для лучшего {label} состава", 8.2 * cm)
        start_figure += 1
    for category, label in [("single_component", "однокомпонентного"), ("two_component", "двухкомпонентного"), ("three_component", "трёхкомпонентного")]:
        path = graph_dir / "Direct trajectories" / category / "trajectory.png"
        story.append(p(f"На рисунке {start_figure} представлена прямая траектория лучшего {label} решения по полному объёму для всех трёх температурных режимов.", BODY))
        add_figure(
            story,
            path,
            str(start_figure),
            f"Прямые температурные траектории лучшего {label} решения по полному объёму",
            8.5 * cm,
            max_height=None,
        )
        start_figure += 1
    return start_figure


def zb5_section(story: list[Flowable], start_figure: int) -> int:
    story.append(heading("3.2. Итоговые решения по критерию температурной независимости", 2))
    rows, payload = load_best("Z_B5")
    add_text(
        story,
        "Для каждого варианта по критерию температурной независимости выполнялись три прямых расчёта при −50, +20 и +50 °C. В таблице 5 приведены лучшие допустимые решения внутри каждой категории состава. Значения критерия, объёма и температурной зависимости относятся только к этой постановке и не используются как замена целевому полному объёму.",
    )
    data = [["Категория", "Состав", r"$\Delta$, кг/м³", r"$\omega/q$", r"$W_0$, м³", r"$J_T^{(L)}$", r"$W_{pm,\max}$, м³", r"$Z_{B5}$, м³"]]
    for row in rows:
        data.append([
            category_name(row["summary_category"]), composition(row), fnum(row["Delta_kg_m3"], 0), fnum(row["omega_over_q"], 3), fnum(row["W_0_m3"], 4), fnum(row["J_T_length"], 5), fnum(row["W_pm_max_m3"], 5), fnum(row["Z_B5"], 5),
        ])
    captioned_table(
        story,
        data,
        [2.5*cm, 2.85*cm, 2.15*cm, 1.5*cm, 1.7*cm, 2.0*cm, 2.0*cm, 1.9*cm],
        "5",
        "Лучшие решения по критерию температурной независимости",
        7.2,
    )
    story.append(Spacer(1, 3*mm))
    story.append(p("Полные температурные результаты, из которых формируются относительное отклонение длины и максимальный полный объём, приведены в таблице 6. В неё включены численные показатели всех режимов для каждой из трёх категорий.", BODY))
    data = [["Категория", r"$T$, °C", r"$v_{mz}$, м/с", r"$l_m(T)$, м", r"$p_{m,\max}(T)$, МПа", r"$p_{mz}(T)$, МПа", r"$W_{pm}(T)$, м³", r"$|\Delta l/l_{20}|$"]]
    for row in rows:
        for temp, length_key, velocity_key, pressure_key, muzzle_key in [
            (-50, "l_m_minus50_m", "v_mz_minus50_m_s", "p_m_max_minus50_mpa", None),
            (20, "l_m_plus20_m", "v_mz_plus20_m_s", "p_m_max_plus20_mpa", None),
            (50, "l_m_plus50_m", "v_mz_plus50_m_s", "p_m_max_plus50_mpa", "p_muzzle_plus50_mpa"),
        ]:
            length = float(row[length_key])
            l20 = float(row["l_m_plus20_m"])
            deviation = abs((length - l20) / l20)
            data.append([category_name(row["summary_category"]), f"${temp:+d}$", fnum(row[velocity_key], 2), fnum(length, 3), fnum(row[pressure_key], 2), fnum(row.get(muzzle_key) if muzzle_key else None, 2), fnum(row.get(f"W_pm_{'minus50' if temp == -50 else 'plus20' if temp == 20 else 'plus50'}_m3"), 5), fnum(deviation, 5)])
    captioned_table(
        story,
        data,
        [2.6*cm, 1.25*cm, 1.7*cm, 1.6*cm, 2.2*cm, 2.1*cm, 2.2*cm, 2.5*cm],
        "6",
        "Температурные характеристики лучших решений по критерию температурной независимости",
        7.8,
    )
    best = best_by_metric(rows, "Z_B5")
    story.append(Spacer(1, 3*mm))
    add_text(
        story,
         f"Лучший результат среди категорий по критерию температурной независимости получен для {category_adjective(best['summary_category'])} решения {composition(best)}. При $\\Delta={fnum(best['Delta_kg_m3'], 0)}$ кг/м³ и $\\omega/q={fnum(best['omega_over_q'], 3)}$ имеем $l_m(-50)={fnum(best['l_m_minus50_m'], 5)}$ м, $l_m(+20)={fnum(best['l_m_plus20_m'], 5)}$ м, $l_m(+50)={fnum(best['l_m_plus50_m'], 5)}$ м, относительное отклонение длины = {fnum(best['J_T_length'], 6)}, максимальный полный объём = {fnum(best['W_pm_max_m3'], 6)} м³ и значение произведения = {fnum(best['Z_B5'], 9)} м³.",
         f"Максимальный объём этой точки достигается в режиме −50 °C. При +20 °C $p_{{m,\\max}}={fnum(best['p_m_max_plus20_mpa'], 3)}$ МПа, $p_{{mz}}$ при +50 °C = {fnum(best['p_muzzle_plus50_mpa'], 3)} МПа, $l_m(+20)={fnum(best['l_m_plus20_m'], 3)}$ м и $\\eta_{{e,+20}}={fnum(best['eta_e_plus20'], 4)}$. Максимальное давление при +50 °C равно {fnum(best['p_m_max_plus50_mpa'], 3)} МПа и рассматривается как диагностическое, поскольку норматив 350 МПа относится к +20 °C.",
    )
    graph_dir = ROOT / "Results/Inverse problem/Z_B5/Graphs"
    story.append(p("Перед картами локального уточнения приведены карты полной дифференциальной эволюции по критерию температурной независимости. На них отображены основная область эволюционного поиска, допустимые и недопустимые точки, а также лучший результат каждой категории состава.", BODY))
    for category, label in [("single_component", "однокомпонентного"), ("two_component", "двухкомпонентного"), ("three_component", "трёхкомпонентного")]:
        path = graph_dir / f"best_{category}_Z_B5_de_map.png"
        story.append(p(f"На рисунке {start_figure} представлена карта полной дифференциальной эволюции для {label} решения по критерию температурной независимости.", BODY))
        add_figure(story, path, str(start_figure), f"Карта полной дифференциальной эволюции по критерию температурной независимости для лучшего {label} состава", 8.2 * cm)
        start_figure += 1
    story.append(p("На следующих картах показано локальное уточнение лучших результатов эволюционного поиска на плотной сетке параметров.", BODY))
    for category, label in [("single_component", "однокомпонентного"), ("two_component", "двухкомпонентного"), ("three_component", "трёхкомпонентного")]:
        path = graph_dir / f"best_{category}_Z_B5_precision_map.png"
        story.append(p(f"На рисунке {start_figure} представлена итоговая карта уточнения для {label} решения по критерию температурной независимости.", BODY))
        add_figure(story, path, str(start_figure), f"Карта уточнения критерия температурной независимости для лучшего {label} состава", 8.2 * cm)
        start_figure += 1
    for category, label in [("single_component", "однокомпонентного"), ("two_component", "двухкомпонентного"), ("three_component", "трёхкомпонентного")]:
        path = graph_dir / "Direct trajectories" / category / "trajectory.png"
        story.append(p(f"На рисунке {start_figure} представлена прямая температурная траектория лучшего {label} решения по критерию температурной независимости.", BODY))
        add_figure(
            story,
            path,
            str(start_figure),
            f"Прямые температурные траектории лучшего {label} решения по критерию температурной независимости",
            8.5 * cm,
            max_height=None,
        )
        start_figure += 1
    return start_figure


def analysis_section(story: list[Flowable]) -> None:
    story.append(heading("3.3. Анализ результатов и ограничений", 2))
    wrows, _ = load_best("W_pm")
    zrows, _ = load_best("Z_B5")
    wbest = best_by_metric(wrows, "W_pm_plus20_m3")
    zbest = best_by_metric(zrows, "Z_B5")
    add_text(
        story,
        f"Внутри целевого критерия полного объёма наименьший результат получен для {category_adjective(wbest['summary_category'])} состава {composition(wbest)}: полный объём при +20 °C равен {fnum(wbest['W_pm_plus20_m3'], 6)} м³. Однокомпонентное и двухкомпонентное решения имеют соответственно {fnum(best_row(wrows, 'single_component')['W_pm_plus20_m3'], 6)} и {fnum(best_row(wrows, 'two_component')['W_pm_plus20_m3'], 6)} м³. Такое сравнение относится только к целевому полному объёму; температурный разброс этих точек приведён отдельно в таблице 4.",
        f"Внутри критерия температурной независимости минимальный результат получен для {category_adjective(zbest['summary_category'])} решения {composition(zbest)}: значение произведения относительного температурного отклонения длины и максимального полного объёма равно {fnum(zbest['Z_B5'], 9)} м³. Для однокомпонентного, двухкомпонентного и трёхкомпонентного вариантов значения составляют {fnum(best_row(zrows, 'single_component')['Z_B5'], 9)}, {fnum(best_row(zrows, 'two_component')['Z_B5'], 9)} и {fnum(best_row(zrows, 'three_component')['Z_B5'], 9)} м³ соответственно. Здесь сравнивается именно произведение температурного отклонения и максимального объёма, а не абсолютный объём нормального режима.",
         r"Полученные оптимумы находятся внутри заданных диапазонов $\Delta=200\ldots850\ \mathrm{кг/м^3}$ и $\omega/q=0{,}075\ldots0{,}425$. В обоих критериях целевая скорость достигнута для трёх температурных режимов, а приведённые значения давления, длины и положения полного сгорания позволяют численно проверить ограничения без текстовых индикаторов валидационной таблицы.",
        "Различие лучших составов показывает, что минимизация абсолютного объёма и минимизация температурной зависимости являются самостоятельными инженерными целями. Поэтому результаты двух критериев не следует объединять в общий рейтинг: для выбора решения необходимо заранее определить, является ли приоритетом компактность при нормальной температуре или устойчивость длины к изменению температуры.",
    )


def conclusion(story: list[Flowable]) -> None:
    story.append(heading("Заключение", 1))
    wrows, _ = load_best("W_pm")
    zrows, _ = load_best("Z_B5")
    wbest = best_by_metric(wrows, "W_pm_plus20_m3")
    zbest = best_by_metric(zrows, "Z_B5")
    add_text(
        story,
        "В работе разработан программный комплекс для решения прямой и обратной задач внутренней баллистики артиллерийского орудия. Для расчёта принят вариант № 17. Прямая задача реализована через квазиодномерную лагранжеву модель ozvb_lagrange библиотеки pyballistics==1.2.1. В отчёте приведены система уравнений, уравнение состояния смеси, закон горения, граничные условия и порядок численного шага.",
        "Работоспособность прямого расчёта проверена на эталонной задаче методического пособия. В таблице приведены 14 численных сравнений без логических статусов; максимальное относительное отклонение составило 0,2810 %. Это подтверждает корректность подготовки входных данных, вызова библиотеки и извлечения характеристик.",
        f"Для варианта № 17 реализован пакетный поиск по целевому полному объёму и отдельный поиск по критерию температурной независимости. По целевому полному объёму лучшим стало {category_adjective(wbest['summary_category'])} решение {composition(wbest)} с объёмом {fnum(wbest['W_pm_plus20_m3'], 6)} м³ при +20 °C. По критерию температурной независимости лучшим стало {category_adjective(zbest['summary_category'])} решение {composition(zbest)} со значением {fnum(zbest['Z_B5'], 9)} м³, относительным отклонением длины {fnum(zbest['J_T_length'], 6)} и максимальным полным объёмом {fnum(zbest['W_pm_max_m3'], 6)} м³.",
        "Включённые температурные таблицы и графики показывают, как один и тот же прямой решатель формирует длину, давление, скорость и объём для −50, +20 и +50 °C. Полные листинги исходного кода приведены в приложении; сохранённые JSON/CSV и PNG обеспечивают воспроизводимость итоговых значений.",
    )


def references(story: list[Flowable]) -> None:
    story.append(heading("Список литературы", 1))
    refs = [
        "1. Быков Н. В., Товарнов М. С., Серпинский О. С. Методическое пособие по курсовой работе по дисциплине «Баллистика ракетного и ствольного оружия». — М. : МГТУ им. Н. Э. Баумана, 2025. — 122 с.",
        "2. Storn R., Price K. Differential Evolution — A Simple and Efficient Heuristic for Global Optimization over Continuous Spaces // Journal of Global Optimization. — 1997. — Vol. 11. — P. 341–359.",
        "3. Hooke R., Jeeves T. A. Direct Search Solution of Numerical and Statistical Problems // Journal of the ACM. — 1961. — Vol. 8, No. 2. — P. 212–229.",
        "4. PyBallistics 1.2.1 : библиотека расчёта внутренней баллистики [Электронный ресурс]. — Программная зависимость проекта, зафиксированная в pyproject.toml и uv.lock.",
    ]
    for ref in refs:
        story.append(p(ref, BODY_NO_INDENT))


def source_files() -> list[Path]:
    files: list[Path] = []
    files.extend(sorted(ROOT.glob("*.py")))
    files.extend(sorted((ROOT / "src").rglob("*.py")))
    files.extend(sorted((ROOT / "tests").glob("*.py")))
    # В приложение включается и этот генератор: он является частью исходного
    # комплекта, с помощью которого был сформирован воспроизводимый PDF.
    return files


def code_listing(story: list[Flowable]) -> None:
    story.append(heading("Приложение", 1))
    story.append(p("В приложении приведены полные исходные тексты Python-файлов расчётного проекта и автоматических проверок. Листинги набраны моноширинным шрифтом Courier New с одинарным интервалом. Номера строк добавлены только в печатное представление и не изменяют исходные файлы.", BODY))
    files = source_files()
    for index, path in enumerate(files, 1):
        relative = path.relative_to(ROOT).as_posix()
        story.append(Paragraph(f"Листинг {index}. {relative}", CODE_HEADING))
        raw = path.read_text(encoding="utf-8") if path.stat().st_size else "(файл пуст)\n"
        numbered = "\n".join(f"{line_no:4d}  {line}" for line_no, line in enumerate(raw.splitlines(), 1))
        story.append(Preformatted(numbered, CODE, maxLineLength=110))
        if index < len(files):
            story.append(PageBreak())


def build() -> Path:
    story: list[Flowable] = []
    toc(story)
    section_intro(story)
    section_statement(story)
    section_initial_data(story)
    section_software(story)
    story.append(heading("3. Результаты расчёта", 1))
    figure_number = 3
    figure_number = wpm_section(story, figure_number)
    figure_number = zb5_section(story, figure_number)
    analysis_section(story)
    conclusion(story)
    story.append(PageBreak())
    references(story)
    story.append(PageBreak())
    code_listing(story)
    doc = ReportDocTemplate(
        str(BODY_OUTPUT),
        leftMargin=3 * cm,
        rightMargin=1.5 * cm,
        topMargin=2 * cm,
        bottomMargin=2 * cm,
        title="Расчётно-пояснительная записка — Барышев С. А.",
        author="Барышев С. А.",
    )
    doc.multiBuild(story)

    if not TITLE_PDF.is_file() or not ASSIGNMENT_PDF.is_file():
        raise FileNotFoundError(
            "Для сборки отчёта нужны Sources/Титульный лист.pdf и Sources/Задание.pdf"
        )
    writer = PdfWriter()
    for source in (TITLE_PDF, ASSIGNMENT_PDF, BODY_OUTPUT):
        reader = PdfReader(str(source))
        for page in reader.pages:
            writer.add_page(page)
    writer.add_metadata({
        "/Title": "Расчётно-пояснительная записка — Барышев С. А.",
        "/Author": "Барышев С. А.",
        "/Subject": "Баллистическое проектирование артиллерийских орудий",
    })
    with OUTPUT.open("wb") as stream:
        writer.write(stream)
    BODY_OUTPUT.unlink(missing_ok=True)
    return OUTPUT


if __name__ == "__main__":
    print(build())
