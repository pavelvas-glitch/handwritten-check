"""Выгрузка результатов: Excel с баллами и PDF «работа + расшифровка + баллы + отзыв»."""

from __future__ import annotations

import io
import re
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from fpdf import FPDF  # noqa: E402
from openpyxl.styles import Alignment, Font, PatternFill  # noqa: E402
from openpyxl.utils import get_column_letter  # noqa: E402
from PIL import Image  # noqa: E402

FONT = '/System/Library/Fonts/Supplemental/Arial Unicode.ttf'
ACCENT = (201, 100, 66)


# ---------- Excel ----------

def results_frame(datas: list[dict], absent: list[dict] | None = None) -> pd.DataFrame:
    rows = []
    for d in datas:
        row = {'ФИО': d.get('student') or d['name'], 'Группа': d.get('group') or '',
               'Вариант': d.get('variant') or '', 'Статус': 'подтверждена' if d.get('confirmed') else d['status']}
        for s in d.get('scores', []):
            row[f"{s['criterion']} (из {s['max']:g})"] = s['points']
        row['Итого'] = sum(s['points'] for s in d.get('scores', [])) if d.get('scores') else None
        row['Максимум'] = sum(s['max'] for s in d.get('scores', [])) if d.get('scores') else None
        row['Отзыв студенту'] = d.get('feedback', '')
        rows.append(row)
    for r in absent or []:  # из списка группы, работы нет: 0, без примечания
        rows.append({'ФИО': r['name'], 'Группа': r.get('group', ''), 'Вариант': '', 'Статус': 'нет работы',
                     'Итого': 0, 'Максимум': 10, 'Отзыв студенту': ''})
    df = pd.DataFrame(rows)
    return df.sort_values(['Группа', 'ФИО']) if len(df) else df


def to_excel(datas: list[dict], title: str, absent: list[dict] | None = None) -> bytes:
    df = results_frame(datas, absent)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as xw:
        df.to_excel(xw, sheet_name='Итоги', index=False)
        ws = xw.sheets['Итоги']
        fill = PatternFill('solid', fgColor='F0EEE6')
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = fill
            c.alignment = Alignment(wrap_text=True, vertical='center')
        for i, col in enumerate(df.columns, 1):
            width = 60 if col == 'Отзыв студенту' else min(40, max(10, len(str(col)) + 2,
                                                                    *(len(str(v)) + 2 for v in df[col].head(50))))
            ws.column_dimensions[get_column_letter(i)].width = width
        for row in ws.iter_rows(min_row=2):
            for c in row:
                c.alignment = Alignment(wrap_text=True, vertical='top')
        # нет работы: красная заливка ячейки «Итого» (FFFF0000)
        red = PatternFill('solid', fgColor='FFFF0000')
        cols = list(df.columns)
        if 'Статус' in cols and 'Итого' in cols:
            si, ti = cols.index('Статус') + 1, cols.index('Итого') + 1
            for r in range(2, ws.max_row + 1):
                if ws.cell(r, si).value == 'нет работы':
                    ws.cell(r, ti).fill = red
        ws.freeze_panes = 'C2'
        ws.auto_filter.ref = ws.dimensions
        ws.title = 'Итоги'
        ws.sheet_properties.tabColor = 'C96442'
        ws.oddHeader.center.text = title
    return buf.getvalue()


# ---------- формулы для PDF ----------

def _mathtext(line: str) -> str:
    """Приводит LaTeX из расшифровки к подмножеству, которое понимает matplotlib."""
    line = re.sub(r'\$\$(.+?)\$\$', r'$\1$', line)
    line = re.sub(r'\\boxed\{(.*)\}', r'\1', line)
    line = re.sub(r'\\(?:text|textrm|operatorname)\{([^}]*)\}', r'\\mathrm{\1}', line)
    line = line.replace('\\dfrac', '\\frac').replace('\\left', '').replace('\\right', '')
    line = line.replace('\\ ', ' ').replace('\\quad', '  ').replace('\\,', ' ').replace('\\;', ' ').replace('\\!', '')
    line = line.replace('~~', '')
    for k, v in {'\\ge': '\\geq', '\\le': '\\leq', '\\ne': '\\neq', '\\epsilon': '\\varepsilon',
                 '\\lvert': '|', '\\rvert': '|', '\\cdots': '\\ldots', '\\dots': '\\ldots'}.items():
        line = re.sub(re.escape(k) + r'(?![a-zA-Z])', lambda m, v=v: v, line)
    return line


def render_line(line: str, width_in: float = 6.7) -> Image.Image | None:
    """PNG строки с формулами; None, если matplotlib не справился."""
    try:
        fig = plt.figure(figsize=(width_in, .4), dpi=200)
        fig.text(0, .5, _mathtext(line), fontsize=11, va='center', family='Arial Unicode MS'
                 if Path(FONT).exists() else None)
        buf = io.BytesIO()
        fig.savefig(buf, format='png', bbox_inches='tight', pad_inches=.03, transparent=False)
        plt.close(fig)
        return Image.open(io.BytesIO(buf.getvalue()))
    except Exception:  # noqa: BLE001
        plt.close('all')
        return None


matplotlib.rcParams['mathtext.fontset'] = 'cm'
if Path(FONT).exists():
    from matplotlib import font_manager
    font_manager.fontManager.addfont(FONT)


# ---------- PDF ----------

class Doc(FPDF):
    def __init__(self):
        super().__init__(format='A4')
        self.add_font('U', '', FONT)
        self.add_font('U', 'B', FONT)
        self.set_auto_page_break(True, 15)
        self.set_margins(18, 16, 18)

    def heading(self, text: str, size: int = 15):
        self.set_font('U', size=size)
        self.set_text_color(20, 20, 19)
        self.multi_cell(0, size * .5, text, new_x='LMARGIN', new_y='NEXT')
        self.ln(1)

    def para(self, text: str, size: int = 10.5, color=(40, 40, 38)):
        self.set_font('U', size=size)
        self.set_text_color(*color)
        self.multi_cell(0, size * .5, text, new_x='LMARGIN', new_y='NEXT')


def work_pages(doc: Doc, title: str, d: dict, pages: list[Path], include_photo: bool = True) -> None:
    doc.add_page()
    doc.set_draw_color(*ACCENT)
    doc.set_line_width(.8)
    doc.line(18, 12, 60, 12)
    doc.para(title, 9, (115, 114, 108))
    doc.heading(d.get('student') or d['name'], 17)
    total = sum(s['points'] for s in d.get('scores', []))
    mx = sum(s['max'] for s in d.get('scores', []))
    sub = ' · '.join(x for x in [d.get('group'), f"вариант {d['variant']}" if d.get('variant') else '',
                                f'{total:g} из {mx:g} баллов' if d.get('scores') else ''] if x)
    doc.para(sub, 11, (115, 114, 108))
    doc.ln(4)

    if d.get('scores'):
        doc.set_draw_color(215, 212, 202)
        doc.set_line_width(.2)
        doc.set_font('U', size=10)
        doc.set_fill_color(240, 238, 230)
        with doc.table(col_widths=(55, 18, 101), line_height=5.2, text_align=('LEFT', 'CENTER', 'LEFT'),
                       borders_layout='HORIZONTAL_LINES') as t:
            head = t.row()
            for x in ('Критерий', 'Балл', 'Комментарий'):
                head.cell(x)
            for s in d['scores']:
                r = t.row()
                r.cell(s['criterion'])
                r.cell(f"{s['points']:g} / {s['max']:g}")
                r.cell(s.get('comment', ''))
        doc.ln(4)

    if d.get('feedback'):
        doc.set_fill_color(250, 238, 232)
        doc.set_font('U', size=10.5)
        doc.set_text_color(40, 40, 38)
        doc.multi_cell(0, 5.4, 'Отзыв: ' + d['feedback'], fill=True, padding=3, new_x='LMARGIN', new_y='NEXT')
        doc.ln(4)

    doc.heading('Расшифровка', 12)
    for line in (d.get('transcript') or '').split('\n'):
        if not line.strip():
            doc.ln(2)
            continue
        img = render_line(line) if '$' in line or '\\' in line else None
        if img is None:
            doc.para(line, 10.5)
            continue
        w = min(174, img.width / 200 * 25.4)
        hgt = img.height / img.width * w
        if doc.get_y() + hgt > doc.h - 15:
            doc.add_page()
        doc.image(img, x=18, w=w)
        doc.ln(.5)

    if include_photo:
        for k, page in enumerate(pages, 1):
            doc.add_page()
            doc.para(f'Фото работы{f", страница {k}" if len(pages) > 1 else ""}', 9, (115, 114, 108))
            with Image.open(page) as im:
                ratio = im.height / im.width
            w = min(174, 255 / ratio)
            doc.image(str(page), x=(210 - w) / 2, w=w)


def to_pdf(items: list[tuple[dict, list[Path]]], title: str, include_photo: bool = True) -> bytes:
    doc = Doc()
    doc.set_title(title)
    for d, pages in items:
        work_pages(doc, title, d, pages, include_photo)
    return bytes(doc.output())
