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

from grade_total import has_grade, submitted_total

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
        row['Итого'], row['Максимум'] = (
            submitted_total(d.get('scores', [])) if has_grade(d) else (None, None)
        )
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
    total, mx = submitted_total(d.get('scores', []))
    sub = ' · '.join(x for x in [d.get('group'), f"вариант {d['variant']}" if d.get('variant') else '',
                                f'{total:g} из {mx:g} баллов' if has_grade(d) else ''] if x)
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


# ---------- лист проверки для студента и протокол апелляций ----------

def check_sheets_pdf(items: list[tuple[dict, dict]], title: str, date: str) -> bytes:
    """Листы проверки: по странице на студента. Только обезличенные формулировки — без условия, формул, фото."""
    doc = Doc()
    doc.set_title(f'{title} — листы проверки')
    for d, pub in items:
        doc.add_page()
        doc.set_draw_color(*ACCENT)
        doc.set_line_width(.8)
        doc.line(18, 12, 60, 12)
        doc.para(f'Лист проверки · {title} · {date}', 9, (115, 114, 108))
        doc.heading(d.get('student') or d['name'], 17)
        total = sum(i['points'] for i in pub['items'])
        mx = sum(i['max'] for i in pub['items'])
        sub = ' · '.join(x for x in [f"Группа {d['group']}" if d.get('group') else '',
                                    f"вариант {d['variant']}" if d.get('variant') else '',
                                    f'итог {total:g} из {mx:g}'.replace('.', ',')] if x)
        doc.para(sub, 11, (60, 60, 58))
        doc.ln(4)
        doc.set_draw_color(215, 212, 202)
        doc.set_line_width(.2)
        doc.set_font('U', size=10)
        with doc.table(col_widths=(10, 128, 36), line_height=5.4, text_align=('CENTER', 'LEFT', 'CENTER'),
                       borders_layout='HORIZONTAL_LINES') as t:
            head = t.row()
            for x in ('№', 'Что оценивалось', 'Балл'):
                head.cell(x)
            for k, i in enumerate(pub['items'], 1):
                r = t.row()
                r.cell(str(k))
                r.cell(i['name'] + (f"\n{i['comment']}" if i.get('comment') else ''))
                r.cell(f"{i['points']:g} / {i['max']:g}".replace('.', ','))
        doc.ln(5)
        if pub.get('feedback'):
            doc.set_fill_color(245, 243, 236)
            doc.set_font('U', size=10.5)
            doc.set_text_color(40, 40, 38)
            doc.multi_cell(0, 5.4, 'Отзыв: ' + pub['feedback'], fill=True, padding=3, new_x='LMARGIN', new_y='NEXT')
            doc.ln(3)
        for a in d.get('appeals') or []:
            doc.para(f"Апелляция {a['date'][:10]}: оценка {a['result']} "
                     f"({a['before']:g} → {a['after']:g}).".replace('.0 ', ' '), 10, (60, 60, 58))
    return bytes(doc.output())


def appeals_excel(datas: list[dict], title: str) -> bytes:
    """Протокол апелляций: по строке на изменение (или «без изменений»)."""
    rows = []
    for d in datas:
        for a in d.get('appeals') or []:
            base = {'ФИО': d.get('student') or d['name'], 'Группа': d.get('group') or '',
                    'Дата': a['date'].replace('T', ' '), 'Было': a['before'], 'Стало': a['after'],
                    'Итог апелляции': a['result'], 'Комментарий': a.get('note', '')}
            if a['changes']:
                for c in a['changes']:
                    rows.append({**base, 'Пункт': f"{c['n']}. {c['criterion']}", 'Балл был': c['from'],
                                 'Балл стал': c['to'], 'Причина': c['reason'], 'Подпись': ''})
            else:
                rows.append({**base, 'Пункт': '—', 'Балл был': '', 'Балл стал': '', 'Причина': '', 'Подпись': ''})
    df = pd.DataFrame(rows, columns=['ФИО', 'Группа', 'Дата', 'Было', 'Стало', 'Итог апелляции', 'Пункт',
                                     'Балл был', 'Балл стал', 'Причина', 'Комментарий', 'Подпись'])
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine='openpyxl') as xw:
        df.to_excel(xw, sheet_name='Апелляции', index=False)
        ws = xw.sheets['Апелляции']
        for c in ws[1]:
            c.font = Font(bold=True)
            c.fill = PatternFill('solid', fgColor='F0EEE6')
        for i, col in enumerate(df.columns, 1):
            ws.column_dimensions[get_column_letter(i)].width = 40 if col in ('Пункт', 'Причина', 'Комментарий') else 14
        ws.oddHeader.center.text = f'{title} — протокол апелляций'
    return buf.getvalue()


# ---------- лист разбора критериев для апелляции (выдаётся на руки и возвращается) ----------

RETURN_NOTE = 'Лист выдаётся на время апелляции и подлежит обязательному возврату преподавателю.'


class _ReturnDoc(Doc):
    def footer(self):
        self.set_y(-12)
        self.set_font('U', size=8)
        self.set_text_color(160, 40, 30)
        self.cell(0, 5, f'{RETURN_NOTE}  Стр. {self.page_no()}', align='C')


def _wrap_rich(text: str, limit: int = 88) -> list[str]:
    """Режет абзац с формулами $…$ на строки: формулы не разрываются, длина оценивается по видимым символам."""
    tokens = re.findall(r'\$[^$]+\$|\S+', text)
    vis = lambda t: max(1, int(len(re.sub(r'\\[a-zA-Z]+|[{}^_$]', '', t)) * 1.1)) if t.startswith('$') else len(t)
    lines, cur, n = [], [], 0
    for t in tokens:
        if cur and n + 1 + vis(t) > limit:
            lines.append(' '.join(cur))
            cur, n = [], 0
        cur.append(t)
        n += vis(t) + (1 if n else 0)
    if cur:
        lines.append(' '.join(cur))
    return lines


def rich_para(doc: Doc, text: str, size: float = 10.5) -> None:
    """Абзац: без формул — обычным текстом, с формулами — построчно картинками matplotlib."""
    if '$' not in text:
        doc.para(text, size)
        return
    for line in _wrap_rich(text):
        img = render_line(line) if '$' in line else None
        if img is None:
            doc.para(line.replace('$', ''), size)
            continue
        w = min(174, img.width / 200 * 25.4)
        hgt = img.height / img.width * w
        if doc.get_y() + hgt > doc.h - 18:
            doc.add_page()
        doc.image(img, x=18, w=w)


def appeal_sheet_pdf(d: dict, explain: list[dict], title: str, date: str) -> bytes:
    """Разбор критериев по работе: что нужно для полного балла, за что часть, почему снято. С пометкой о возврате."""
    doc = _ReturnDoc()
    doc.set_auto_page_break(True, 18)
    doc.set_title(f'{title} — разбор критериев')
    doc.add_page()
    doc.set_draw_color(*ACCENT)
    doc.set_line_width(.8)
    doc.line(18, 12, 60, 12)
    doc.para(f'Апелляция · {title} · {date}', 9, (115, 114, 108))
    doc.heading(d.get('student') or d['name'], 17)
    total, mx = submitted_total(d.get('scores', []))
    sub = ' · '.join(x for x in [f"Группа {d['group']}" if d.get('group') else '',
                                f"вариант {d['variant']}" if d.get('variant') else '',
                                f'итог {total:g} из {mx:g}'.replace('.', ',')] if x)
    doc.para(sub, 11, (60, 60, 58))
    doc.ln(3)
    doc.set_fill_color(252, 236, 230)
    doc.set_font('U', size=10)
    doc.set_text_color(150, 35, 25)
    doc.multi_cell(0, 5.2, RETURN_NOTE + ' Копировать и фотографировать лист нельзя.', fill=True, padding=3, align='L',
                   new_x='LMARGIN', new_y='NEXT')
    doc.ln(4)
    for k, s in enumerate(d.get('scores', []), 1):
        ex = explain[k - 1] if k - 1 < len(explain) else {}
        if doc.get_y() > doc.h - 50:
            doc.add_page()
        doc.set_draw_color(215, 212, 202)
        doc.set_line_width(.2)
        doc.line(18, doc.get_y(), 192, doc.get_y())
        doc.ln(2)
        doc.heading(f"{k}. {s['criterion']} — " + f"{s['points']:g} из {s['max']:g}".replace('.', ','), 12.5)
        for label, text in (('Для полного балла', ex.get('full', '')), ('Частично', ex.get('partial', '')),
                            ('Почему снято', s.get('comment', '') if s['points'] < s['max'] else '')):
            if text:
                doc.para(label, 9, (115, 114, 108))
                rich_para(doc, text)
                doc.ln(1.5)
        doc.ln(2)
    if doc.get_y() > doc.h - 45:
        doc.add_page()
    doc.ln(4)
    doc.set_draw_color(*ACCENT)
    doc.set_line_width(.4)
    doc.line(18, doc.get_y(), 192, doc.get_y())
    doc.ln(4)
    for line in ('Выдан: ____________   Возвращён: ____________',
                 'Подпись студента: ____________________   Подпись преподавателя: ____________________'):
        doc.para(line, 10.5)
        doc.ln(4)
    return bytes(doc.output())
