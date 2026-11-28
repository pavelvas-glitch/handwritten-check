"""Страница: выравнивание листа → «чернила» → блоки OpenCV → один запрос (вся страница + все блоки).

Перенесено из work/ocr/recognition/05-flat-opencv-page.
"""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw


# ---------- 1. выравнивание листа ----------

def text_angle(img: Image.Image, top: int = 8) -> tuple[float, list[float]]:
    """Наклон по нескольким самым длинным строкам текста: медиана их углов.
    Возвращает 0, если строк мало или их углы не согласуются (разброс > 1°)."""
    ink = clean_strokes(np.asarray(make_ink(img).convert('L')))
    h, w = ink.shape
    lines = cv2.dilate(ink.astype(np.uint8), cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 25), 3)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(lines)
    cand = []
    for i in range(1, n):
        bw, bh = st[i, 2], st[i, 3]
        if bw < w * .25 or bh > h * .06 or bw / max(bh, 1) < 6:  # длинная и низкая — строка, а не формула-этаж
            continue
        ys, xs = np.nonzero(lab == i)
        # прямая через центры столбцов строки (устойчивее, чем minAreaRect по всем пикселям)
        cols = np.unique(xs)
        if len(cols) < 20:
            continue
        cy = np.array([ys[xs == c].mean() for c in cols[::4]])
        k = np.polyfit(cols[::4].astype(float), cy, 1)[0]
        cand.append((bw, float(np.degrees(np.arctan(k)))))
    cand.sort(reverse=True)
    angs = [a for _, a in cand[:top]]
    if len(angs) < 3:
        return 0.0, angs
    med = float(np.median(angs))
    close = [a for a in angs if abs(a - med) <= 1.0]
    if len(close) < max(3, int(.6 * len(angs))):
        return 0.0, angs
    return float(np.mean(close)), angs


def deskew(img: Image.Image) -> Image.Image:
    ang, _ = text_angle(img)
    if abs(ang) < .4:
        return img
    return img.rotate(ang, resample=Image.BICUBIC, expand=True, fillcolor=(255, 255, 255))


def flatten_page(img: Image.Image, pad: float = .012) -> tuple[Image.Image, np.ndarray | None]:
    rgb = np.asarray(img.convert('RGB'))
    H, W = rgb.shape[:2]
    s = 900 / max(H, W)
    small = cv2.resize(rgb, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    sat = cv2.GaussianBlur(hsv[:, :, 1], (0, 0), 3)
    val = cv2.GaussianBlur(hsv[:, :, 2], (0, 0), 3)
    t, _ = cv2.threshold(sat, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    mask = ((sat < max(25, min(t, 70))) & (val > 60)).astype(np.uint8) * 255  # бумага серая и в тени
    k = max(9, int(min(small.shape[:2]) * .03)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts:
        return img, None
    c = max(cnts, key=cv2.contourArea)
    if cv2.contourArea(c) < .3 * mask.size:
        return img, None
    hull = cv2.convexHull(c).reshape(-1, 2).astype(np.float32)
    ssum, sdiff = hull.sum(1), hull[:, 1] - hull[:, 0]
    quad = np.float32([hull[ssum.argmin()], hull[sdiff.argmin()], hull[ssum.argmax()], hull[sdiff.argmax()]])  # TL TR BR BL
    sh, sw = small.shape[:2]
    m = .02 * max(sh, sw)
    if (quad[:, 0] < m).any() or (quad[:, 0] > sw - m).any() or (quad[:, 1] < m).any() or (quad[:, 1] > sh - m).any():
        return deskew(img), None  # лист выходит за кадр: углов нет, только поворот по строкам
    c0 = quad.mean(axis=0)
    quad = (c0 + (quad - c0) * (1 + pad)) / s  # небольшой запас наружу
    wq = int(max(np.linalg.norm(quad[0] - quad[1]), np.linalg.norm(quad[3] - quad[2])))
    hq = int(max(np.linalg.norm(quad[0] - quad[3]), np.linalg.norm(quad[1] - quad[2])))
    M = cv2.getPerspectiveTransform(quad, np.float32([[0, 0], [wq, 0], [wq, hq], [0, hq]]))
    out = cv2.warpPerspective(rgb, M, (wq, hq), borderMode=cv2.BORDER_REPLICATE)
    return Image.fromarray(out), quad


# ---------- 2. «чернила» ----------

def make_ink(page: Image.Image) -> Image.Image:
    from core import enhance_ink, level_lighting  # ленивый импорт: core импортирует этот модуль
    return enhance_ink(Image.fromarray(level_lighting(np.asarray(page.convert('RGB')))))


# ---------- 3. блоки только OpenCV ----------

def edge_lines(ink: np.ndarray) -> np.ndarray:
    h, w = ink.shape
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    bw, bh, area = st[:, 2], st[:, 3], st[:, 4]
    thick = area / np.maximum(1, np.maximum(bw, bh))
    edge = ((bh > h * .12) & (bw < bh / 8) | (bw > w * .25) & (bh < bw / 12)) & (thick < 8)
    edge[0] = False
    return edge[lab]


def clean_strokes(gray: np.ndarray) -> np.ndarray:
    """Штрихи текста: без кромок листов (длинные и почти пустые компоненты) и пылинок."""
    h, w = gray.shape
    strokes = gray < 140
    strokes &= ~edge_lines(strokes)
    n, lab, st, _ = cv2.connectedComponentsWithStats(strokes.astype(np.uint8))
    bw_, bh_, area_ = st[:, 2], st[:, 3], st[:, 4]
    fill = area_ / np.maximum(1, bw_ * bh_)
    sheet_edge = ((bw_ > w * .3) | (bh_ > h * .2)) & (fill < .06)
    keep = (area_ >= max(6, w * h // 200000)) & ~sheet_edge
    keep[0] = False
    return keep[lab]


def find_blocks(ink_img: Image.Image) -> list[list[int]]:
    gray = np.asarray(ink_img.convert('L'))
    h, w = gray.shape
    strokes = clean_strokes(gray)
    s8 = strokes.astype(np.uint8)
    # буквы → слова → строки
    blob = cv2.dilate(s8, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 28), max(3, h // 220))))
    n, lab, st, _ = cv2.connectedComponentsWithStats(blob)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, _ = st[i]
        ink_px = int(s8[y:y + bh, x:x + bw].sum())
        side = x < w * .04 or x + bw > w * .96          # у левого/правого края
        top_bottom = y < h * .015 or y + bh > h * .985   # у верхнего/нижнего края
        # кромки листа: вертикальные полосы по бокам и горизонтальные сверху/снизу.
        # Обычная длинная строка, которая просто начинается у левого края, — не кромка.
        edge_strip = (side and bh / bw > 5) or (top_bottom and bw / bh > 5)
        if ink_px < 120 or bw < w * .025 or edge_strip or ((side or top_bottom) and ink_px / (bw * bh) < .03):
            continue
        boxes.append([x, y, x + bw, y + bh])
    # куски одной строки — в одну рамку
    boxes.sort(key=lambda b: (b[1] + b[3]) / 2)
    merged: list[list[int]] = []
    for b in boxes:
        for m in merged:
            ov = min(m[3], b[3]) - max(m[1], b[1])
            if ov > .55 * min(m[3] - m[1], b[3] - b[1]):
                m[:] = [min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])]
                break
        else:
            merged.append(list(b))
    # высокие блоки (несколько строк) — по просветам горизонтальной проекции
    heights = sorted(b[3] - b[1] for b in merged) or [h // 30]
    line_h = max(h // 60, heights[len(heights) // 3])
    out = []
    for x1, y1, x2, y2 in merged:
        if y2 - y1 < 1.9 * line_h:
            out.append([x1, y1, x2, y2])
            continue
        prof = cv2.GaussianBlur(s8[y1:y2, x1:x2].sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 9), 0).ravel()
        # дробные черты: длинные тонкие горизонтальные штрихи — рядом с ними не режем (числитель/знаменатель)
        bars = []
        nb, lb, sb, _ = cv2.connectedComponentsWithStats(s8[y1:y2, x1:x2])
        for q in range(1, nb):
            if sb[q, 2] >= max(.06 * w, 2.5 * sb[q, 3]) and sb[q, 3] <= .35 * line_h:
                bars.append(sb[q, 1] + sb[q, 3] / 2)
        thr, cuts, k = .12 * prof.max(), [], int(.6 * line_h)
        while k < len(prof) - .6 * line_h:
            win = prof[k:k + int(.8 * line_h)]
            j = k + int(np.argmin(win)) if len(win) else k
            if prof[j] <= thr and not any(abs(j - by) < .75 * line_h for by in bars):
                cuts.append(j)
                k = j + int(.6 * line_h)
            else:
                k += max(1, int(.3 * line_h))
        for a, b_ in zip([0] + cuts, cuts + [len(prof)]):
            seg = s8[y1 + a:y1 + b_, x1:x2]
            cols = np.flatnonzero(seg.sum(axis=0))
            if seg.sum() >= 60 and len(cols):
                out.append([x1 + int(cols[0]), y1 + a, x1 + int(cols[-1]), y1 + b_])
    def junk(b):
        bw, bh = b[2] - b[0], b[3] - b[1]
        fill = s8[b[1]:b[3], b[0]:b[2]].sum() / max(1, bw * bh)
        cx, cy = (b[0] + b[2]) / 2, (b[1] + b[3]) / 2
        edge = cx < w * .07 or cx > w * .93 or cy > h * .9 or cy < h * .04
        return fill < .02 or (edge and (bw < w * .15 or fill < .06))
    out = [b for b in out if not junk(b)]
    # сильно налезающие рамки — одна формула в нескольких рамках: объединяем
    changed = True
    while changed:
        changed = False
        for i in range(len(out)):
            for j in range(i + 1, len(out)):
                a, b = out[i], out[j]
                yov = min(a[3], b[3]) - max(a[1], b[1])
                xov = min(a[2], b[2]) - max(a[0], b[0])
                if (yov > .4 * min(a[3] - a[1], b[3] - b[1]) and
                        xov > .3 * min(a[2] - a[0], b[2] - b[0])):
                    out[i] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    out.pop(j)
                    changed = True
                    break
            if changed:
                break
    # мелкие куски (индексы суммы, «k=0», хвосты дробей) — к формуле над/под ними
    out.sort(key=lambda b: (b[3] - b[1]) * (b[2] - b[0]))
    changed = True
    while changed:
        changed = False
        for i, a in enumerate(out):
            ah, aw = a[3] - a[1], a[2] - a[0]
            if not (ah < .8 * line_h and aw < w * .15):  # «мелкий» = узкий И ниже строки (k=0, индексы)
                continue
            best = None
            for j, b in enumerate(out):
                if i == j or (b[3] - b[1]) * (b[2] - b[0]) <= ah * aw:
                    continue
                xov = min(a[2], b[2]) - max(a[0], b[0])
                gap = max(b[1] - a[3], a[1] - b[3], 0)
                if xov > .5 * aw and gap <= .6 * line_h:
                    best = j if best is None or gap < max(out[best][1] - a[3], a[1] - out[best][3], 0) else best
            if best is not None:
                b = out[best]
                out[best] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                out.pop(i)
                changed = True
                break
    pad = max(3, h // 300)
    return sorted([[int(max(0, a - pad)), int(max(0, b - pad)), int(min(w, c + pad)), int(min(h, d + pad))] for a, b, c, d in out],
                  key=lambda r: (r[1], r[0]))


def framed_crop(ink_img: Image.Image, box: list[int], pad: int = 8) -> Image.Image:
    w, h = ink_img.size
    x1, y1, x2, y2 = box
    cx1, cy1, cx2, cy2 = max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)
    crop = ink_img.convert('RGB').crop((cx1, cy1, cx2, cy2))
    ImageDraw.Draw(crop).rectangle([x1 - cx1, y1 - cy1, x2 - cx1 - 1, y2 - cy1 - 1], outline=(220, 30, 30), width=2)
    return crop



# ---------- 4. один запрос: страница + все блоки ----------

PROMPT = r"""Ты переписываешь рукописную контрольную по математике — дословно, как сканер. Ниже: (1) вся страница после обработки — для контекста; (2) вырезки блоков рукописи этой страницы по порядку, на каждой красная рамка — основной блок.

ЧТО ВЕРНУТЬ
• header — шапка работы: name — ФИО так, как написано от руки; group — только шифр группы, без слова «Группа» (например «ТАДБ 262»); condition — печатное условие задачи целиком.
• blocks — список РОВНО из стольких элементов, сколько блоков (число указано ниже), по порядку: n — номер блока от 1, text — всё, что написано от руки внутри его красной рамки. Пустые блоки тоже включай с text "" — номера не сдвигай и не пропускай.

ПОЛНОТА
• Перепиши ВСЁ внутри рамки, ничего не пропускай: каждую строку, подписи под и над формулами, стрелки с пометками, ответ.
• Зачёркнутое тоже перепиши: если читается — ~~текст~~, если нет — ~~[неразборчиво]~~.
• Одна рукописная строка = одна строка ответа (\n между строками). Порядок — сверху вниз, слева направо.

ДОСЛОВНОСТЬ
• Не решай, не исправляй, не упрощай, не продолжай мысль, не додумывай. Ошибки автора сохраняй (например, 0/1 остаётся дробью).
• Нечитаемое место — [неразборчиво].
• Страницу целиком используй, чтобы разобрать почерк. Строку, которая видна краем в вырезке, но лежит вне её красной рамки, в этот блок не пиши — она относится к другому блоку.
• Шапку и печатное условие в blocks не повторяй. Если в рамке только шапка или печатный текст — пустая строка "".

ФОРМАТ ФОРМУЛ (строго, и в blocks, и в condition)
• Формула пишется в LaTeX и ВСЕГДА обрамляется одиночными долларами: $...$. Слова — обычным текстом вне долларов.
• ЗАПРЕЩЕНО: \( \), \[ \], $$, \begin{aligned}, \begin{array}, & и \\ вне системы.
• Система (фигурная скобка) — только так, целиком внутри одной пары долларов: $\begin{cases} x^{1-2x}, & x \neq 0 \\ 0, & x = 0 \end{cases}$
• Многострочную выкладку пиши отдельными строками, каждая строка со своими $...$.
• В JSON обратный слэш удваивай: "\\frac", "\\lim", "\\begin{cases}".

Пример строки text: "при $x \\neq 0$: $f'(0^+) = \\lim_{x \\to 0^+} \\frac{f(x) - 0}{x - 0}$"

Верни только JSON, без пояснений до и после:
{"header": {"name": "...", "group": "...", "condition": "..."}, "blocks": [{"n": 1, "text": "..."}, {"n": 2, "text": "..."}]}"""


def img_part(im: Image.Image, max_side: int = 1400) -> dict:
    import base64, io
    im = im.convert('RGB').copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=88)
    return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()}}


def recognize(ink_img: Image.Image, boxes: list[list[int]], model: str) -> dict:
    content = [{'type': 'text', 'text': PROMPT + f'\n\nВсего блоков: {len(boxes)} — в blocks должно быть ровно {len(boxes)} элементов, n от 1 до {len(boxes)}.'},
               {'type': 'text', 'text': 'Вся страница:'}, img_part(ink_img)]
    for k, b in enumerate(boxes, 1):
        content += [{'type': 'text', 'text': f'Блок {k}:'}, img_part(framed_crop(ink_img, b), 900)]
    from core import chat_json
    from schemas import PageResult
    res = chat_json(model, content, PageResult, max_tokens=8000)
    got = res.blocks
    if len(got) == len(boxes):            # ровно по элементу на блок — сопоставляем по порядку
        mapped = {str(k): b.text for k, b in enumerate(got, 1)}
    else:                                  # иначе по номерам; нумерация с нуля — сдвиг на 1
        shift = 1 if got and min(b.n for b in got) == 0 else 0
        mapped = {str(b.n + shift): b.text for b in got}
    return {'header': res.header.model_dump(), 'blocks': mapped}


