"""Эксперимент: выравнивание листа → «чернила» → блоки только OpenCV → один запрос (вся страница + все блоки).

Запуск: work/app/.venv/bin/python run.py [--llm]
Без --llm считает только выравнивание и блоки (без запросов к API).
"""

import json
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parent
APP = OUT.parents[2] / 'app'
sys.path.insert(0, str(APP))
import core  # noqa: E402

PROJECT = 'МКР 7'
STUDENTS = ('басак', 'баск', 'валиев', 'чури', 'гуре', 'винс')
MODEL = core.OCR_MODEL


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
    return core.enhance_ink(Image.fromarray(core.level_lighting(np.asarray(page.convert('RGB')))))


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
        near_edge = x < w * .04 or x + bw > w * .96 or y < h * .015 or y + bh > h * .985
        if ink_px < 120 or bw < w * .025 or (near_edge and (max(bw / bh, bh / bw) > 5 or ink_px / (bw * bh) < .03)):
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
        thr, cuts, k = .12 * prof.max(), [], int(.6 * line_h)
        while k < len(prof) - .6 * line_h:
            win = prof[k:k + int(.8 * line_h)]
            j = k + int(np.argmin(win)) if len(win) else k
            if prof[j] <= thr:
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
        edge = cx < w * .07 or cx > w * .93 or cy > h * .9
        return fill < .02 or (edge and (bw < w * .15 or fill < .06))
    out = [b for b in out if not junk(b)]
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

PROMPT = """Ниже: (1) вся страница письменной контрольной после обработки — для контекста; (2) вырезки блоков рукописи этой страницы по порядку, на каждой красная рамка — основной блок.

Задача — дословная расшифровка:
• header: шапка работы — ФИО и группа так, как написаны, и печатное условие задачи (формулы в LaTeX внутри $...$).
• blocks: для каждого блока по номеру — только то, что внутри его красной рамки. Сохраняй порядок и переносы строк, вид формул, знаки и ошибки автора. Формулы в LaTeX внутри $...$. Не решай, не исправляй, не упрощай, не додумывай. Зачёркнутое, если читается, — ~~текст~~. Нечитаемое — [неразборчиво].
• Страницу целиком используй, чтобы разобрать почерк и понять, к чему относится фрагмент. Каждая строка страницы должна попасть ровно в один блок: если строка видна краем в соседней вырезке, но вне её красной рамки — не переписывай её там.
• Шапку и печатное условие в blocks не повторяй. Если в блоке только шапка или печатный текст — пустая строка.

Верни только JSON: {"header": {"name": "...", "group": "...", "condition": "..."}, "blocks": {"1": "...", "2": "..."}}"""


def img_part(im: Image.Image, max_side: int = 1400) -> dict:
    import base64, io
    im = im.convert('RGB').copy()
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=88)
    return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()}}


def recognize(ink_img: Image.Image, boxes: list[list[int]]) -> dict:
    content = [{'type': 'text', 'text': PROMPT}, {'type': 'text', 'text': 'Вся страница:'}, img_part(ink_img)]
    for k, b in enumerate(boxes, 1):
        content += [{'type': 'text', 'text': f'Блок {k}:'}, img_part(framed_crop(ink_img, b), 900)]
    raw = core.chat(MODEL, content, max_tokens=8000)
    import re
    return core.parse_json(re.search(r'\{.*\}', raw, re.S).group(0))


# ---------- прогон ----------

def main(with_llm: bool) -> None:
    project = [p for p in core.list_projects() if p.load()['name'] == PROJECT][0]
    works = [w for w in project.works() if (w.load().get('student') or '').lower().startswith(STUDENTS)]
    results = json.loads((OUT / 'results.json').read_text()) if (OUT / 'results.json').exists() else {}
    for w in works:
        name = w.load()['student']
        d = OUT / w.path.name
        d.mkdir(exist_ok=True)
        page, quad = flatten_page(Image.open(w.original))
        page.save(d / 'flat.jpg', quality=92)
        ink = make_ink(page)
        ink.save(d / 'ink.png')
        boxes = find_blocks(ink)
        over = ink.convert('RGB')
        dr = ImageDraw.Draw(over)
        for k, (x1, y1, x2, y2) in enumerate(boxes, 1):
            dr.rectangle([x1, y1, x2, y2], outline=(220, 40, 40), width=3)
            dr.rectangle([x1, y1, x1 + 26, y1 + 18], fill=(220, 40, 40))
            dr.text((x1 + 4, y1 + 3), str(k), fill='white')
        over.save(d / 'blocks.png')
        orig = Image.open(w.original).convert('RGB')
        if quad is not None:
            ImageDraw.Draw(orig).polygon([tuple(p) for p in quad], outline=(40, 200, 60), width=6)
        orig.save(d / 'quad.jpg', quality=85)
        r = {'student': name, 'boxes': boxes, 'flattened': quad is not None}
        if with_llm:
            r['llm'] = recognize(ink, boxes)
        results[w.path.name] = {**results.get(w.path.name, {}), **r}
        ang, angs = text_angle(Image.open(w.original))
        print(name, '| перспектива' if quad is not None else f'| поворот {ang:.1f}° по строкам {[round(a, 1) for a in angs]}', '| блоков', len(boxes), flush=True)
    (OUT / 'results.json').write_text(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main('--llm' in sys.argv)
