"""Поиск строк рукописи на фото (локально, OpenCV) для построчной расшифровки и подсветки."""

from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont


def paper_mask(rgb: np.ndarray) -> np.ndarray:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1] < 70) & (hsv[:, :, 2] > 120)).astype(np.uint8) * 255
    k = max(15, min(rgb.shape[:2]) // 40)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n <= 1:
        return np.ones(rgb.shape[:2], bool)
    big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (labels == big).astype(np.uint8)
    m = cv2.erode(m, np.ones((k, k), np.uint8))  # отступ от края листа
    return m.astype(bool)


def find_lines(original: Image.Image, ink: Image.Image) -> list[list[int]]:
    """Рамки строк [x1, y1, x2, y2] в пикселях исходного фото, сверху вниз."""
    rgb = np.asarray(original.convert('RGB'))
    gray = np.asarray(ink.convert('L').resize(original.size))
    h, w = gray.shape
    strokes = (gray < 110) & paper_mask(rgb)
    strokes = strokes.astype(np.uint8)
    # убрать мелкий мусор
    n, labels, stats, _ = cv2.connectedComponentsWithStats(strokes)
    keep = stats[:, cv2.CC_STAT_AREA] >= max(6, w * h // 200000)
    keep[0] = False
    strokes = keep[labels].astype(np.uint8)
    # склеить буквы в слова и слова в строки
    blob = cv2.dilate(strokes, cv2.getStructuringElement(cv2.MORPH_RECT, (max(25, w // 28), max(3, h // 220))))
    n, labels, stats, _ = cv2.connectedComponentsWithStats(blob)
    boxes = []
    for i in range(1, n):
        x, y, bw, bh, area = stats[i]
        if bw < w * .03 or bh < h * .008:
            continue
        boxes.append([x, y, x + bw, y + bh])
    # объединить рамки, которые сильно перекрываются по вертикали (одна строка, разорванная пробелом)
    boxes.sort(key=lambda b: (b[1] + b[3]) / 2)
    merged: list[list[int]] = []
    for b in boxes:
        for m in merged:
            overlap = min(m[3], b[3]) - max(m[1], b[1])
            if overlap > .55 * min(m[3] - m[1], b[3] - b[1]):
                m[:] = [min(m[0], b[0]), min(m[1], b[1]), max(m[2], b[2]), max(m[3], b[3])]
                break
        else:
            merged.append(list(b))
    # мусор: узкие рамки у краёв листа и почти пустые рамки
    clean = []
    for x1, y1, x2, y2 in merged:
        ink = int(strokes[y1:y2, x1:x2].sum())
        near_edge = x1 < w * .07 or x2 > w * .93 or y2 > h * .97
        if ink < 120 or (near_edge and (x2 - x1) < w * .12):
            continue
        clean.append([x1, y1, x2, y2])
    # высокие блоки (несколько строк) режем по просветам горизонтальной проекции
    heights = sorted(b[3] - b[1] for b in clean) or [h // 30]
    line_h = max(h // 60, heights[len(heights) // 3])
    out = []
    for x1, y1, x2, y2 in clean:
        if y2 - y1 < 1.9 * line_h:
            out.append([x1, y1, x2, y2])
            continue
        prof = cv2.GaussianBlur(strokes[y1:y2, x1:x2].sum(axis=1).astype(np.float32).reshape(-1, 1), (1, 9), 0).ravel()
        thr = .12 * prof.max()
        cuts, k = [], int(.6 * line_h)
        while k < len(prof) - .6 * line_h:
            win = prof[k:k + int(.8 * line_h)]
            j = k + int(np.argmin(win)) if len(win) else k
            if prof[j] <= thr:
                cuts.append(j)
                k = j + int(.6 * line_h)
            else:
                k += max(1, int(.3 * line_h))
        edges = [0] + cuts + [len(prof)]
        for a_, b_ in zip(edges, edges[1:]):
            seg = strokes[y1 + a_:y1 + b_, x1:x2]
            cols = np.flatnonzero(seg.sum(axis=0))
            if seg.sum() < 60 or not len(cols):
                continue
            out.append([x1 + int(cols[0]), y1 + a_, x1 + int(cols[-1]), y1 + b_])
    merged = sorted(out, key=lambda b: (b[1], b[0]))
    pad = max(3, h // 300)
    return [[max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)] for x1, y1, x2, y2 in merged]


def numbered(image: Image.Image, boxes: list[list[int]]) -> Image.Image:
    """Фото с пронумерованными рамками строк — для запроса к модели."""
    im = image.convert('RGB').copy()
    dr = ImageDraw.Draw(im)
    size = max(14, im.height // 55)
    try:
        font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial Bold.ttf', size)
    except OSError:
        font = ImageFont.load_default()
    for k, (x1, y1, x2, y2) in enumerate(boxes, 1):
        dr.rectangle([x1, y1, x2, y2], outline=(230, 40, 40), width=2)
        tx = max(0, x1 - size * 1.6)
        dr.rectangle([tx, y1, tx + size * 1.5, y1 + size * 1.15], fill=(230, 40, 40))
        dr.text((tx + 2, y1), str(k), fill='white', font=font)
    return im


def _overlap(a, b, min_frac: float) -> bool:
    """Рамки пересекаются заметно: площадь пересечения >= min_frac от меньшей рамки."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return False
    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return ix * iy >= min_frac * max(small, 1e-12)


def join_dedup(first: str, second: str, sim: float = .7) -> str:
    """Склеивает тексты двух блоков, пропуская почти одинаковые строки (оставляет более полную)."""
    import difflib
    import re as _re
    flat = lambda t: _re.sub(r'[^0-9a-zа-яё]', '', t.lower())
    out: list[str] = []
    for line in first.split('\n') + second.split('\n'):
        f = flat(line)
        if not f:
            if out and out[-1].strip():
                out.append(line)
            continue
        dup = next((i for i, o in enumerate(out) if flat(o) and (f in flat(o) or flat(o) in f or
                    difflib.SequenceMatcher(None, f, flat(o)).ratio() >= sim)), None)
        if dup is None:
            out.append(line)
        elif len(f) > len(flat(out[dup])):
            out[dup] = line
    return '\n'.join(out).strip()


def merge_overlapping(items: list[dict], min_frac: float = .25, key: str = 'bbox') -> list[dict]:
    """Сливает пересекающиеся и вложенные рамки в одну общую, пока есть что сливать.
    Тексты (если есть): вложенный блок поглощается внешним, у пересекающихся — склеиваются сверху вниз."""
    items = [dict(it) for it in items]
    changed = True
    while changed:
        changed = False
        for i in range(len(items)):
            for j in range(i + 1, len(items)):
                a, b = items[i][key], items[j][key]
                if not _overlap(a, b, min_frac):
                    continue
                union = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                merged = {**items[i], key: union}
                if 'text' in items[i] or 'text' in items[j]:
                    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])
                    ta, tb = items[i].get('text', ''), items[j].get('text', '')
                    if _overlap(a, b, .9):  # одна рамка почти целиком в другой — текст внешней
                        merged['text'] = ta if area(a) >= area(b) else tb
                    else:
                        first, second = (ta, tb) if a[1] <= b[1] else (tb, ta)
                        merged['text'] = join_dedup(first, second)
                items[i] = merged
                items.pop(j)
                changed = True
                break
            if changed:
                break
    return items
