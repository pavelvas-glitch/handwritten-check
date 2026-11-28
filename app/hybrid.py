"""Гибридный детектор блоков (как work/ocr/text_detection/05-opencv-doclayout), адаптированный к полному кадру.

1. Лист отделяется от стола, всё вне листа закрашивается белым.
2. DocLayout-YOLO даёт рамки рукописи и формул; печатные рамки выбрасываются (кроме шапки с ФИО).
3. Чернила внутри строк OpenCV, не покрытые DocLayout и печатью, добавляются отдельными блоками.
4. Блоки упорядочиваются: по строкам сверху вниз, в строке слева направо.
"""

from __future__ import annotations

import functools
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

from lines import merge_overlapping, paper_mask

WEIGHTS = Path(__file__).resolve().parent / 'models' / 'doclayout_best.pt'
PAD = 20  # поля вырезки, px (выбрано в 03-opencv-padding-20px)


@functools.lru_cache(maxsize=1)
def _model():
    os.environ.setdefault('YOLO_CONFIG_DIR', str(Path(__file__).resolve().parent / 'models' / '.yolo'))
    import torch
    from doclayout_yolo import YOLOv10
    load = torch.load
    torch.load = functools.partial(load, weights_only=False)  # собственный чекпоинт проекта
    try:
        return YOLOv10(str(WEIGHTS))
    finally:
        torch.load = load


def available() -> bool:
    try:
        _model()
        return True
    except Exception:  # noqa: BLE001
        return False


def _opencv_rows(ink: np.ndarray) -> list[tuple[int, int, int, int]]:
    """Строки OpenCV из пилота (baseline.find): маска чернил → группы строк по горизонтальной проекции."""
    h, w = ink.shape
    mask = ink.copy()
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask)
    keep = (stats[:, 4] >= 5) & (stats[:, 3] <= h * .5)
    keep[0] = False
    mask = np.uint8(keep[lab])
    act = cv2.morphologyEx(np.uint8(mask.sum(axis=1) >= 5)[:, None], cv2.MORPH_CLOSE, np.ones((13, 1), np.uint8)).ravel()
    out = []
    edges = np.flatnonzero(np.diff(np.r_[0, act, 0]))
    for y, z in zip(edges[::2], edges[1::2]):
        _, x = np.nonzero(mask[y:z])
        if z - y >= 12 and x.size >= 35:
            out.append((max(0, int(x.min()) - 5), max(0, int(y) - 5), min(w, int(x.max()) + 6), min(h, int(z) + 5)))
    return out


def edge_lines(ink: np.ndarray, w: int, h: int) -> np.ndarray:
    """Маска кромок листа на «чернилах»: тонкие и длинные компоненты (вертикальные и горизонтальные)."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(ink.astype(np.uint8))
    bw, bh, area = st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT], st[:, cv2.CC_STAT_AREA]
    thick = area / np.maximum(1, np.maximum(bw, bh))  # средняя толщина
    edge = ((bh > h * .12) & (bw < bh / 8) | (bw > w * .25) & (bh < bw / 12)) & (thick < 6)
    edge[0] = False
    return edge[lab]


def merge_same_line(blocks: list[dict], w: int, gap: float = .04) -> list[dict]:
    """Склеивает блоки на одной строке с небольшим горизонтальным промежутком."""
    blocks = [dict(b) for b in blocks]
    changed = True
    while changed:
        changed = False
        for i in range(len(blocks)):
            for j in range(len(blocks)):
                if i == j:
                    continue
                if blocks[j].get('source') != 'OpenCV':
                    continue  # приклеиваем только куски добора, строки DocLayout не склеиваем между собой
                a, b = blocks[i]['bbox'], blocks[j]['bbox']
                ov = min(a[3], b[3]) - max(a[1], b[1])
                small_h = min(a[3] - a[1], b[3] - b[1])
                dist = max(b[0] - a[2], a[0] - b[2])
                if ov >= .5 * small_h and dist <= gap * w:
                    blocks[i]['bbox'] = [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]
                    blocks.pop(j)
                    changed = True
                    break
            if changed:
                break
    return blocks


def detect(original: Image.Image, ink_img: Image.Image) -> list[dict]:
    """Блоки [{'bbox': [x1,y1,x2,y2] px, 'source': 'DocLayout'|'OpenCV', 'label': ...}] в порядке чтения."""
    w, h = original.size
    # работаем по «чернилам»: стол и тени там уже белые; остаются только кромки листа — тонкие длинные линии
    gray = np.asarray(ink_img.convert('L').resize((w, h))).copy()
    gray[edge_lines(gray < 155, w, h)] = 255
    page = Image.fromarray(gray).convert('RGB')
    ink = (gray < 155)
    inner = np.ones_like(ink)

    res = _model().predict(page, imgsz=1024, conf=.25, device='cpu', verbose=False)[0]
    proposed = [((max(0, int(l)), max(0, int(t)), min(w, int(np.ceil(r))), min(h, int(np.ceil(b)))), res.names[int(c)])
                for (l, t, r, b), c in zip(res.boxes.xyxy.tolist(), res.boxes.cls.tolist())]

    rows = _opencv_rows((ink & inner).astype(np.uint8))
    base = np.zeros_like(ink)
    for x, y, r, b in rows:
        base[y:b, x:r] = True
    header_y = h * .16  # шапка «Ф.И.О. … Группа …»: печатная, но с рукописным ФИО
    printed = np.zeros_like(ink)
    for (x, y, r, b), label in proposed:
        if label == 'printed' and y > header_y:
            printed[y:b, x:r] = True

    claimed = np.zeros_like(ink)
    blocks = []
    for (x, y, r, b), label in sorted(proposed, key=lambda it: -(it[0][2] - it[0][0]) * (it[0][3] - it[0][1])):
        if label not in ('handwritten', 'formula') or claimed[y:b, x:r].all() or not (ink & base)[y:b, x:r].any():
            continue
        blocks.append({'bbox': [x, y, r, b], 'source': 'DocLayout', 'label': label})
        claimed[y:b, x:r] = True

    # добор: все чернила листа, не покрытые DocLayout и печатью, склеиваются в фрагменты
    missing = (ink & inner & ~claimed & ~printed).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(missing)
    keep = st[:, cv2.CC_STAT_AREA] >= 6  # пылинки и шум
    keep[0] = False
    missing = keep[lab].astype(np.uint8)
    glue = cv2.dilate(missing, cv2.getStructuringElement(cv2.MORPH_RECT, (max(15, w // 45), max(5, h // 160))))
    n, lab, st, _ = cv2.connectedComponentsWithStats(glue)
    for i in range(1, n):
        x, y, bw, bh, _ = st[i]
        ink_px = int(missing[y:y + bh, x:x + bw].sum())
        if ink_px < 60 or (bw < w * .025 and bh < h * .025):
            continue
        ys, xs = np.nonzero(missing[y:y + bh, x:x + bw])
        x1, y1, x2, y2 = x + int(xs.min()), y + int(ys.min()), x + int(xs.max()), y + int(ys.max())
        cw, ch = x2 - x1 + 1, y2 - y1 + 1
        near_edge = x1 < w * .05 or x2 > w * .95 or y1 < h * .03 or y2 > h * .97
        density = ink_px / (cw * ch)
        if density < .035 or (near_edge and (max(cw / ch, ch / cw) > 4 or (cw < w * .08 and ch < h * .06))):
            continue  # кромки и тени стопки листов, пустые области
        blocks.append({'bbox': [max(0, x1 - 6), max(0, y1 - 6), min(w, x2 + 7), min(h, y2 + 7)],
                       'source': 'OpenCV', 'label': 'handwritten'})

    blocks = merge_overlapping(blocks)  # вложенные и пересекающиеся рамки — в одну
    blocks = merge_same_line(blocks, w)  # куски одной строки (например «lim [» слева) — к соседнему блоку
    blocks = merge_overlapping(blocks)
    # порядок чтения: строки по вертикальному перекрытию, внутри строки — слева направо
    blocks.sort(key=lambda bl: (bl['bbox'][1] + bl['bbox'][3]) / 2)
    lines: list[list[dict]] = []
    for bl in blocks:
        y1, y2 = bl['bbox'][1], bl['bbox'][3]
        for ln in lines:
            ly1, ly2 = min(o['bbox'][1] for o in ln), max(o['bbox'][3] for o in ln)
            if min(y2, ly2) - max(y1, ly1) > .5 * min(y2 - y1, ly2 - ly1):
                ln.append(bl)
                break
        else:
            lines.append([bl])
    return [bl for ln in lines for bl in sorted(ln, key=lambda o: o['bbox'][0])]


def framed_crop(ink_img: Image.Image, size: tuple[int, int], bbox: list[int], paper: np.ndarray | None = None) -> Image.Image:
    """Вырезка с полями PAD и красной рамкой основного блока (как 03-qwen235-hybrid/prepare.py)."""
    w, h = size
    page = ink_img.convert('RGB').resize(size)
    if paper is not None:
        arr = np.asarray(page).copy()
        arr[~paper] = 255
        page = Image.fromarray(arr)
    x1, y1, x2, y2 = bbox
    cx1, cy1, cx2, cy2 = max(0, x1 - PAD), max(0, y1 - PAD), min(w, x2 + PAD), min(h, y2 + PAD)
    crop = page.crop((cx1, cy1, cx2, cy2))
    ImageDraw.Draw(crop).rectangle([x1 - cx1, y1 - cy1, x2 - cx1 - 1, y2 - cy1 - 1], outline=(220, 30, 30), width=2)
    return crop
