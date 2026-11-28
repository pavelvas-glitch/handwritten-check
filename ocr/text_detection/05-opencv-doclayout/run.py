from pathlib import Path
import json
from collections import Counter
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

out = Path(__file__).resolve().parent
source = out.parent / '04-detector-comparison'
baseline = json.loads((source / 'opencv.json').read_text())
layout = json.loads((source / 'yolo.json').read_text())
font = ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf', 19)
canvas = Image.new('RGB', (1500, 1750), '#eeeeee')
draw = ImageDraw.Draw(canvas)
results = {}

def rectangle(points, width, height):
    x, y = np.array(points).T
    return (max(0, int(np.floor(x.min()))), max(0, int(np.floor(y.min()))),
            min(width, int(np.ceil(x.max()))), min(height, int(np.ceil(y.max()))))

for index, name in enumerate(baseline):
    image = Image.open(source / f'{name}.png').convert('RGB')
    width, height = image.size
    ink = np.asarray(image.convert('L')) < 155
    old = [rectangle(r['points'], width, height) for r in baseline[name]]
    proposed = [(rectangle(r['points'], width, height), r['label']) for r in layout[name]]
    printed_boxes = {box for box, label in proposed if label == 'printed'}
    base_mask = np.zeros_like(ink)
    for x, y, r, b in old:
        base_mask[y:b, x:r] = True
    claimed = np.zeros_like(ink)
    accepted = []
    for (x, y, r, b), label in sorted(proposed, key=lambda item: -(item[0][2]-item[0][0])*(item[0][3]-item[0][1])):
        if (x, y, r, b) in printed_boxes or claimed[y:b, x:r].all():
            continue
        if label not in ('handwritten', 'formula') or not (ink & base_mask)[y:b, x:r].any():
            continue
        accepted.append({'bbox': [x, y, r, b], 'source': 'DocLayout'})
        claimed[y:b, x:r] = True

    printed = np.zeros_like(ink)
    for (x, y, r, b), label in proposed:
        if label == 'printed':
            printed[y:b, x:r] = True
    missing = ink & base_mask & ~claimed & ~printed
    for x, y, r, b in old:
        mask = missing[y:b, x:r].astype(np.uint8)
        # Group leftover ink into horizontal bands within the original OpenCV block.
        active = (mask.sum(axis=1) >= 3).astype(np.uint8)
        active = cv2.morphologyEx(active[:, None], cv2.MORPH_CLOSE,
                                  np.ones((13, 1), np.uint8)).ravel()
        edges = np.flatnonzero(np.diff(np.r_[0, active, 0]))
        for top, bottom in zip(edges[::2], edges[1::2]):
            yy, xx = np.nonzero(mask[top:bottom])
            if xx.size < 35 or bottom - top < 8:
                continue
            accepted.append({'bbox': [max(x, x + int(xx.min()) - 5), max(y, y + int(top) - 5),
                                      min(r, x + int(xx.max()) + 6), min(b, y + int(bottom) + 5)],
                             'source': 'OpenCV'})

    accepted.sort(key=lambda row: (row['bbox'][1], row['bbox'][0]))
    results[name] = accepted
    target = out / name
    target.mkdir(exist_ok=True)
    for stale in target.glob('block-*.png'):
        if int(stale.stem.split('-')[-1]) > len(accepted):
            stale.unlink()
    for n, row in enumerate(accepted, 1):
        l, t, r, b = row['bbox']
        image.crop((max(0,l-20),max(0,t-20),min(width,r+20),min(height,b+20))).save(target / f'block-{n:02}.png')
    views = [
        ('OpenCV', [(box,'#c32949') for box in old]),
        ('DocLayout-YOLO', [(box, '#3854b1' if label == 'printed' else '#088275') for box,label in proposed]),
        ('Гибрид', [(row['bbox'],'#088275' if row['source']=='DocLayout' else '#de7900') for row in accepted]),
    ]
    for col, (title, boxes) in enumerate(views):
        tile = image.copy()
        tile.thumbnail((475, 530))
        x, y = col * 500 + 10, index * 575 + 44
        canvas.paste(tile,(x,y))
        draw.text((x,y-28),f'{name} · {title} · {len(boxes)}',font=font,fill='black')
        for l,t,r,b in (box for box,_ in boxes):
            assert 0 <= l < r <= width and 0 <= t < b <= height
        for (l,t,r,b), color in boxes:
            draw.rectangle((x+l*tile.width/width,y+t*tile.height/height,
                            x+r*tile.width/width,y+b*tile.height/height),outline=color,width=2)
    print(name, Counter(row['source'] for row in accepted))
canvas.save(out / 'comparison.png')
with Image.open(out / 'comparison.png') as check:
    check.verify()
(out / 'boxes.json').write_text(json.dumps(results, indent=2))
