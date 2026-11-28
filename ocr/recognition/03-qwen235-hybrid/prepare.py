from pathlib import Path
import json

from PIL import Image, ImageDraw

out = Path(__file__).resolve().parent
source = out.parent.parent / 'text_detection' / '05-opencv-doclayout'
for sample, rows in json.loads((source / 'boxes.json').read_text()).items():
    target = out / 'inputs' / sample
    target.mkdir(parents=True, exist_ok=True)
    with Image.open(source.parent / '04-detector-comparison' / f'{sample}.png') as page:
        for i, row in enumerate(rows, 1):
            name = f'block-{i:02}.png'
            with Image.open(source / sample / name) as crop:
                tile = crop.convert('RGB')
            left, top, right, bottom = row['bbox']
            x, y = max(0, left - 20), max(0, top - 20)
            assert tile.size == (min(page.width, right + 20) - x, min(page.height, bottom + 20) - y)
            ImageDraw.Draw(tile).rectangle((left-x, top-y, right-x-1, bottom-y-1), outline='#e32944')
            tile.save(target / name)
