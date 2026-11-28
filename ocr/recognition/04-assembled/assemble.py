from pathlib import Path
import json
from urllib.parse import quote

out = Path(__file__).resolve().parent
detection = out.parent.parent / 'text_detection' / '05-opencv-doclayout'
recognition = out.parent / '03-qwen235-hybrid'
pages = json.loads((detection / 'boxes.json').read_text())
ocr = json.loads((recognition / 'transcripts.json').read_text())

def reading_order(blocks):
    rows = []
    for index, block in enumerate(blocks, 1):
        x, y, r, b = block['bbox']
        item = (index, x, y, r, b)
        for row in rows:
            # Neighbors may have different top edges, as in a tall fraction.
            if all(
                (r <= ox or oright <= x)
                and min(b, ob) - max(y, oy) >= 0.55 * min(b-y, ob-oy)
                for _, ox, oy, oright, ob in row
            ):
                row.append(item)
                break
        else:
            rows.append([item])
    return [i for row in rows for i, *_ in sorted(row, key=lambda item: item[1])]

notes = {
    '21': 'Блоки 02 и 03 передают похожие формулы, но на фото это две отдельные строки. В блоке 02 модель заменила начало «при x → a» записью предела. Ответ модели сохранён для сверки.',
    '36': 'Блок 07 повторно захватил начало строки блока 08 у нижнего края. В сборке оставлена версия из блока 08, где строка видна целиком.',
    '38': 'Левая часть выкладки (02) поставлена перед правой (01). Ноль со стрелкой внутри блока 01 и отдельное «= 0» в блоке 03 относятся к разным штрихам. Оба сохранены.',
}
parts = ['# МКР 4. Собранные расшифровки',
         'Блоки на одной строке идут слева направо. Текст Qwen 235B сохранён, кроме одного повтора из поля соседней вырезки. Ссылки ведут на изображения с рамкой.']
seen = set()
for name, blocks in pages.items():
    order = reading_order(blocks)
    print(name, order)
    parts.extend([f'## Работа {name}', notes[name]])
    for number in order:
        block = f'block-{number:02}'
        key = f'{name}/{block}'
        assert key not in seen
        seen.add(key)
        text = ocr[key]['text']
        if key == '36/block-07':
            main, duplicate = text.rsplit('\n', 1)
            assert 'асимпт.' in duplicate
            text = main
        tick = chr(96)
        fence = tick * max(3, 1 + max(len(line)-len(line.lstrip(tick)) for line in text.splitlines()))
        path = Path('..') / recognition.name / 'inputs' / name / f'{block}.png'
        assert (out / path).is_file()
        parts.extend([f'[Блок {number:02}]({quote(path.as_posix())})', f'{fence}text\n{text}\n{fence}'])
assert seen == set(ocr)
(out / 'report.md').write_text('\n\n'.join(parts)+'\n', encoding='utf-8')
