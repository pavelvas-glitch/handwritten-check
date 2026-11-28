from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import base64
import json
import os
from urllib.parse import quote
import urllib.request

root = Path(__file__).resolve().parents[4]
out = Path(__file__).resolve().parent
blocks = sorted((out / 'inputs').glob('*/block-*.png'))
assert len(blocks) == 14
key = next(line.split('=', 1)[1].strip().strip('"\'') for line in (root / '.env').read_text().splitlines() if line.startswith('OPENROUTER_API_KEY='))
prompt = """Дословно перепиши всё видимое рукописное содержание этой вырезки контрольной. Сохрани порядок и переносы строк, исходный вид выражений, числители и знаменатели, индексы, степени, знаки и ошибки автора. Для формул можно использовать LaTeX. Не решай задачу, не исправляй, не упрощай (например, 0/1 оставь дробью), не продолжай мысль и не додумывай обрезанное. Зачёркнутое перепиши, если читается. Где прочитать невозможно, поставь [неразборчиво]. Красная рамка обозначает основной блок. Переписывай только записи, принадлежащие основному блоку. За рамкой используй поля только для завершения символов и формул, которые начинаются внутри рамки. Игнорируй отдельные соседние строки и случайные обрывки за рамкой. Верни только транскрипцию, без вступления, комментариев и печатного условия."""
def transcribe(block):
    encoded = base64.b64encode(block.read_bytes()).decode()
    payload = dict(model='qwen/qwen3-vl-235b-a22b-instruct',temperature=0,max_tokens=1500,messages=[dict(role='user',content=[dict(type='text',text=prompt),dict(type='image_url',image_url=dict(url='data:image/png;base64,'+encoded))])])
    request = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', json.dumps(payload).encode(), {'Authorization':'Bearer '+key,'Content-Type':'application/json'})
    error = ''
    for _ in range(2):
        try:
            with urllib.request.urlopen(request,timeout=50) as response:
                reply=json.load(response)
            choice=reply['choices'][0]
            content=choice['message']['content'].strip()
            if not content or choice.get('finish_reason')=='length':
                raise ValueError('Пустой или обрезанный ответ')
            return dict(text=content,provider=reply.get('provider'))
        except Exception as exc:
            error=str(exc)
    return dict(error=error)

cache=out/'transcripts.json'
results=json.loads(cache.read_text()) if cache.exists() else {}
pending=[b for b in blocks if 'text' not in results.get(f'{b.parent.name}/{b.stem}',{})]
with ThreadPoolExecutor(4) as pool:
    for block,result in zip(pending,pool.map(transcribe,pending)):
        results[f'{block.parent.name}/{block.stem}']=result
        cache.write_text(json.dumps(results,ensure_ascii=False,indent=2))
parts = [
    '# Дословная расшифровка МКР 4',
    'Qwen3-VL-235B. Для каждого блока приведены вырезка OpenCV с запасом 20 px и исходный ответ модели.',
]
baseline = json.loads((out.parent / "01-qwen235/transcripts.json").read_text())
sample = None
for block in blocks:
    if sample != block.parent.name:
        sample = block.parent.name
        parts.append(f'## Работа {sample}')
    record = results[f'{sample}/{block.stem}']
    path = quote(os.path.relpath(block, out))
    text = record.get('text', record.get('error', ''))
    fence = chr(96) * max(3, 1 + max((len(line) - len(line.lstrip(chr(96))) for line in text.splitlines()), default=0))
    previous = baseline[f"{sample}/{block.stem}"]["text"]
    parts.extend([
        f'### Блок {block.stem.split("-")[-1]}',
        f'![Вырезка блока]({path})',
        'С рамкой',
        f'{fence}text\n{text}\n{fence}',
        "Без рамки",
        f"{fence}text\n{previous}\n{fence}",
    ])
(out / 'report.md').write_text('\n\n'.join(parts) + '\n', encoding='utf-8')
print('Готово',sum('text' in r for r in results.values()),'из',len(blocks))
print([(k,v['error']) for k,v in results.items() if 'error' in v])
