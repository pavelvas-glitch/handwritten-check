"""Хранение проектов проверки, предобработка фото, OCR и черновое оценивание."""

from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import threading
from concurrent.futures import Future, ThreadPoolExecutor
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps

import lines as line_finder

APP_DIR = Path(__file__).resolve().parent
ROOT = APP_DIR.parents[1]  # папка «Technological Entrepreneurship»
PROJECTS = APP_DIR / 'projects'
LOCK = threading.RLock()  # work.json пишут и интерфейс, и фоновая очередь
IMAGE_EXT = {'.jpg', '.jpeg', '.png', '.heic', '.webp'}

# раньше: qwen/qwen3-vl-235b-a22b-instruct
OCR_MODEL = 'qwen/qwen3.7-plus'
GRADE_MODEL = 'anthropic/claude-haiku-5.5'

OCR_PROMPT = """Дословно перепиши всё рукописное содержание этой страницы контрольной сверху вниз, в порядке чтения. Сохрани порядок и переносы строк, исходный вид выражений, числители и знаменатели, индексы, степени, знаки и ошибки автора. Формулы записывай в LaTeX внутри $...$. Не решай задачу, не исправляй, не упрощай (например, 0/1 оставь дробью), не продолжай мысль и не додумывай. Зачёркнутое перепиши, если читается, и пометь как ~~зачёркнуто~~. Где прочитать невозможно, поставь [неразборчиво]. Печатное условие задания не переписывай. Верни только транскрипцию, без вступления и комментариев."""

GRADE_PROMPT = """Ты помогаешь преподавателю проверять письменную контрольную. Ниже эталонное решение, критерии оценивания в свободной форме и дословная расшифровка работы студента (возможны ошибки распознавания; [неразборчиво] — нечитаемое место).

1. Найди в шапке расшифровки ФИО студента и учебную группу (только шифр группы, например БТАДБ262, без названия контрольной). Если их нет, оставь пустые строки.
2. Если в эталоне несколько вариантов, определи вариант работы по условию в шапке или по содержанию решения и оценивай по нему. Выдели из текста критериев отдельные пункты с максимальным баллом каждого. Если максимум не указан, считай 1 балл.
3. Оцени работу строго по этим пунктам. Не додумывай то, чего нет в расшифровке. Если вывод зависит от неразборчивого места или ошибки распознавания, поставь doubt=true.

{rules}## Эталонное решение
{reference}

## Критерии
{criteria}

## Расшифровка работы
{transcript}

Верни только JSON без пояснений вокруг:
{{"student": {{"name": "<Фамилия Имя Отчество>", "group": "<группа>"}}, "scores": [{{"criterion": "<короткое название пункта>", "max": <число>, "points": <число>, "comment": "<почему, 1-2 предложения>", "evidence": "<цитата из расшифровки или пусто>", "doubt": <true|false>}}], "summary": "<общий комментарий для преподавателя, 1-2 предложения>", "feedback": "<отзыв студенту на «вы», 2-3 предложения: что получилось, что исправить и почему; без баллов>"}}"""


# ---------- конфигурация ----------

ENV_FILES = (APP_DIR / '.env', ROOT / '.env')


def _read_env(path: Path) -> str:
    for line in path.read_text().splitlines() if path.exists() else []:
        if line.startswith('OPENROUTER_API_KEY='):
            return line.split('=', 1)[1].strip().strip('"\'')
    return ''


def api_key() -> str:
    """Ключ из интерфейса (переменная окружения), затем work/app/.env, затем .env в корне проекта."""
    key = os.environ.get('OPENROUTER_API_KEY', '').strip()
    for path in ENV_FILES:
        key = key or _read_env(path)
    if not key:
        raise RuntimeError('Нет ключа OpenRouter: вставьте его в боковой панели («Ключ API»)')
    return key


def key_source() -> str:
    if os.environ.get('OPENROUTER_API_KEY', '').strip():
        return 'interface'
    return next((str(p) for p in ENV_FILES if _read_env(p)), '')


def set_api_key(key: str, remember: bool) -> None:
    os.environ['OPENROUTER_API_KEY'] = key.strip()
    if remember:
        path = APP_DIR / '.env'
        lines = [l for l in (path.read_text().splitlines() if path.exists() else []) if not l.startswith('OPENROUTER_API_KEY=')]
        path.write_text('\n'.join(lines + [f'OPENROUTER_API_KEY={key.strip()}']) + '\n')
        path.chmod(0o600)


def check_api_key() -> str:
    """Пустая строка — ключ рабочий, иначе текст ошибки."""
    req = urllib.request.Request('https://openrouter.ai/api/v1/key', headers={'Authorization': 'Bearer ' + api_key()})
    try:
        with urllib.request.urlopen(req, timeout=20) as r:
            json.load(r)
        return ''
    except Exception as exc:  # noqa: BLE001
        return str(exc)


def slug(text: str) -> str:
    base = re.sub(r'[^\w\-]+', '-', text.strip().lower()).strip('-') or 'project'
    return f'{base}-{uuid.uuid4().hex[:6]}'


# ---------- проекты ----------

@dataclass
class Project:
    path: Path

    @property
    def meta_file(self) -> Path:
        return self.path / 'project.json'

    def load(self) -> dict:
        return json.loads(self.meta_file.read_text())

    def save(self, meta: dict) -> None:
        self.meta_file.write_text(json.dumps(meta, ensure_ascii=False, indent=2))

    @property
    def works_dir(self) -> Path:
        return self.path / 'works'

    def works(self) -> list['Work']:
        if not self.works_dir.exists():
            return []
        return sorted((Work(p) for p in self.works_dir.iterdir() if (p / 'work.json').exists()),
                      key=lambda w: w.load().get('name', ''))

    def add_image(self, name: str, data: bytes, source: str = '') -> 'Work | None':
        digest = uuid.uuid5(uuid.NAMESPACE_URL, name + str(len(data))).hex[:10]
        for w in self.works():
            if w.load().get('digest') == digest:
                return None  # уже добавлена
        wdir = self.works_dir / digest
        wdir.mkdir(parents=True, exist_ok=True)
        image = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
        image.save(wdir / 'original.jpg', quality=92)
        work = Work(wdir)
        work.save({'name': Path(name).stem, 'source': source or name, 'digest': digest,
                   'status': 'загружена', 'transcript': '', 'scores': [], 'summary': '',
                   'confirmed': False, 'error': ''})
        return work


def create_project(name: str) -> Project:
    p = Project(PROJECTS / slug(name))
    p.path.mkdir(parents=True)
    p.save({'name': name, 'created': datetime.now().isoformat(timespec='seconds'),
            'reference': '', 'criteria': '',
            'folders': []})
    return p


def list_projects() -> list[Project]:
    PROJECTS.mkdir(exist_ok=True)
    found = [Project(p) for p in PROJECTS.iterdir() if (p / 'project.json').exists()]
    return sorted(found, key=lambda p: p.load().get('created', ''), reverse=True)


def delete_project(p: Project) -> None:
    shutil.rmtree(p.path)


def images_in(folder: Path) -> list[Path]:
    return sorted(f for f in folder.iterdir() if f.suffix.lower() in IMAGE_EXT)


SAMPLES = APP_DIR.parent / 'samples'  # фото МКР в репозитории


def candidate_folders() -> list[Path]:
    """Папки с фото: work/samples/* и папки рядом с проектом (например «мкр 4»)."""
    found = {}
    for base in (SAMPLES, ROOT):
        if not base.exists():
            continue
        for d in sorted(base.iterdir()):
            if d.is_dir() and not d.name.startswith('.') and d.name not in ('work', 'samples') and images_in(d):
                found.setdefault(d.name.strip(), d)
    return [found[k] for k in sorted(found)]


@dataclass
class Work:
    path: Path

    def load(self) -> dict:
        with LOCK:
            return json.loads((self.path / 'work.json').read_text())

    def save(self, data: dict) -> None:
        with LOCK:
            tmp = self.path / 'work.json.tmp'
            tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2))
            tmp.replace(self.path / 'work.json')

    def update(self, **kw) -> dict:
        with LOCK:
            d = self.load()
            d.update(kw)
            self.save(d)
        return d

    @property
    def original(self) -> Path:
        return self.path / 'original.jpg'

    @property
    def pages(self) -> list[Path]:
        """Фото страниц по порядку: original.jpg, затем pages/p02.jpg, p03.jpg…"""
        extra = sorted((self.path / 'pages').glob('p*.jpg')) if (self.path / 'pages').exists() else []
        return [self.original] + extra

    def ink(self, page: Path) -> Path:
        return self.enhanced if page == self.original else page.with_name(page.stem + '_ink.png')

    def flat(self, page: Path) -> Path:
        """Выровненный лист (перспектива или поворот по строкам) — всё дальнейшее строится по нему."""
        return page.with_name(page.stem + '_flat.jpg')

    @property
    def page(self) -> Path:
        return self.path / 'page.jpg'

    @property
    def enhanced(self) -> Path:
        return self.path / 'enhanced.png'


# ---------- предобработка (из work/ocr: enhance_ink) ----------

def level_lighting(rgb: np.ndarray) -> np.ndarray:
    """Делит изображение на оценку фона бумаги, чтобы ослабить тени."""
    out = np.empty_like(rgb, dtype=np.float32)
    k = max(31, (min(rgb.shape[:2]) // 12) | 1)
    for c in range(3):
        ch = rgb[:, :, c].astype(np.float32)
        bg = cv2.morphologyEx(ch, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        bg = cv2.GaussianBlur(bg, (0, 0), k / 3)
        out[:, :, c] = np.clip(ch / np.maximum(bg, 1) * 245, 0, 255)
    return out.astype(np.uint8)


def enhance_ink(image: Image.Image) -> Image.Image:
    rgb = np.asarray(image.convert('RGB'), dtype=np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    smooth = cv2.GaussianBlur(gray, (0, 0), .72)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    background = cv2.GaussianBlur(cv2.dilate(smooth, kernel), (0, 0), 5)
    darkness = np.maximum(background - smooth, 0)
    blue = cv2.GaussianBlur(rgb[:, :, 2] - rgb[:, :, 0], (0, 0), .6)
    blue -= cv2.GaussianBlur(blue, (0, 0), 9)
    blue_ink = np.clip((darkness - 11) / 48, 0, 1) * np.clip((blue - 1) / 9, 0, 1)
    neutral_ink = .83 * np.clip((darkness - 29) / 70, 0, 1)
    ink = np.maximum(blue_ink, neutral_ink)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8(ink > .07))
    keep = stats[:, cv2.CC_STAT_AREA] >= 4
    keep[0] = False
    ink *= keep[labels]
    ink = np.maximum(ink, .28 * cv2.dilate(ink, cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))))
    paper = np.uint8(np.rint(255 - 246 * ink ** .78))
    dark = 1 - paper.astype(np.float32) / 255
    contrast = np.clip(dark + .55 * dark ** 2, 0, 1)
    return Image.fromarray(np.uint8(np.rint(255 * (1 - contrast))))


def make_page(work: Work) -> None:
    """Лист без стола и теней — то, что видит преподаватель."""
    page = crop_page(Image.open(work.original).convert('RGB'))
    Image.fromarray(level_lighting(np.asarray(page))).save(work.page, quality=92)


def preprocess(work: Work, force: bool = False) -> None:
    """Выравнивание листа → «чернила». Всё, что потом уходит в модель, строится по ним."""
    import page as pg
    for page in work.pages:
        if not force and work.flat(page).exists() and work.ink(page).exists():
            continue
        flat, _ = pg.flatten_page(Image.open(page))
        flat.convert('RGB').save(work.flat(page), quality=92)
        pg.make_ink(flat).save(work.ink(page))


# ---------- OpenRouter ----------

class SchemaUnsupported(RuntimeError):
    """Модель или провайдер не поддерживают structured output."""


def chat(model: str, content: list, max_tokens: int = 3000, retries: int = 3, reasoning: str = 'off',
         schema: dict | None = None, messages: list | None = None) -> str:
    """reasoning: 'off' — без рассуждений (дословный OCR), 'low'/'medium' — для оценивания у моделей с рассуждением.
    schema: JSON Schema ответа — включает structured output (json_schema, strict)."""
    payload = {'model': model, 'temperature': 0, 'max_tokens': max_tokens,
               'messages': messages or [{'role': 'user', 'content': content}],
               'reasoning': {'enabled': False} if reasoning == 'off' else {'effort': reasoning}}
    if schema:
        payload['response_format'] = {'type': 'json_schema',
                                      'json_schema': {'name': 'answer', 'strict': True, 'schema': schema}}
        payload['provider'] = {'require_parameters': True}  # только провайдеры, которые умеют схему
    req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions',
                                 json.dumps(payload).encode(),
                                 {'Authorization': 'Bearer ' + api_key(),
                                  'Content-Type': 'application/json'})
    error = ''
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                reply = json.load(r)
            choice = reply['choices'][0]
            text = (choice['message'].get('content') or '').strip()
            if not text or choice.get('finish_reason') == 'length':
                raise ValueError('пустой или обрезанный ответ')
            return text
        except urllib.error.HTTPError as exc:
            body = exc.read().decode('utf-8', 'ignore')[:300]
            if exc.code == 400 and 'reasoning is mandatory' in body.lower() and payload.get('reasoning', {}).get('enabled') is False:
                payload['reasoning'] = {'effort': 'low'}  # модель не умеет без рассуждений (Gemini Flash и др.)
                payload['max_tokens'] = max(payload['max_tokens'], 8000)
                req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', json.dumps(payload).encode(),
                                             {'Authorization': 'Bearer ' + api_key(), 'Content-Type': 'application/json'})
                continue
            if schema and exc.code in (400, 404):
                raise SchemaUnsupported(body) from exc
            error = f'HTTP {exc.code}: {body}'
            time.sleep(2 * (attempt + 1))
        except Exception as exc:  # noqa: BLE001
            error = str(exc)
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f'OpenRouter: {error}')


def chat_json(model: str, content: list, schema_cls, max_tokens: int = 8000, reasoning: str = 'off'):
    """Ответ строго по Pydantic-схеме: structured output, проверка Pydantic, повтор с текстом ошибки.
    Если модель не умеет структурированный ответ — обычный запрос с мягким разбором и той же проверкой."""
    from pydantic import ValidationError
    from schemas import json_schema
    schema = json_schema(schema_cls)
    messages = [{'role': 'user', 'content': content}]
    use_schema = True
    last = ''
    for attempt in range(3):
        try:
            raw = chat(model, content, max_tokens, reasoning=reasoning, schema=schema if use_schema else None,
                       messages=messages)
        except SchemaUnsupported:
            use_schema = False
            continue
        try:
            return schema_cls.model_validate(parse_json(raw))
        except (ValidationError, json.JSONDecodeError, ValueError) as exc:
            last = str(exc)[:600]
            messages = messages[:1] + [{'role': 'assistant', 'content': raw[:6000]},
                                       {'role': 'user', 'content': 'Ответ не соответствует требуемому JSON: '
                                        f'{last}\nВерни исправленный ответ — только JSON по той же схеме.'}]
    raise RuntimeError(f'Модель не вернула корректный JSON: {last}')


def image_part(path: Path) -> dict:
    data = base64.b64encode(path.read_bytes()).decode()
    mime = 'image/png' if path.suffix == '.png' else 'image/jpeg'
    return {'type': 'image_url', 'image_url': {'url': f'data:{mime};base64,{data}'}}


PAGE_SEP = '\n\n--- Страница {n} ---\n\n'


def join_pages(texts: list[str]) -> str:
    if len(texts) == 1:
        return texts[0]
    return ''.join((PAGE_SEP.format(n=i + 1).lstrip() if i == 0 else PAGE_SEP.format(n=i + 1)) + t
                   for i, t in enumerate(texts))


BLOCKS_PROMPT = """На фото страницы контрольной красными рамками с номерами отмечены фрагменты рукописи. Дословно перепиши содержимое КАЖДОЙ рамки.
Правила: сохраняй символы, вид формул, переносы строк внутри рамки и ошибки автора; формулы в LaTeX внутри $...$; не решай, не исправляй, не упрощай, не додумывай; нечитаемое — [неразборчиво]; зачёркнутое, если читается, — ~~текст~~.
Печатный текст (условие задания, «Ф.И.О.», «Группа») не переписывай, кроме рукописных ФИО и группы: для рамки с шапкой верни «Ф.И.О. <ФИО> Группа <группа>». Если в рамке нет рукописного текста, верни пустую строку.
Верни только JSON-объект вида {{"1": "...", "2": "...", ...}} для всех {n} рамок."""


CROP_PROMPT = """Дословно перепиши всё видимое рукописное содержание этой вырезки контрольной. Сохрани порядок и переносы строк, исходный вид выражений, числители и знаменатели, индексы, степени, знаки и ошибки автора. Формулы в LaTeX внутри $...$. Не решай задачу, не исправляй, не упрощай (например, 0/1 оставь дробью), не продолжай мысль и не додумывай обрезанное. Зачёркнутое перепиши, если читается, как ~~текст~~. Где прочитать невозможно, поставь [неразборчиво].
Красная рамка обозначает основной блок. Переписывай только записи, принадлежащие основному блоку. За рамкой используй поля только для завершения символов и формул, которые начинаются внутри рамки. Игнорируй соседние строки и обрывки за рамкой.
Шапку работы (Ф.И.О., фамилию, группу, «МКР») и печатный текст условия НИКОГДА не переписывай — они читаются отдельно. Если в рамке только шапка или печатный текст, верни пустой ответ.
Верни только транскрипцию, без вступления и комментариев."""


HEADER_PROMPT = """Это верх первой страницы контрольной. Перепиши: рукописные ФИО студента (как написано, по буквам), рукописную или печатную группу и печатное условие задачи (формулы в LaTeX внутри $...$).
Верни только JSON: {"name": "<ФИО или пусто>", "group": "<шифр группы или пусто>", "condition": "<условие задачи или пусто>"}"""


def read_header(page: Path, model: str = OCR_MODEL) -> dict:
    """ФИО, группа и условие по верхней части «чернил» (запасной путь, если общий запрос не вернул шапку)."""
    im = Image.open(page).convert('RGB')
    top = im.crop((0, 0, im.width, int(im.height * .3)))
    buf = io.BytesIO()
    top.save(buf, 'JPEG', quality=92)
    part = {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()}}
    from schemas import Header
    data = chat_json(model, [{'type': 'text', 'text': HEADER_PROMPT}, part], Header, max_tokens=600).model_dump()
    bad = lambda v: (not v) or v.strip().startswith('<')
    out = {k: ('' if bad(str(data.get(k) or '')) else str(data.get(k)).strip()) for k in ('name', 'group', 'condition')}
    out['name'] = clean_name(out['name'])
    return out


def clean_name(name: str) -> str:
    name = re.sub(r'(?i)ф\.?\s*и\.?\s*о\.?:?', '', name)
    return re.sub(r'\s+', ' ', re.sub(r'\d+', '', name)).strip(' .,:')


HEADER_LINE = re.compile(r'(ф\.?\s*и\.?\s*о\.?|^\s*групп[аы]\b|\bмкр\s*\d|<[^<>]{1,20}>|^\W*пустой ответ\W*$)', re.I)


def normalize_math(text: str) -> str:
    r"""Приводит LaTeX от разных моделей к виду, который отрисовывается.
    \( \) и \[ \] → $ $ и $$ $$; уже размеченные формулы не трогаются (cases/array KaTeX рисует сам);
    вне формул убираются aligned/&/\\ и строка с LaTeX-командами без $ оборачивается в $…$."""
    text = re.sub(r'\\q?quad\b', ' ', text)
    text = re.sub(r'\\\((.+?)\\\)', lambda m: '$' + m.group(1).strip() + '$', text, flags=re.S)
    text = re.sub(r'\\\[(.+?)\\\]', lambda m: '$$' + m.group(1).strip() + '$$', text, flags=re.S)
    keep: list[str] = []

    def stash(m):
        keep.append(m.group(0).replace('\n', ' '))
        return f'\x00{len(keep) - 1}\x00'

    text = re.sub(r'\$\$.+?\$\$|\$[^$]+?\$', stash, text, flags=re.S)  # готовые формулы — под защиту
    text = re.sub(r'\\(begin|end)\{(aligned|align\*?|gathered|eqnarray\*?)\}', '', text)
    lines = []
    for line in re.split(r'\n|\\\\(?![a-zA-Z])', text):
        line = line.replace('&=', '=').replace('&', ' ').strip()
        if not line:
            lines.append('')
            continue
        bare = re.sub(r'\x00\d+\x00', '', line)
        if re.search(r'\\(frac|lim|sin|cos|ln|log|sqrt|sum|int|Delta|cdot|to|infty|left|right|alpha|varepsilon|neq?|geq?|leq?|pm)\b|[\^_]\{', bare) \
                and '\x00' not in line:
            words = re.match(r'^([А-Яа-яЁё][А-Яа-яЁё .,:;—-]*?)\s+(?=[^А-Яа-яЁё])', line)
            line = (words.group(1) + ' $' + line[words.end():].strip() + '$') if words else '$' + line + '$'
        lines.append(line)
    out = '\n'.join(lines).strip()
    return re.sub(r'\x00(\d+)\x00', lambda m: keep[int(m.group(1))], out)


def clean_block_text(text: str, header: dict | None = None) -> str:
    """Убирает из текста блока шапку (ФИО, группа, МКР), заглушки и строки, повторяющие печатное условие."""
    import difflib
    cond = _flat((header or {}).get('condition', ''))
    out = []
    for line in text.split('\n'):
        flat = _flat(line)
        if HEADER_LINE.search(line):
            continue
        if cond and len(flat) >= 5 and flat in cond:
            continue
        if cond and len(flat) >= 12 and (flat in cond or difflib.SequenceMatcher(None, flat, cond).find_longest_match(
                0, len(flat), 0, len(cond)).size >= .8 * len(flat)):
            continue
        out.append(line)
    while out and not out[0].strip():
        out.pop(0)
    return '\n'.join(out).strip()


def header_block(raw_blocks: list[dict], header: dict | None) -> dict | None:
    """Шапка одним блоком в начале расшифровки: ФИО, группа и условие из отдельного чтения шапки.
    Рамка — верхний блок, где модель встретила шапку или условие (для подсветки на фото)."""
    h = header or {}
    group = re.sub(r'(?i)^\s*групп[аы]\s*', '', h.get('group') or '').strip()
    first = ' · '.join(x for x in [f"Ф.И.О. {h['name']}" if h.get('name') else '',
                                   f"Группа {group}" if group else ''] if x)
    text = '\n'.join(x for x in [first, h.get('condition', '')] if x)
    if not text:
        return None
    cond = _flat(h.get('condition', ''))
    is_head = lambda b: (not b['text'].strip() or HEADER_LINE.search(b['text']) or
                         (cond and len(_flat(b['text'])) >= 12 and _flat(b['text'])[:40] in cond))
    top = []  # блоки шапки — подряд сверху, до первого блока с решением
    for b in sorted([b for b in raw_blocks if b.get('bbox')], key=lambda b: b['bbox'][1]):
        if not is_head(b):
            break
        top.append(b['bbox'])
    bbox = ([min(r[0] for r in top), min(r[1] for r in top), max(r[2] for r in top), max(r[3] for r in top)]
            if top else None)
    return {'bbox': bbox, 'text': text, 'header': True}


def dedupe_blocks(blocks: list[dict], sim: float = .8) -> list[dict]:
    """Убирает из блока строки, почти дословно уже прочитанные в блоке выше (поля вырезки цепляют соседей)."""
    import difflib
    seen: list[str] = []
    out = []
    for b in blocks:
        keep = []
        for line in b['text'].split('\n'):
            f = re.sub(r'(\\left|\\right|_\{?\\delta x\s*\\to\s*0\}?|[^0-9a-zа-яё])', '', line.lower())
            if len(f) >= 8 and any(f == s_ or difflib.SequenceMatcher(None, f, s_).ratio() >= sim for s_ in seen):
                continue
            keep.append(line)
            if len(f) >= 8:
                seen.append(f)
        text = '\n'.join(keep).strip()
        if text:
            out.append({**b, 'text': text})
    return out


def _flat(t: str) -> str:
    return re.sub(r'[^0-9a-zа-яё]', '', re.sub(r'\\[a-zA-Z]+', '', t.lower()))


def _detect_boxes(original: Image.Image, ink: Image.Image) -> tuple[list[list[int]], str]:
    try:
        import hybrid
        return [b['bbox'] for b in hybrid.detect(original, ink)], 'hybrid'
    except Exception:  # noqa: BLE001  нет весов/torch — запасной детектор строк
        return line_finder.find_lines(original, ink), 'opencv'


def transcribe_blocks(work: Work, page: Path, model: str = OCR_MODEL) -> list[dict] | None:
    """Блоки гибридного детектора; каждый блок — отдельная вырезка с полями и рамкой."""
    import hybrid
    original = Image.open(page).convert('RGB')
    ink_path = work.ink(page)
    ink = Image.open(ink_path) if ink_path.exists() else original
    boxes, how = _detect_boxes(original, ink)
    if not boxes:
        return None
    W, H = original.size
    crops_dir = work.path / 'crops'
    crops_dir.mkdir(exist_ok=True)

    def one(k_box):
        k, box = k_box
        crop = hybrid.framed_crop(ink, (W, H), box)  # «чернила» уже чистые, маска листа съедала рукопись в тенях
        path = crops_dir / f'{page.stem}_{k:02d}.png'
        crop.save(path)
        try:
            return chat(model, [{'type': 'text', 'text': CROP_PROMPT}, image_part(path)], max_tokens=1500).strip()
        except RuntimeError as exc:
            if 'пустой' in str(exc):
                return ''
            raise

    with ThreadPoolExecutor(4) as pool:
        texts = list(pool.map(one, enumerate(boxes, 1)))
    blocks = []
    for (x1, y1, x2, y2), text in zip(boxes, texts):
        text = text.strip().strip('`').strip()
        if text:
            blocks.append({'bbox': [round(float(v), 4) for v in (x1 / W, y1 / H, x2 / W, y2 / H)], 'text': text,
                           'detector': how})
    return blocks


def recognize_page(work: Work, page: Path, model: str, d: dict, first: bool) -> list[dict]:
    """Один запрос на страницу: «чернила» целиком + все блоки OpenCV. Шапку берёт из ответа (на первой странице)."""
    import page as pg
    ink = Image.open(work.ink(page)).convert('RGB')
    boxes = pg.find_blocks(ink)
    if not boxes:
        return []
    res = pg.recognize(ink, boxes, model)
    if first:
        h = res.get('header') or {}
        bad = lambda v: (not v) or str(v).strip().startswith('<')
        d['header'] = {k: ('' if bad(h.get(k)) else str(h.get(k)).strip()) for k in ('name', 'group', 'condition')}
        d['header']['name'] = clean_name(d['header']['name'])
        work.update(header=d['header'])
    W, H = ink.size
    texts = res.get('blocks') or {}
    out = []
    for k, (x1, y1, x2, y2) in enumerate(boxes, 1):
        t = str(texts.get(str(k), '') or '').strip()
        # пустые блоки тоже возвращаем: вверху листа это шапка, по ним строится её рамка
        out.append({'bbox': [round(x1 / W, 4), round(y1 / H, 4), round(x2 / W, 4), round(y2 / H, 4)], 'text': t,
                    'detector': 'opencv-page'})
    return out


def transcribe_page(work: Work, page: Path, use_enhanced: bool = True, model: str = OCR_MODEL) -> str:
    src = work.ink(page) if use_enhanced and work.ink(page).exists() else page
    return chat(model, [{'type': 'text', 'text': OCR_PROMPT}, image_part(src)])


def _first_json(text: str) -> dict:
    """Первый цельный JSON-объект в тексте; всё, что модель дописала после него, игнорируется."""
    start = text.find('{')
    if start < 0:
        raise json.JSONDecodeError('нет JSON-объекта', text, 0)
    obj, _ = json.JSONDecoder().raw_decode(text[start:])
    return obj


def parse_json(text: str) -> dict:
    r"""JSON от модели, где LaTeX (\lim, \frac, \to) часто записан одним слэшем,
    а после объекта иногда идёт лишний текст («Extra data»)."""
    try:
        return _first_json(text)
    except json.JSONDecodeError:
        pass
    out, i = [], 0
    while i < len(text):
        ch = text[i]
        if ch != '\\':
            out.append(ch)
            i += 1
            continue
        nxt = text[i + 1] if i + 1 < len(text) else ''
        after = text[i + 2] if i + 2 < len(text) else ''
        valid = (nxt in '"\\/' or (nxt == 'u' and re.fullmatch(r'[0-9a-fA-F]{4}', text[i + 2:i + 6]))
                 or (nxt in 'nrtbf' and not after.isalpha()))
        if valid:
            out.append(ch + nxt)
            i += 2
        else:
            out.append('\\\\')
            i += 1
    return _first_json(''.join(out))


GRADE_V_PROMPT = """Ты помогаешь преподавателю проверять письменную контрольную. В контрольной несколько вариантов; у каждого своё условие, эталон и закреплённые критерии. Ниже все варианты и дословная расшифровка работы студента (возможны ошибки распознавания; [неразборчиво] — нечитаемое место).

1. Найди в шапке ФИО студента и учебную группу (только шифр группы, например БТАДБ262).
2. Определи вариант по условию в шапке работы или, если его нет, по содержанию решения. Если работа не подходит ни к одному варианту, верни variant = 0 и пустые scores.
3. Оцени работу строго по критериям этого варианта: ровно столько пунктов и в том же порядке. Итоговая шкала — 10 баллов: сумма максимумов всех пунктов равна 10. Баллы — от 0 до максимума пункта, шаг 0.5 (если правила требуют целых — только целые). Не додумывай то, чего нет в расшифровке. Если вывод зависит от неразборчивого места или возможной ошибки распознавания, ставь doubt=true.

{rules}{variants}

## Расшифровка работы
{transcript}

Верни только JSON:
{{"student": {{"name": "<ФИО>", "group": "<группа>"}}, "variant": <номер варианта>, "scores": [{{"criterion": "<название пункта>", "max": <максимум>, "points": <число>, "comment": "<почему, 1-2 предложения>", "evidence": "<цитата из расшифровки или пусто>", "doubt": <true|false>}}], "summary": "<комментарий для преподавателя, 1-2 предложения>", "feedback": "<отзыв студенту на «вы», 2-3 предложения: что получилось, что исправить и почему; без баллов>"}}"""


def rules_text(meta: dict | None) -> str:
    """Правила оценивания преподавателя: идут в запрос перед вариантами и важнее общих указаний."""
    rules = ((meta or {}).get('rules') or '').strip()
    from grade_total import MINIMUM_RULE
    rules = f'{MINIMUM_RULE}\n\n{rules}'.strip()
    return ('## Указания преподавателя: общие критерии и правила (обязательны)\n'
            'Если у варианта ниже заданы свои критерии — баллы ставь по ним, а отсюда бери только общие правила '
            '(шкала, за что снижать). Если у варианта своих критериев нет — оценивай по критериям отсюда.\n\n'
            + rules + '\n\n')


def has_teacher_criteria(meta: dict) -> bool:
    """Задал ли преподаватель, как оценивать: правила, общие критерии или критерии хотя бы одного варианта."""
    return bool((meta.get('rules') or '').strip() or (meta.get('criteria') or '').strip() or meta.get('common_criteria')
                or any(v.get('criteria') for v in meta.get('variants') or []))


def criteria_for(v: dict, meta: dict | None = None) -> list[dict]:
    """Свои критерии варианта, если заданы; иначе общие (пункты из «Как оценивать» составит модель)."""
    return v.get('criteria') or (meta or {}).get('common_criteria') or []


def variants_text(variants: list[dict], meta: dict | None = None) -> str:
    out = []
    for k, v in enumerate(variants, 1):
        crit = '\n'.join(f"  {j}. {c['name']} — максимум {c['max']:g}. {c.get('description', '')}"
                         for j, c in enumerate(criteria_for(v, meta), 1)) or \
            '  (у варианта своих нет — используй общие критерии из указаний преподавателя; сумма максимумов 10)'
        out.append(f"## Вариант {k}: {v['title']}\nУсловие: {v['condition']}\nЭталон:\n{v['reference']}\nКритерии:\n{crit}")
    return '\n\n'.join(out)


def _tokens(t: str) -> list[str]:
    t = re.sub(r'\\(left|right|dfrac|frac|mathrm|text|to|infty)\b', ' ', t.lower())
    return re.findall(r'[а-яё]+|[0-9a-z+\-*/^=<>]+', t)


def match_variant(condition: str, variants: list[dict]) -> int:
    """Номер варианта (с 1) по условию из шапки или 0, если уверенного совпадения нет.
    Сравниваются только отличительные части: слова, общие для нескольких условий, отбрасываются."""
    import difflib
    from collections import Counter
    vt = [_tokens(v['condition']) for v in variants]
    common = {w for w, n in Counter(w for t in vt for w in set(t)).items() if n >= 2}
    key = lambda toks: ''.join(w for w in toks if w not in common)
    c = key(_tokens(condition))
    if len(c) < 4:
        return 0
    scores = [difflib.SequenceMatcher(None, c, key(t)).ratio() for t in vt]
    best = max(range(len(scores)), key=scores.__getitem__)
    second = sorted(scores)[-2] if len(scores) > 1 else 0
    return best + 1 if scores[best] >= .6 and scores[best] - second >= .15 else 0


def to_ten(scores: list[dict], integer: bool = False) -> list[dict]:
    """Оценка всегда по 10-балльной шкале: максимумы пунктов и баллы пропорционально приводятся к сумме 10."""
    total = sum(float(x['max']) for x in scores)
    if not scores or total <= 0 or abs(total - 10) < 1e-9:
        return scores
    k = 10 / total
    rnd = (lambda v: float(round(v))) if integer else (lambda v: round(v * 2) / 2)
    out = []
    for x in scores:
        mx = rnd(float(x['max']) * k) or (1.0 if integer else .5)
        pts = min(mx, rnd(float(x['points']) * k))
        ai = x.get('ai_points')
        out.append({**x, 'max': mx, 'points': pts,
                    **({'ai_points': min(mx, rnd(float(ai) * k))} if ai is not None else {})})
    diff = 10 - sum(x['max'] for x in out)  # остаток округления — в самый крупный пункт
    if out and abs(diff) > 1e-9:
        big = max(range(len(out)), key=lambda i: out[i]['max'])
        out[big]['max'] = max(out[big]['max'] + diff, out[big]['points'])
    return out


def grade_variants(transcript: str, meta: dict, model: str, forced: int = 0) -> dict:
    variants = meta['variants']
    if forced:
        transcript = (f'[Вариант определён по условию в шапке: вариант {forced}. Оценивай строго по критериям '
                      f'варианта {forced}.]\n\n' + transcript)
    from schemas import GradeResult
    data = chat_json(model, [{'type': 'text', 'text': GRADE_V_PROMPT.format(
        rules=rules_text(meta), variants=variants_text(variants, meta), transcript=transcript)}],
        GradeResult, max_tokens=8000, reasoning='low').model_dump()
    try:
        num = int(str(data.get('variant') or 0).strip().split()[0])
    except ValueError:
        num = 0
    num = forced or num
    student = data.get('student') or {}
    base = {'student': (student.get('name') or '').strip(),
            'group': re.sub(r'\s*(МКР|КР|ДЗ)\s*\d+.*$', '', student.get('group') or '', flags=re.I).strip(),
            'summary': data.get('summary', ''), 'feedback': data.get('feedback', '')}
    if not 1 <= num <= len(variants):
        return {**base, 'variant': '', 'variant_no': 0, 'scores': [],
                'summary': base['summary'] or 'Работа не подошла ни к одному варианту — проверьте вручную.'}
    got = data.get('scores') or []
    fixed = criteria_for(variants[num - 1], meta)
    if not fixed and not (meta.get('rules') or '').strip():
        raise RuntimeError(f'У варианта {num} нет критериев, и общие в «Как оценивать» не заданы')
    if not fixed:  # пункты составила модель по указаниям преподавателя
        fixed = [{'name': g.get('criterion') or f'Пункт {j + 1}', 'max': float(g.get('max') or 1)} for j, g in enumerate(got)]
    scores = []
    for j, c in enumerate(fixed):  # критерии закреплены: имена и максимумы из варианта
        sc = got[j] if j < len(got) else {}
        mx = float(c['max'])
        pts = max(0.0, min(float(sc.get('points') or 0), mx))
        pts = float(round(pts)) if meta.get('integer_scores') else round(2 * pts) / 2
        scores.append({'criterion': c['name'], 'max': mx, 'points': pts, 'ai_points': pts,
                       'comment': sc.get('comment', 'модель не оценила этот пункт'),
                       'evidence': sc.get('evidence', ''), 'doubt': bool(sc.get('doubt', j >= len(got)))})
    scores = to_ten(scores, meta.get('integer_scores'))
    return {**base, 'variant': str(num), 'variant_no': num, 'variant_title': variants[num - 1]['title'],
            'scores': scores}


def grade(transcript: str, meta: dict, model: str = GRADE_MODEL, condition: str = '') -> dict:
    if not has_teacher_criteria(meta):
        raise RuntimeError('Не заданы критерии: заполните «Как оценивать» в разделе «Задание»')
    if meta.get('variants'):
        return grade_variants(transcript, meta, model, match_variant(condition, meta['variants']) if condition else 0)
    prompt = GRADE_PROMPT.format(rules=rules_text(meta), reference=meta.get('reference') or '(не задано)',
                                 criteria=meta.get('criteria') or '(отдельно не заданы — бери пункты и шкалу из указаний преподавателя выше; если их нет, оцени по эталону из 10 баллов)',
                                 transcript=transcript)
    from schemas import GradeFree
    data = chat_json(model, [{'type': 'text', 'text': prompt}], GradeFree, max_tokens=8000, reasoning='low').model_dump()
    scores = []
    for s in data.get('scores', []):
        mx = float(s.get('max') or 1)
        pts = max(0.0, min(float(s.get('points') or 0), mx))
        scores.append({'criterion': s.get('criterion', '—'), 'max': mx, 'points': pts, 'ai_points': pts,
                       'comment': s.get('comment', ''), 'evidence': s.get('evidence', ''),
                       'doubt': bool(s.get('doubt'))})
    student = data.get('student') or {}
    scores = to_ten(scores, meta.get('integer_scores'))
    return {'scores': scores, 'summary': data.get('summary', ''), 'feedback': data.get('feedback', ''), 'variant': str(data.get('variant') or '').strip(),
            'student': (student.get('name') or '').strip(), 'group': re.sub(r'\s*(МКР|КР|ДЗ)\s*\d+.*$', '', student.get('group') or '', flags=re.I).strip()}


class Cancelled(Exception):
    """Обработку работы отменил преподаватель."""


_CANCEL: set[str] = set()


def _check(work: Work) -> None:
    if str(work.path) in _CANCEL:
        raise Cancelled()


def _step(work: Work, status: str) -> None:
    """Точка отмены между шагами обработки + новый статус."""
    _check(work)
    work.update(status=status)


def process(work: Work, meta: dict, use_enhanced: bool = True, ocr_model: str = OCR_MODEL,
            grade_model: str = GRADE_MODEL, redo_ocr: bool = False) -> None:
    """Полный цикл для одной работы; ошибки сохраняются в work.json."""
    try:
        d = work.load()
        if redo_ocr or not all(work.ink(p_).exists() and work.flat(p_).exists() for p_ in work.pages):
            _step(work, 'предобработка')
            preprocess(work, force=redo_ocr)
        if redo_ocr or not d.get('transcript'):
            _step(work, 'распознавание')
            old = d.get('page_transcripts') or []
            old_blocks = d.get('page_blocks') or []
            if redo_ocr:
                d['header'] = {}
            texts, page_blocks = [], []
            for k, page in enumerate(work.pages):
                if not redo_ocr and k < len(old) and old[k]:
                    texts.append(old[k])
                    page_blocks.append(old_blocks[k] if k < len(old_blocks) else [])
                    continue
                _step(work, f'распознавание {k + 1}/{len(work.pages)}' if len(work.pages) > 1 else 'распознавание')
                raw = recognize_page(work, page, ocr_model, d, first=(k == 0))
                blocks = [{**b, 'text': clean_block_text(b['text'], d.get('header'))} for b in raw]
                blocks = [b for b in blocks if b['text']]  # без дедупликации: студенты сами повторяют строки
                hb = header_block(raw, d.get('header')) if k == 0 else None
                if hb:
                    blocks = [hb] + blocks
                if blocks:
                    page_blocks.append(blocks)
                    texts.append('\n'.join(b['text'] for b in blocks))
                else:
                    page_blocks.append([])
                    texts.append(transcribe_page(work, page, use_enhanced, ocr_model))
            text = join_pages(texts)
            work.update(transcript=text, transcript_ocr=text, page_transcripts=texts, page_blocks=page_blocks)
        d = work.load()
        if not d.get('header'):
            _step(work, 'шапка')
            d['header'] = read_header(work.ink(work.pages[0]), ocr_model)
            work.update(header=d['header'])
        _step(work, 'оценивание')
        h = d['header']
        head = (f"[Шапка работы, прочитана отдельно по фото: ФИО: {h.get('name') or '—'}; группа: {h.get('group') or '—'}; "
                f"условие: {h.get('condition') or '—'}]\n\n")
        result = grade(head + d['transcript'], meta, grade_model, h.get('condition', ''))
        if h.get('name'):
            result['student'] = h['name']
        if h.get('group'):
            result['group'] = re.sub(r'\s*(МКР|КР|ДЗ)\s*\d+.*$', '', h['group'], flags=re.I).strip()
        old = work.load()
        if old.get('student_locked'):  # ФИО правил преподаватель
            result.pop('student'); result.pop('group')
        _check(work)
        work.update(status='готов черновик', error='', confirmed=False, **result)
        if meta.get('roster') and not work.load().get('student_locked'):
            work.update(student_raw=result.get('student') or work.load().get('student', ''))
            apply_roster(work, meta['roster'])
    except Cancelled:
        work.update(status='отменена', error='')
    except Exception as exc:  # noqa: BLE001
        work.update(status='ошибка', error=str(exc))
    finally:
        _CANCEL.discard(str(work.path))


# ---------- обрезка по листу ----------

def _order(pts: np.ndarray) -> np.ndarray:
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.float32([pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]])


def crop_page(image: Image.Image) -> Image.Image:
    """Находит лист бумаги (светлый, малонасыщенный) и выравнивает перспективу."""
    rgb = np.asarray(image.convert('RGB'))
    scale = 800 / max(rgb.shape[:2])
    small = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1] < 60) & (hsv[:, :, 2] > 140)).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return image
    c = max(contours, key=cv2.contourArea)
    if cv2.contourArea(c) < .2 * mask.size:
        return image
    hull = cv2.convexHull(c)
    quad = cv2.approxPolyDP(hull, .02 * cv2.arcLength(hull, True), True)
    pts = quad.reshape(-1, 2) if len(quad) == 4 else cv2.boxPoints(cv2.minAreaRect(hull))
    src = _order(np.float32(pts) / scale)
    w = int(max(np.linalg.norm(src[0] - src[1]), np.linalg.norm(src[3] - src[2])))
    h = int(max(np.linalg.norm(src[0] - src[3]), np.linalg.norm(src[1] - src[2])))
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    warped = cv2.warpPerspective(rgb, cv2.getPerspectiveTransform(src, dst), (w, h))
    return Image.fromarray(warped)


# ---------- ассистент ----------

ASSIST_SYSTEM = """Ты ассистент преподавателя, который проверяет рукописные контрольные. Отвечай по-русски, коротко и по делу.
Опирайся только на материалы ниже (и на фото, если оно приложено). Когда ссылаешься на работу, называй ФИО студента и цитируй строку расшифровки.
Расшифровка сделана OCR и может содержать ошибки: если вывод зависит от неразборчивого места, скажи, что это стоит сверить с фото.
Формулы пиши в LaTeX внутри $...$."""


def work_context(d: dict) -> str:
    scores = '\n'.join(f"- {s['criterion']}: {s['points']:g}/{s['max']:g}. {s.get('comment', '')}" for s in d.get('scores', []))
    return (f"### {d.get('student') or d['name']} ({d.get('group') or 'группа ?'})\n"
            f"Статус: {'подтверждена' if d.get('confirmed') else d['status']}\n"
            f"Баллы:\n{scores or '—'}\n\nРасшифровка:\n{d.get('transcript') or '—'}\n")


def ask(question: str, history: list[dict], meta: dict, works: list[dict],
        image: Path | None = None, model: str = GRADE_MODEL) -> str:
    material = (f"## Задание\nЭталон:\n{meta.get('reference') or '—'}\n\nКритерии:\n{meta.get('criteria') or '—'}\n\n"
                f"## Работы ({len(works)})\n" + '\n'.join(work_context(d) for d in works))
    messages = [{'role': 'system', 'content': ASSIST_SYSTEM + '\n\n' + material}]
    messages += [{'role': m['role'], 'content': m['content']} for m in history[-10:]]
    content = [{'type': 'text', 'text': question}]
    if image and image.exists():
        content.append(image_part(image))
    messages.append({'role': 'user', 'content': content})
    payload = {'model': model, 'temperature': .2, 'max_tokens': 6000, 'messages': messages, 'reasoning': {'effort': 'low'}}
    req = urllib.request.Request('https://openrouter.ai/api/v1/chat/completions', json.dumps(payload).encode(),
                                 {'Authorization': 'Bearer ' + api_key(), 'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=180) as r:
        return json.load(r)['choices'][0]['message']['content'].strip()



# ---------- фоновая очередь ----------

_POOL = ThreadPoolExecutor(4, thread_name_prefix='ocr')
_JOBS: dict[str, Future] = {}


def enqueue(work: Work, meta: dict, **kw) -> None:
    key = str(work.path)
    if key in _JOBS and not _JOBS[key].done():
        return
    work.update(status='в очереди', error='')
    _JOBS[key] = _POOL.submit(process, work, meta, **kw)


def cancel(work: Work) -> None:
    """Отменить обработку: из очереди снимается сразу, идущая — останавливается на ближайшем шаге."""
    key = str(work.path)
    job = _JOBS.get(key)
    if job is None or job.done():
        return
    if job.cancel():  # ещё не начиналась
        work.update(status='отменена', error='')
    else:
        _CANCEL.add(key)
        work.update(status='отменяется')


def cancel_all(works: list[Work]) -> int:
    n = 0
    for w in works:
        if str(w.path) in _JOBS and not _JOBS[str(w.path)].done():
            cancel(w)
            n += 1
    return n


def is_busy(work: Work) -> bool:
    job = _JOBS.get(str(work.path))
    return job is not None and not job.done()


def busy(works: list[Work]) -> int:
    return sum(1 for w in works if str(w.path) in _JOBS and not _JOBS[str(w.path)].done())


# ---------- склейка страниц ----------

def merge(target: Work, others: list[Work]) -> None:
    """Добавляет фото из others страницами в конец target; others удаляются."""
    with LOCK:
        d = target.load()
        texts = d.get('page_transcripts') or ([d['transcript']] if d.get('transcript') else [])
        complete = len(texts) == len(target.pages)
        blocks_all = list(d.get('page_blocks') or [[] for _ in target.pages])
        (target.path / 'pages').mkdir(exist_ok=True)
        n = len(target.pages)
        for o in others:
            od = o.load()
            otexts = od.get('page_transcripts') or ([od['transcript']] if od.get('transcript') else [])
            blocks_all += od.get('page_blocks') or [[] for _ in o.pages]
            complete = complete and len(otexts) == len(o.pages)
            texts += otexts
            for page in o.pages:
                n += 1
                dst = target.path / 'pages' / f'p{n:02d}.jpg'
                shutil.copy(page, dst)
                if o.ink(page).exists():
                    shutil.copy(o.ink(page), target.ink(dst))
            shutil.rmtree(o.path)
        sources = [d.get('source', d['name'])]
        merged = {'status': 'загружена', 'confirmed': False, 'scores': [], 'error': '',
                  'merged_from': d.get('merged_from', []) + [x for x in sources]}
        if complete:  # текст уже есть: хватит переоценить
            merged.update(page_blocks=blocks_all, page_transcripts=texts, transcript=join_pages(texts), transcript_ocr=join_pages(texts))
        else:
            merged.update(page_transcripts=[], transcript='')
        target.update(**merged)


def split_page(project: Project, work: Work, index: int) -> Work:
    """Отделяет страницу index (с 1-й, не нулевую) в отдельную работу."""
    with LOCK:
        pages = work.pages
        page = pages[index]
        d = work.load()
        texts = d.get('page_transcripts') or []
        new = project.add_image(f"{d['name']} — стр. {index + 1}", page.read_bytes(), d.get('source', ''))
        blocks = d.get('page_blocks') or []
        if texts and len(texts) == len(pages):
            nb = [blocks[index]] if index < len(blocks) else [[]]
            new.update(transcript=texts[index], transcript_ocr=texts[index], page_transcripts=[texts[index]], page_blocks=nb)
            texts = texts[:index] + texts[index + 1:]
            blocks = blocks[:index] + blocks[index + 1:]
        else:
            texts = []
        for p in (page, work.ink(page)):
            p.unlink(missing_ok=True)
        rest = work.pages[1:]  # перенумеровать оставшиеся
        for k, p in enumerate(rest, 2):
            tgt = p.with_name(f'p{k:02d}.jpg')
            if p != tgt:
                ink = work.ink(p)
                p.rename(tgt)
                if ink.exists():
                    ink.rename(work.ink(tgt))
        work.update(status='загружена', confirmed=False, scores=[], page_transcripts=texts,
                    page_blocks=blocks if texts else [],
                    transcript=join_pages(texts) if texts else '', transcript_ocr=join_pages(texts) if texts else '')
        return new


FEEDBACK_PROMPT = """Напиши короткий отзыв студенту по его контрольной (на «вы», 2-3 предложения): что получилось, что исправить и почему. Без баллов, без оценочных ярлыков, по существу решения. Верни только текст отзыва.

Эталон:
{reference}

Критерии:
{criteria}

Баллы и комментарии проверяющего:
{scores}

Расшифровка работы:
{transcript}"""


def write_feedback(d: dict, meta: dict, model: str = GRADE_MODEL) -> str:
    scores = '\n'.join(f"- {s['criterion']}: {s['points']:g}/{s['max']:g}. {s.get('comment', '')}" for s in d.get('scores', []))
    return chat(model, [{'type': 'text', 'text': FEEDBACK_PROMPT.format(
        reference=meta.get('reference') or '—', criteria=meta.get('criteria') or '—',
        scores=scores or '—', transcript=d.get('transcript') or '—')}], max_tokens=600)


# ---------- варианты ----------

CRIT_LINE = re.compile(r'^\s*(?:[-—–•*]|\d+[.)])?\s*(?P<name>.+?)\s*[—–-]\s*(?P<max>\d+(?:[.,]\d+)?)\s*'
                       r'(?:б\.?|балл\w*)?\s*(?:[:—–-]\s*(?P<desc>.*))?$', re.I)


def criteria_to_text(criteria: list[dict]) -> str:
    return '\n'.join(f"{c['name']} — {c['max']:g} б." + (f" — {c['description']}" if c.get('description') else '')
                     for c in criteria)


def parse_criteria(text: str, model: str = GRADE_MODEL) -> list[dict]:
    """Строки «Название — 2 б. — что засчитывать». Если формат свободный, разбирает модель."""
    lines = [l for l in text.splitlines() if l.strip()]
    parsed = [CRIT_LINE.match(l) for l in lines]
    if lines and all(parsed):
        return [{'name': m['name'].strip(), 'max': float(m['max'].replace(',', '.')),
                 'description': (m['desc'] or '').strip()} for m in parsed]
    if not lines:
        return []
    raw = chat(model, [{'type': 'text', 'text': 'Разбери критерии оценивания на отдельные пункты. Верни только JSON '
                        '{"criteria": [{"name": "<коротко>", "max": <баллы>, "description": "<что засчитывать>"}]}. '
                        'Если максимум не указан, поставь 1.\n\n' + text}], max_tokens=1500)
    data = parse_json(re.search(r'\{.*\}', raw, re.S).group(0))
    return [{'name': c['name'], 'max': float(c.get('max') or 1), 'description': c.get('description', '')}
            for c in data.get('criteria', [])]


SOLVE_PROMPT = """Ты преподаватель математического анализа. Реши задачу контрольной и составь эталон и критерии оценивания на 10 баллов.
Эталон — краткое полное решение, как ждут от студента первого курса; формулы в LaTeX внутри $...$.
Критерии — 3–5 пунктов с баллами (сумма 10): ключевые шаги, обоснование, ответ.
{context}
Условие: {condition}

Верни только JSON: {{"title": "<короткое название>", "reference": "<решение>", "criteria": [{{"name": "...", "max": <число>, "description": "<что засчитывать>"}}]}}"""


def solve_variant(condition: str, context: str = '', model: str = GRADE_MODEL) -> dict:
    ctx = f'Материал лекции (используй определения и обозначения отсюда):\n{context[:6000]}\n' if context else ''
    raw = chat(model, [{'type': 'text', 'text': SOLVE_PROMPT.format(condition=condition, context=ctx)}], max_tokens=8000, reasoning='medium')
    return parse_json(re.search(r'\{.*\}', raw, re.S).group(0))


def detect_variants(transcripts: list[str], model: str = GRADE_MODEL) -> list[str]:
    heads = '\n---\n'.join(t[:400] for t in transcripts if t)
    raw = chat(model, [{'type': 'text', 'text': 'Ниже начала расшифровок работ одной контрольной. В шапке каждой — условие задачи. '
                        'Выпиши все РАЗНЫЕ условия (варианты), без повторов, в LaTeX внутри $...$. '
                        'Работы от другой контрольной пропусти. Верни только JSON {"conditions": ["...", "..."]}.\n\n' + heads}],
               max_tokens=2000)
    return parse_json(re.search(r'\{.*\}', raw, re.S).group(0)).get('conditions', [])


def file_to_text(name: str, data: bytes, model: str = OCR_MODEL) -> str:
    """Текст эталона из PDF или фото."""
    if name.lower().endswith('.pdf'):
        from pypdf import PdfReader
        return '\n'.join(p.extract_text() or '' for p in PdfReader(io.BytesIO(data)).pages)
    if name.lower().endswith(('.txt', '.md', '.tex')):
        return data.decode('utf-8', 'ignore')
    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    buf = io.BytesIO()
    img.save(buf, 'JPEG', quality=90)
    part = {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(buf.getvalue()).decode()}}
    return chat(model, [{'type': 'text', 'text': 'Перепиши текст и формулы с изображения (LaTeX внутри $...$). Верни только текст.'}, part])


# ---------- список группы и сопоставление ФИО ----------

def parse_roster(text: str = '', data: bytes | None = None, filename: str = '') -> list[dict]:
    """Список студентов: строки «ФИО[;|\\t|,]группа» или файл Excel/CSV (первый столбец — ФИО, второй — группа)."""
    rows: list[tuple[str, str]] = []
    if data is not None:
        import pandas as pd
        df = (pd.read_excel(io.BytesIO(data), header=None) if filename.lower().endswith(('.xlsx', '.xls'))
              else pd.read_csv(io.BytesIO(data), header=None, sep=None, engine='python'))
        for _, r in df.iterrows():
            vals = [str(v).strip() for v in r.tolist() if str(v).strip() not in ('', 'nan')]
            if vals:
                rows.append((vals[0], vals[1] if len(vals) > 1 else ''))
    for line in text.splitlines():
        parts = [x.strip() for x in re.split(r'[;\t]|,(?=\s*[A-ZА-ЯЁ]{2,})', line) if x.strip()]
        if parts:
            rows.append((parts[0], parts[1] if len(parts) > 1 else ''))
    out, seen = [], set()
    for name, group in rows:
        name = re.sub(r'^\d+[.)]?\s*', '', re.sub(r'\s+', ' ', name)).strip()
        if len(_name_tokens(name)) == 0 or name.lower() in ('фио', 'ф.и.о.', 'студент', 'name') or name.lower() in seen:
            continue
        seen.add(name.lower())
        out.append({'name': name, 'group': group})
    return out


def _name_tokens(name: str) -> list[str]:
    name = name.lower().replace('ё', 'е')
    name = re.sub(r'(?i)ф\.?\s*и\.?\s*о\.?', ' ', name)
    return re.findall(r'[a-zа-я]+', name)


def name_score(raw: str, ref: str) -> float:
    """Похожесть распознанного ФИО на ФИО из списка (0…1): фамилия весит больше, инициалы засчитываются."""
    import difflib
    a, b = _name_tokens(raw), _name_tokens(ref)
    if not a or not b:
        return 0.0
    sim = lambda x, y: difflib.SequenceMatcher(None, x, y).ratio()
    surname = max(sim(a[0], b[0]), max((sim(t, b[0]) for t in a), default=0) * .9)  # фамилия могла уехать не первой
    rest = []
    for t in b[1:]:
        cands = [x for x in a if x != a[0]] or a[1:]
        if not cands:
            continue
        best = max((1.0 if len(x) == 1 and x[0] == t[0] else sim(x, t)) for x in cands)
        rest.append(best)
    return .7 * surname + .3 * (sum(rest) / len(rest) if rest else surname)


def match_student(raw: str, roster: list[dict]) -> dict:
    """Лучшее совпадение из списка группы. status: exact / sure / unsure / none."""
    if not raw or not roster:
        return {'status': 'none', 'name': '', 'group': '', 'score': 0.0}
    scored = sorted(((name_score(raw, r['name']), r) for r in roster), key=lambda x: -x[0])
    best, ref = scored[0]
    second = scored[1][0] if len(scored) > 1 else 0.0
    if best >= .97:
        status = 'exact'
    elif best >= .72 and best - second >= .06:
        status = 'sure'
    elif best >= .55:
        status = 'unsure'
    else:
        status = 'none'
    return {'status': status, 'name': ref['name'], 'group': ref.get('group', ''), 'score': round(best, 3)}


def apply_roster(work: Work, roster: list[dict]) -> dict:
    """Подставляет ФИО из списка группы по распознанному. Правки преподавателя не трогает."""
    d = work.load()
    if d.get('student_locked') or not roster:
        return d
    raw = d.get('student_raw') or d.get('student') or (d.get('header') or {}).get('name', '')
    m = match_student(raw, roster)
    upd = {'student_raw': raw, 'roster_match': m}
    if m['status'] in ('exact', 'sure'):
        upd['student'] = m['name']
        if m['group']:
            upd['group'] = m['group']
    return work.update(**upd)


def match_all(project: Project) -> dict:
    roster = project.load().get('roster') or []
    stats = {'exact': 0, 'sure': 0, 'unsure': 0, 'none': 0}
    for w in project.works():
        d = apply_roster(w, roster)
        stats[(d.get('roster_match') or {}).get('status', 'none')] += 1
    return stats


def absent_students(project: Project) -> list[dict]:
    """Студенты из списка, к которым не привязана ни одна работа."""
    roster = project.load().get('roster') or []
    taken = {(w.load().get('student') or '').strip().lower() for w in project.works()}
    return [r for r in roster if r['name'].strip().lower() not in taken]


# ---------- для студента: лист проверки и апелляция ----------

PUBLIC_PROMPT = """Ты готовишь лист проверки контрольной для студента. Работу и задание студенту выдавать НЕЛЬЗЯ: по листу нельзя восстановить условие, формулы, числа и ход решения.

Перепиши каждый пункт оценки:
• name — обобщённое название пункта, что проверялось (например «Итоговый ответ», «Обоснование выбора корня», «Применение известного предела»). Без формул, чисел, обозначений переменных и функций из задачи.
• comment — коротко, почему снят балл (если пункт набран полностью — пустая строка). Тоже без формул, чисел и конкретики задачи: «не обосновано применение известного предела», «ошибка в итоговой записи ответа».
• feedback — отзыв студенту на «вы», 1–3 предложения, по тем же правилам.
Никаких знаков $, LaTeX, математических выражений, чисел из условия.

ЗАПРЕЩЁННЫЙ КОНТЕКСТ (не упоминать):
Условие: {condition}
Эталон: {reference}

Пункты оценки (n — номер):
{items}

Отзыв проверяющего: {feedback}

Верни только JSON: {{"items": [{{"n": 1, "name": "...", "comment": "..."}}], "feedback": "..."}}"""


def _forbidden(work_d: dict, meta: dict) -> tuple[str, str]:
    cond = (work_d.get('header') or {}).get('condition', '')
    ref = ''
    variants = meta.get('variants') or []
    if work_d.get('variant_no') and work_d['variant_no'] <= len(variants):
        v = variants[work_d['variant_no'] - 1]
        cond = cond or v.get('condition', '')
        ref = v.get('reference', '')
    return cond, ref or meta.get('reference', '')


def leak_check(texts: list[str], work_d: dict, meta: dict) -> list[str]:
    """Что в тексте для студента выдаёт задание: формулы, числа из условия/эталона, совпадающие фразы."""
    cond, ref = _forbidden(work_d, meta)
    src = cond + ' ' + ref
    flat_src = _flat(src)
    nums = {n for n in re.findall(r'\d+(?:[.,]\d+)?', src) if len(n.replace(',', '').replace('.', '')) >= 2}
    hits = []
    for t in texts:
        if not t:
            continue
        if '$' in t or re.search(r'\\[a-zA-Z]+|[\^_]\{|\b[a-z]\s*[=<>≠]\s*\S', t):
            hits.append(f'формула: «{t[:60]}»')
        for n in re.findall(r'\d+(?:[.,]\d+)?', t):
            if n in nums:
                hits.append(f'число из условия «{n}»: «{t[:60]}»')
        f = _flat(t)
        for i in range(0, max(0, len(f) - 18)):  # кусок от 18 букв подряд, как в условии/эталоне
            if f[i:i + 18] in flat_src:
                hits.append(f'фраза из условия/эталона: «{t[:60]}»')
                break
    return list(dict.fromkeys(hits))


def public_view(work: Work, meta: dict, model: str = GRADE_MODEL, force: bool = False) -> dict:
    """Обезличенный вид проверки для студента (кэшируется, пересчитывается при изменении баллов)."""
    from schemas import PublicView
    d = work.load()
    key = json.dumps([[s['criterion'], s['points'], s['max'], s.get('comment', '')] for s in d['scores']]
                     + [d.get('feedback', '')], ensure_ascii=False)
    cached = d.get('public') or {}
    if not force and cached.get('key') == key:
        return cached
    cond, ref = _forbidden(d, meta)
    items = '\n'.join(f"{k}. {s['criterion']} — {fmt_pts(s['points'])} из {fmt_pts(s['max'])}. {s.get('comment', '')}"
                      for k, s in enumerate(d['scores'], 1))
    res = chat_json(model, [{'type': 'text', 'text': PUBLIC_PROMPT.format(
        condition=cond or '—', reference=ref or '—', items=items, feedback=d.get('feedback') or '—')}],
        PublicView, max_tokens=3000, reasoning='low')
    by_n = {it.n: it for it in res.items}
    out_items = []
    for k, s in enumerate(d['scores'], 1):
        it = by_n.get(k)
        out_items.append({'name': (it.name if it else f'Пункт {k}').strip(),
                          'comment': (it.comment if it and s['points'] < s['max'] else '').strip(),
                          'points': s['points'], 'max': s['max']})
    pub = {'key': key, 'items': out_items, 'feedback': res.feedback.strip()}
    pub['leaks'] = leak_check([i['name'] for i in out_items] + [i['comment'] for i in out_items] + [pub['feedback']], d, meta)
    work.update(public=pub)
    return pub


def save_public(work: Work, meta: dict, items: list[dict], feedback: str) -> dict:
    """Ручная правка листа преподавателем + повторная проверка на утечку."""
    d = work.load()
    pub = {**(d.get('public') or {}), 'items': items, 'feedback': feedback}
    pub['leaks'] = leak_check([i['name'] for i in items] + [i['comment'] for i in items] + [feedback], d, meta)
    work.update(public=pub)
    return pub


def fmt_pts(x: float) -> str:
    return f'{x:g}'.replace('.', ',')


def record_appeal(work: Work, changes: list[dict], note: str = '') -> dict:
    """Фиксирует апелляцию: что изменилось, почему, когда. История не удаляется."""
    d = work.load()
    before = sum(s['points'] for s in d['scores'])
    scores = [dict(s) for s in d['scores']]
    for ch in changes:
        scores[ch['n'] - 1]['points'] = ch['to']
    after = sum(s['points'] for s in scores)
    entry = {'date': datetime.now().isoformat(timespec='minutes'), 'before': before, 'after': after,
             'changes': [{**ch, 'criterion': d['scores'][ch['n'] - 1]['criterion']} for ch in changes], 'note': note,
             'result': 'изменена' if changes else 'сохранена'}
    return work.update(scores=scores, appeals=(d.get('appeals') or []) + [entry])


EXPLAIN_PROMPT = """Ты помогаешь преподавателю на очной апелляции объяснить студенту критерии оценки контрольной.
Студент сидит рядом и видит свою работу. Для каждого пункта оценки распиши подробно и конкретно по этой задаче:
• full — что именно должно было быть в работе, чтобы получить полный балл по пункту: какие шаги, формулы, обоснования, условия теорем, итоговая запись. 2–4 предложения, по эталону и указаниям преподавателя. Формулы в $…$.
• partial — за что по этому пункту даётся часть баллов и за что баллы снимаются. 1–2 предложения. Если пункт неделимый — пустая строка.
Пиши для студента, на «вы» не нужно — безлично («нужно записать…», «требуется проверить…»). Не оценивай работу студента, только критерий.

{rules}## Условие задачи
{condition}

## Эталон
{reference}

## Пункты оценки (n — номер)
{items}

Верни только JSON: {{"items": [{{"n": 1, "full": "...", "partial": "..."}}]}}"""


def explain_criteria(work: Work, meta: dict, model: str = GRADE_MODEL, force: bool = False) -> dict:
    """Подробное описание каждого критерия: что нужно для полного балла и за что даётся часть.
    Кэшируется в работе; пересчитывается, если поменялись пункты, максимумы или условие."""
    from schemas import CriteriaExplain
    d = work.load()
    cond, ref = _forbidden(d, meta)
    key = json.dumps([[s['criterion'], s['max']] for s in d['scores']] + [cond], ensure_ascii=False)
    cached = d.get('explain') or {}
    if not force and cached.get('key') == key:
        return cached
    if not force:  # у соседних работ с теми же пунктами и условием описание уже могло быть составлено
        for other in work.path.parent.iterdir():
            try:
                od = json.loads((other / 'work.json').read_text())
            except (OSError, ValueError):
                continue
            if other != work.path and (od.get('explain') or {}).get('key') == key:
                work.update(explain=od['explain'])
                return od['explain']
    items = '\n'.join(f"{k}. {s['criterion']} — максимум {fmt_pts(s['max'])}" for k, s in enumerate(d['scores'], 1))
    res = chat_json(model, [{'type': 'text', 'text': EXPLAIN_PROMPT.format(
        rules=rules_text(meta), condition=cond or '—', reference=ref or '—', items=items)}],
        CriteriaExplain, max_tokens=4000, reasoning='low')
    by_n = {it.n: it for it in res.items}
    out = {'key': key, 'items': [{'full': (by_n[k].full if k in by_n else '').strip(),
                                  'partial': (by_n[k].partial if k in by_n else '').strip()}
                                 for k in range(1, len(d['scores']) + 1)]}
    work.update(explain=out)
    return out
