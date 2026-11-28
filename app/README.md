# Проверка рукописных контрольных — прототип

Streamlit-приложение: преподаватель загружает фото работ, задаёт варианты с эталонами и критериями,
получает расшифровку, черновые баллы и сверяет их с фото.

## Запуск

```bash
cd work/app
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/streamlit run app.py
```

Ключ OpenRouter вставляется в боковой панели («🔑 Ключ API») или кладётся в `work/app/.env`:

```
OPENROUTER_API_KEY=sk-or-v1-...
```

## Как устроено

- `core.py` — проекты и работы на диске, очередь обработки, OCR, оценивание по вариантам, ассистент.
- `hybrid.py` — гибридный детектор блоков DocLayout-YOLO + OpenCV (веса в `models/doclayout_best.pt`).
- `lines.py` — запасной детектор строк на OpenCV, маска листа.
- `sverka.py` — сверка: фото и расшифровка рядом, подсветка строк.
- `export.py` — Excel и PDF.
- `data/mkr4_variants.json` — варианты МКР 4 с эталонами и критериями.

Данные проверок (`projects/`) и фото студентов в репозиторий не попадают.
