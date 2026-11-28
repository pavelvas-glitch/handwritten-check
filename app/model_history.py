"""Local history of model IDs selected in the sidebar."""
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock

HISTORY_PATH = Path(__file__).resolve().parent / '.model-history.json'
_LOCK = Lock()


def choices(role: str, default: str, presets: tuple[str, ...]) -> list[str]:
    return list(dict.fromkeys([default, *_read().get(role, []), *presets]))


def _read() -> dict[str, list[str]]:
    try:
        data = json.loads(HISTORY_PATH.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}
    if not isinstance(data, dict):
        return {}
    return {role: [item for item in items if isinstance(item, str) and item]
            for role, items in data.items() if isinstance(items, list)}


def remember(role: str, model: str) -> None:
    model = model.strip()
    if not model:
        return
    with _LOCK:
        history = _read()
        history[role] = list(dict.fromkeys([model, *history.get(role, [])]))
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=HISTORY_PATH.parent, delete=False) as temp:
            json.dump(history, temp, ensure_ascii=False, indent=2)
        Path(temp.name).replace(HISTORY_PATH)
