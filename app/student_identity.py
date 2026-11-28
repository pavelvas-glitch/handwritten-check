"""Ручное сопоставление ФИО со списком группы."""

from core import _name_tokens


def manual_identity(name: str, group: str, roster: list[dict]) -> dict:
    """Готовит ручную привязку. Неточное ФИО сохраняется без догадки."""
    name, group = ' '.join(name.split()), group.strip()
    tokens = _name_tokens(name)
    matches = [r for r in roster if tokens and _name_tokens(r['name']) == tokens]
    selected = [r for r in matches if r.get('group') == group] if len(matches) > 1 else matches
    if len(selected) == 1:
        entry = selected[0]
        name, group = entry['name'], entry.get('group') or group
        status, score = 'exact', 1.0
    else:
        status, score = ('unsure' if matches else 'none'), 0.0
    return {
        'student': name, 'group': group, 'student_locked': True,
        'roster_match': {'status': status, 'name': name if status == 'exact' else '',
                         'group': group if status == 'exact' else '', 'score': score},
    }
