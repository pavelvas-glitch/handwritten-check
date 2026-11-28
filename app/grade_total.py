"""Final score for a submitted work, independent of the rubric point allocation."""

MINIMUM_RULE = (
    'За любую сданную работу итоговый балл всегда не ниже 1 из 10, включая пустой '
    'лист или работу без верных шагов. По отдельным критериям 0 допустим. '
    'Приложение применяет минимальный итог отдельно, поэтому не добавляй баллы '
    'к критериям искусственно. Итог 0 применяется только при отсутствии работы. '
    'Если OCR не позволяет проверить решение, пометь его для ручной сверки.'
)


def submitted_total(scores: list[dict]) -> tuple[float, float]:
    return max(1, sum(s['points'] for s in scores)), sum(s['max'] for s in scores) or 10


def has_grade(work: dict) -> bool:
    return bool(work.get('scores') or work.get('confirmed'))
