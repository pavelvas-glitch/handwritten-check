"""Схемы ответов модели (Pydantic). Из них строится json_schema для structured output в OpenRouter,
и ими же проверяется каждый ответ — сломанный или неполный JSON до кода не доходит."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')  # additionalProperties: false — требование strict-режима


# ---------- распознавание страницы ----------

class Header(_Strict):
    name: str
    group: str
    condition: str


class BlockText(_Strict):
    n: int
    text: str


class PageResult(_Strict):
    header: Header
    blocks: list[BlockText]


# ---------- оценивание ----------

class Student(_Strict):
    name: str
    group: str


class Score(_Strict):
    criterion: str
    max: float
    points: float
    comment: str
    evidence: str
    doubt: bool


class GradeResult(_Strict):
    student: Student
    variant: int
    scores: list[Score]
    summary: str
    feedback: str


def json_schema(model: type[BaseModel]) -> dict:
    """JSON Schema без $ref (часть провайдеров не понимает ссылки): определения подставляются на место."""
    schema = model.model_json_schema()
    defs = schema.pop('$defs', {})

    def inline(node):
        if isinstance(node, dict):
            if '$ref' in node:
                return inline(dict(defs[node['$ref'].split('/')[-1]]))
            return {k: inline(v) for k, v in node.items() if k != 'title'}
        if isinstance(node, list):
            return [inline(v) for v in node]
        return node

    return inline(schema)


class GradeFree(_Strict):
    """Оценка без вариантов (общий эталон)."""
    student: Student
    scores: list[Score]
    summary: str
    feedback: str


# ---------- лист проверки для студента ----------

class PublicItem(_Strict):
    n: int
    name: str
    comment: str


class PublicView(_Strict):
    """Обезличенный вид проверки: без условия, формул и выкладок."""
    items: list[PublicItem]
    feedback: str


# ---------- разбор критериев для апелляции ----------

class CriterionExplain(_Strict):
    n: int
    full: str      # что должно быть в работе для полного балла
    partial: str   # за что даётся часть баллов


class CriteriaExplain(_Strict):
    items: list[CriterionExplain]
