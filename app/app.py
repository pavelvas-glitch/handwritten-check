"""Прототип проверки рукописных контрольных. Запуск: streamlit run app.py"""

import re
from html import escape
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import core
from grade_total import has_grade, submitted_total
import model_history
from work_removal import remove_work
from student_identity import manual_identity
import export
import sverka

st.set_page_config(page_title='Проверка контрольных', layout='wide')

st.markdown("""
<style>
:root { --muted: rgba(128,128,128,.95); --faint: rgba(128,128,128,.7); --line: rgba(128,128,128,.2);
        --soft: rgba(128,128,128,.08); --hover: rgba(128,128,128,.12); --accent: #C96442;
        --ok: #4E9A45; --warn: #C08420; --err: #D0583F; --run: #5B8DEF; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 1.8rem; padding-bottom: 4rem; max-width: 1360px; }
h1, h2, h3, h4 { font-family: ui-serif, Georgia, "Times New Roman", serif !important; font-weight: 500 !important; letter-spacing: -.01em; }
h1 { font-size: 1.85rem !important; padding-bottom: 0 !important; }
h4 { font-size: 1.05rem !important; }
.num, .w-score, .score-big, .kpi .v { font-variant-numeric: tabular-nums; }

/* ---- сайдбар ---- */
section[data-testid="stSidebar"] { border-right: 1px solid var(--line); }
section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] { height: 2.2rem; padding: .4rem .6rem 0; }
section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"] { padding-top: 0; }
.brand { font-family: ui-serif, Georgia, serif; font-size: 1.1rem; margin: 0 0 1rem .6rem; }
.side-title { font-size: .68rem; text-transform: uppercase; letter-spacing: .08em; color: var(--faint); margin: 1.2rem 0 .3rem .6rem; }
section[data-testid="stSidebar"] [class*="st-key-proj"] button,
section[data-testid="stSidebar"] .st-key-new_project button {
  justify-content: flex-start !important; border: none !important; background: transparent !important;
  padding: .4rem .6rem !important; min-height: 0 !important; width: 100%; border-radius: .45rem !important; box-shadow: none !important; }
section[data-testid="stSidebar"] [class*="st-key-proj"] button > div,
section[data-testid="stSidebar"] .st-key-new_project button > div { justify-content: flex-start; width: 100%; }
section[data-testid="stSidebar"] [class*="st-key-proj"] button p,
section[data-testid="stSidebar"] .st-key-new_project button p { font-size: .9rem; text-align: left; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; color: inherit; }
section[data-testid="stSidebar"] [class*="st-key-proj"] button:hover,
section[data-testid="stSidebar"] .st-key-new_project button:hover { background: var(--hover) !important; }
section[data-testid="stSidebar"] [class*="st-key-projactive"] button { background: var(--soft) !important; }
section[data-testid="stSidebar"] [class*="st-key-projactive"] button p { font-weight: 600; }
section[data-testid="stSidebar"] .st-key-new_project button p { color: var(--accent); }
section[data-testid="stSidebar"] [data-testid="stExpander"] details { border: none; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary { padding-left: .6rem; }
section[data-testid="stSidebar"] [data-testid="stExpander"] summary p { font-size: .86rem; color: var(--muted); }

/* ---- общее ---- */
.muted { color: var(--muted); font-size: .88rem; }
.subtitle { color: var(--muted); font-size: .9rem; margin: -.2rem 0 .5rem; }
.st { display: inline-flex; align-items: center; gap: .4rem; font-size: .82rem; color: var(--muted); white-space: nowrap; }
.st::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: var(--faint); flex: none; }
.st.ok::before { background: var(--ok); } .st.ok { color: var(--ok); }
.st.warn::before { background: var(--warn); } .st.warn { color: var(--warn); }
.st.err::before { background: var(--err); } .st.err { color: var(--err); }
.st.run::before { background: var(--run); animation: pulse 1.2s ease-in-out infinite; }
@keyframes pulse { 50% { opacity: .3; } }
.flag { font-size: .76rem; color: var(--warn); margin-left: .5rem; font-weight: 500; white-space: nowrap; }
.changed { font-size: .76rem; color: var(--run); margin-left: .5rem; white-space: nowrap; font-variant-numeric: tabular-nums; }
.progress { height: 3px; background: var(--soft); border-radius: 3px; overflow: hidden; margin: 0 0 .6rem; max-width: 280px; }
.progress > div { height: 100%; background: var(--accent); }
.st-key-sections { margin: .2rem 0 1rem; }
.st-key-sections [data-testid="stButtonGroup"] { flex-wrap: wrap; }
.st-key-toolbar, .st-key-filters { flex-wrap: wrap; row-gap: .5rem; }
.st-key-filters [data-testid="stElementContainer"]:has(input) { margin-left: auto; }
.st-key-toolbar [data-testid="stElementContainer"]:has([data-testid="stCheckbox"]) { margin-left: auto; }
.st-key-toolbar button p, .st-key-toolbar label p { white-space: nowrap; }
.st-key-photo img { max-width: none !important; }
[data-testid="stChatMessage"] { background: transparent; padding: .4rem .2rem; }
[class*="st-key-thumb_"] img { border-radius: .3rem; border: 1px solid var(--line); }
.merge-bar { border-left: 2px solid var(--accent); padding: .3rem 0 .3rem .9rem; margin: .4rem 0 .8rem; font-size: .9rem; }
.hint-box { border-left: 2px solid var(--warn); padding: .2rem 0 .2rem .9rem; margin: .4rem 0 .8rem; font-size: .9rem; }
.kbd { display:inline-block; font-size:.7rem; padding:0 .35rem; border:1px solid var(--line); border-bottom-width:2px; border-radius:.3rem; color: var(--muted); }
[class*="st-key-sug_"] button { border-radius: 999px; font-size: .85rem; }

/* ---- список работ ---- */
[class*="st-key-row_"] { position: relative; border-bottom: 1px solid var(--line); gap: 0 !important; }
[class*="st-key-row_"]:hover { background: var(--soft); }
[data-testid="stVerticalBlock"]:has(> [data-testid="stLayoutWrapper"] > [class*="st-key-row_"]) { gap: 0 !important; }
[class*="st-key-row_"] [data-testid="stElementContainer"] { margin: 0 !important; }
[class*="st-key-row_"] [data-testid="stMarkdownContainer"] { margin: 0 !important; }
[class*="st-key-row_"] [data-testid="stMarkdownContainer"] p { margin: 0; }
[data-testid="stMarkdownContainer"]:has(.list-head) { margin-bottom: 0 !important; }

.w-row, .list-head { display: grid; grid-template-columns: 32px minmax(0, 1fr) 72px 132px 72px 76px; align-items: center; column-gap: 16px; }
.w-row { padding: 11px 10px; min-height: 58px; }
.w-row.merge { grid-template-columns: minmax(0, 1fr) 72px 132px 72px; padding: 6px 0; }
.list-head { padding: 0 10px .45rem; margin-bottom: 0; color: var(--faint); font-size: .68rem; text-transform: uppercase; letter-spacing: .07em;
             border-bottom: 1px solid var(--line); margin-top: .6rem; }
.list-head span:nth-child(3), .w-var { text-align: center; }
.list-head span:nth-child(5), .w-score { text-align: right; }
[class*="st-key-work_item_"] { position: relative; }
[class*="st-key-open_"] { position: absolute !important; inset: 0 !important; width: 100% !important; height: 100% !important;
  max-width: none !important; z-index: 3; margin: 0 !important; }
[class*="st-key-open_"] > div, [class*="st-key-open_"] button { width: 100% !important; height: 100% !important; }
[class*="st-key-open_"] button { opacity: 0; cursor: pointer; }
[class*="st-key-cancel_"] { position: absolute !important; right: 10px; top: 50%; transform: translateY(-50%);
  width: auto !important; z-index: 4; margin: 0 !important; }
[class*="st-key-cancel_"] button { min-height: 0; padding: .2rem .7rem; font-size: .8rem; }
.open-hint { text-align: right; color: var(--faint); font-size: .84rem; white-space: nowrap; }
[class*="st-key-row_"]:hover .open-hint { color: var(--accent); }
.w-main { min-width: 0; }
.w-name { font-weight: 550; font-size: .94rem; line-height: 1.25; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.w-sub { color: var(--muted); font-size: .78rem; line-height: 1.3; margin-top: 2px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.w-err { color: var(--err); }
.w-var { font-size: .82rem; color: var(--muted); white-space: nowrap; }
.w-score { font-size: .98rem; font-weight: 550; white-space: nowrap; }
.w-score small { color: var(--faint); font-size: .8rem; font-weight: 400; }
.avatar { width: 32px; height: 32px; border-radius: 50%; display:flex; align-items:center; justify-content:center;
          background: var(--soft); border: 1px solid var(--line); color: var(--muted); font-weight: 600; font-size: .72rem; letter-spacing: .02em; }

/* ---- экран проверки ---- */
.st-key-review_head { border-bottom: 1px solid var(--line); padding-bottom: .4rem; margin-bottom: .6rem; }
.score-big { font-size: 2rem; font-weight: 600; line-height: 1; text-align: right; }
.score-big small { font-size: .95rem; font-weight: 400; color: var(--faint); }
[class*="st-key-crit_"] { border-bottom: 1px solid var(--line); padding: .55rem 0 .7rem; }
.crit-comment { opacity: .85; font-size: .86rem; margin-top: .1rem; line-height: 1.45; }
.crit-quote { color: var(--muted); font-size: .8rem; border-left: 2px solid var(--line); padding-left: .55rem; margin-top: .4rem; }
.summary { color: var(--muted); font-size: .88rem; margin-top: .8rem; line-height: 1.45; }
[class*="st-key-score_box"] input { font-variant-numeric: tabular-nums; font-weight: 600; }

/* ---- расшифровка ---- */
.st-key-tredit textarea { font-family: ui-monospace, SFMono-Regular, Menlo, monospace !important; font-size: .85rem !important; }
.st-key-tr_paper { background: #FFFFFF; color: #1F1E1D; border-radius: .4rem; padding: 1.6rem 2rem;
  box-shadow: 0 1px 3px rgba(0,0,0,.18); border: 1px solid var(--line); }
.st-key-tr_paper p { font-family: "Latin Modern Roman", "CMU Serif", Georgia, serif; font-size: 1.02rem; line-height: 1.75; color: #1F1E1D; }
.st-key-tr_paper .katex { font-size: 1.08em; color: #1F1E1D; }

/* ---- варианты ---- */
.crit-chip { display: grid; grid-template-columns: 2rem 1fr; padding: .35rem 0; border-bottom: 1px solid var(--line); font-size: .86rem; }
.st-key-rules_box { border-bottom: 1px solid var(--line); padding-bottom: 1rem; margin-bottom: .6rem; }
.st-key-common_crit { border-bottom: 1px solid var(--line); padding-bottom: 1rem; margin-bottom: .6rem; }
.crit-chip b { color: var(--accent); font-variant-numeric: tabular-nums; }
.plaque { display:flex; gap: .7rem; flex-wrap: wrap; align-items:center; font-size: .85rem; color: var(--muted); margin: -.2rem 0 .7rem; }
.plaque b { color: inherit; font-weight: 600; }

/* ---- итоги ---- */
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); border-top: 1px solid var(--line); border-bottom: 1px solid var(--line); margin-bottom: 1.2rem; }
.kpi { padding: .9rem 1rem .8rem; }
.kpi + .kpi { border-left: 1px solid var(--line); }
.kpi .v { font-size: 1.6rem; font-weight: 600; line-height: 1.1; }
.kpi .l { color: var(--muted); font-size: .8rem; margin-top: .2rem; }
/* ---- узкие экраны ---- */
@media (max-width: 1280px) {
  .w-row, .list-head { grid-template-columns: 32px minmax(0, 1fr) 56px 118px 64px; column-gap: 12px; }
  .w-row.merge { grid-template-columns: minmax(0, 1fr) 56px 118px 64px; }
  .open-hint, .list-head span:nth-child(6) { display: none; }
}
@media (max-width: 900px) {
  .w-row, .list-head { grid-template-columns: 32px minmax(0, 1fr) 110px 60px; }
  .w-var, .list-head span:nth-child(3) { display: none; }
}</style>
""", unsafe_allow_html=True)


# ---------- помощники ----------

def fmt(x: float) -> str:
    """Число по-русски: 4,5 вместо 4.5."""
    return f'{x:g}'.replace('.', ',')


def plural(n: int, one: str, few: str, many: str) -> str:
    n10, n100 = n % 10, n % 100
    word = one if n10 == 1 and n100 != 11 else few if 2 <= n10 <= 4 and not 12 <= n100 <= 14 else many
    return f'{n} {word}'


def pill(d: dict) -> str:
    if d.get('confirmed'):
        return '<span class="st ok">Подтверждена</span>'
    if d['status'] == 'готов черновик':
        if any(s.get('doubt') for s in d['scores']):
            return '<span class="st warn">Есть спорное</span>'
        return '<span class="st">Черновик</span>'
    if d['status'] == 'ошибка':
        return '<span class="st err">Ошибка</span>'
    if d['status'] == 'загружена':
        return '<span class="st">Не обработана</span>'
    if d['status'] == 'отменена':
        return '<span class="st">Отменена</span>'
    return f'<span class="st run">{escape(d["status"].capitalize())}</span>'


def status_text(d: dict) -> str:
    return 'Подтверждена' if d.get('confirmed') else {'готов черновик': 'Черновик'}.get(d['status'], d['status'].capitalize())


def total(d: dict) -> tuple[float, float]:
    return submitted_total(d['scores'])


def plain(t: str) -> str:
    """LaTeX → читаемый текст для мест, где формулы не отрисовываются (плашки, списки)."""
    for a, b in [('\\to', '→'), ('\\infty', '∞'), ('\\left', ''), ('\\right', ''), ('\\cdot', '·'),
                 ('\\log', 'log'), ('\\lim', 'lim'), ('\\ne', '≠'), ('\\pm', '±'), ('\\varepsilon', 'ε'),
                 ('\\forall', '∀'), ('\\exists', '∃'), ('\\in', '∈'), ('\\mathbb N', 'ℕ'), ('\\mathbb R', 'ℝ')]:
        t = t.replace(a, b)
    t = re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', r'(\1)/(\2)', t)
    t = re.sub(r'\\frac(\d)(\d)', r'\1/\2', t)
    t = re.sub(r'\\[a-zA-Z]+', '', t)
    return t.replace('$', '').replace('{', '').replace('}', '')


def who(d: dict) -> str:
    return d.get('student') or 'ФИО не распознано'


def initials(d: dict) -> str:
    parts = (d.get('student') or '?').replace('.', ' ').split()
    return ''.join(p[0] for p in parts[:2]).upper()


def open_work(wid: str) -> None:
    st.session_state.work = wid
    st.session_state.section = 'Проверка'


def page_image(work: core.Work) -> Path:
    if not work.page.exists():
        core.make_page(work)
    return work.page


UNREADABLE = '[неразборчиво]'


def render_line(line: str) -> str:
    """Строка расшифровки для markdown: подсветка нечитаемого, зачёркнутое оставляем как ~~ ~~."""
    return line.replace(UNREADABLE, ':orange-background[неразборчиво]')


def paper_markdown(text: str) -> str:
    """Строка, целиком состоящая из одной формулы, выводится крупно, как выключная формула в LaTeX."""
    text = re.sub(r'\\frac(?=\s*\{)', r'\\dfrac', text)
    out = []
    for line in text.split('\n'):
        t = line.strip()
        if t.startswith('$$') or (t.startswith('$') and t.endswith('$') and t.count('$') == 2 and len(t) > 2):
            out.append('\n$$' + t.strip('$') + '$$\n')
        else:
            out.append(render_line(line) + '  ')
    return '\n'.join(out)


def transcript_pane(d: dict, tkey: str, wid: str) -> bool:
    text = st.session_state[tkey]
    original = d.get('transcript_ocr') or d['transcript']
    n_bad = text.count(UNREADABLE)
    info = []
    if n_bad:
        info.append(f'<span class="st warn">неразборчиво: {n_bad}</span>')
    if text != original:
        info.append('<span class="st ok">исправлено вручную</span>')

    c0, c1, c2 = st.columns([1.6, 1.3, 2.1], vertical_alignment='center')
    c0.markdown(' '.join(info) or '&nbsp;', unsafe_allow_html=True)
    editing = c1.toggle('Править', key=f'edit{wid}')
    regrade = c2.button('Пересчитать баллы', type='primary', width='stretch',
                        disabled=text == d['transcript'], help='Оценить заново по исправленной расшифровке')
    if editing:
        with st.container(key='tredit'):
            st.text_area('Текст расшифровки', key=tkey, height=690, label_visibility='collapsed')
        h, r = st.columns([3, 1.6], vertical_alignment='center')
        h.markdown('<div class="muted">Формулы в $…$, нечитаемое — [неразборчиво]. '
                   'Нажмите вне поля, чтобы применить.</div>', unsafe_allow_html=True)
        r.button('Сбросить правки', width='stretch', disabled=text == original,
                 on_click=lambda: st.session_state.update({tkey: original}))
    else:
        with st.container(height=740, border=False, key='tr_paper'):
            st.markdown(paper_markdown(text))
    return regrade


def chat_ui(history: list, save, works: list[dict], key: str, height: int,
            suggestions: list[str], image: Path | None = None, intro: str = '') -> None:
    """Чат с ассистентом. history — список {'role','content'}; save(history) сохраняет его."""
    pending = st.session_state.pop(f'ask_{key}', None)
    with st.container(height=height, border=True, key=f'chatbox_{key}'):
        if not history and not pending:
            st.markdown(f'<div class="muted" style="margin-bottom:.6rem">{intro}</div>', unsafe_allow_html=True)
            for k, q in enumerate(suggestions):
                st.button(q, key=f'sug_{key}_{k}', on_click=lambda q=q: st.session_state.update({f'ask_{key}': q}))
        for m in history:
            with st.chat_message(m['role'], avatar=None):
                st.markdown(m['content'])
        if pending:
            with st.chat_message('user'):
                st.markdown(pending)
            with st.chat_message('assistant'):
                with st.spinner('Думаю…'):
                    try:
                        answer = core.ask(pending, history, meta, works, image, grade_model)
                    except Exception as exc:  # noqa: BLE001
                        answer = f'Не получилось ответить: {exc}'
                st.markdown(answer)
            save(history + [{'role': 'user', 'content': pending}, {'role': 'assistant', 'content': answer}])
    c1, c2 = st.columns([6, 1], vertical_alignment='center')
    with c1:
        q = st.chat_input('Спросите про работу…' if image else 'Спросите про все работы…', key=f'input_{key}')
    if c2.button('Очистить', key=f'clear_{key}', disabled=not history, width='stretch'):
        save([])
        st.rerun()
    if q:
        st.session_state[f'ask_{key}'] = q
        st.rerun()


def appeal_view(work, d: dict, img, wid: str, ref_panel) -> None:
    """Экран для очной апелляции: работа студента, все критерии с баллами и комментариями проверки,
    изменение балла с обязательной причиной, история. Показ идёт очно, под контролем преподавателя."""
    st.markdown('<div class="muted" style="margin:-.2rem 0 .6rem">Очный показ работы: критерии и комментарии '
                'проверки как есть. Изменённый балл фиксируется с причиной.</div>', unsafe_allow_html=True)
    if not d['scores']:
        st.info('У работы пока нет оценки.')
        return
    pub = d.get('public') or {}
    items = [{'name': s_['criterion'], 'comment': s_.get('comment', ''), 'points': s_['points'], 'max': s_['max']}
             for s_ in d['scores']]
    ex = d.get('explain') or {}
    ex_items = ex.get('items') if len(ex.get('items') or []) == len(d['scores']) else None
    if not ex_items:
        c1_, c2_ = st.columns([1.4, 3], vertical_alignment='center')
        if c1_.button('Расписать критерии', type='primary', key=f'exgen{wid}'):
            with st.spinner('Расписываю, что требовалось по каждому пункту…'):
                try:
                    core.explain_criteria(work, meta, grade_model)
                    st.rerun()
                except Exception as exc:  # noqa: BLE001
                    st.error(f'Не удалось расписать критерии: {exc}')
        c2_.caption('ИИ распишет по эталону и правилам, что должно быть в работе для полного балла '
                    'и за что даётся часть. Для работ с теми же пунктами описание берётся готовым.')
    left, right = st.columns([1.1, 1], gap='large')
    with left:
        with st.container(height=760, border=True, key='photo'):
            st.image(str(img), width='stretch')
    with right, st.container(height=760, border=True, key='appeal_right'):
        total_before = sum(s_['points'] for s_ in d['scores'])
        new_vals, reasons = [], []
        for k, (s_, it) in enumerate(zip(d['scores'], items), 1):
            with st.container(key=f'crit_ap_{wid}_{k}'):
                a, b = st.columns([4, 1.3], vertical_alignment='center')
                a.markdown(f"**{k}. {escape(it['name'])}** · {fmt(s_['points'])} из {fmt(s_['max'])}")
                v = b.number_input(f'из {fmt(s_["max"])}', 0.0, float(s_['max']), float(s_['points']), .5,
                                   format='%g', key=f'ap_{wid}_{k}')
                new_vals.append(v)
                if ex_items and ex_items[k - 1].get('full'):
                    st.markdown('**Для полного балла:** ' + ex_items[k - 1]['full'])
                    if ex_items[k - 1].get('partial'):
                        st.markdown('<span class="muted">Частично:</span> ' + ex_items[k - 1]['partial'],
                                    unsafe_allow_html=True)
                if it.get('comment') and s_['points'] < s_['max']:
                    st.markdown('**Почему снято:** ' + it['comment'])
                r = ''
                if abs(v - s_['points']) > 1e-9:
                    r = st.text_input('Причина изменения', key=f'apr_{wid}_{k}',
                                      placeholder='например: обоснование есть в строке 9')
                reasons.append(r)
        total_after = sum(new_vals)
        st.markdown(f'<div class="score-big" style="text-align:left;margin:.6rem 0">{fmt(total_before)}'
                    + (f' → {fmt(total_after)}' if abs(total_after - total_before) > 1e-9 else '')
                    + '<small> / 10</small></div>', unsafe_allow_html=True)
        changes = [{'n': k, 'from': s_['points'], 'to': v, 'reason': r.strip()}
                   for k, (s_, v, r) in enumerate(zip(d['scores'], new_vals, reasons), 1) if abs(v - s_['points']) > 1e-9]
        note = st.text_input('Комментарий к апелляции (необязательно)', key=f'apnote{wid}')
        if st.button('Завершить апелляцию', type='primary', key=f'apdone{wid}',
                     help='Зафиксировать итог: оценка сохранена или изменена, с причинами'):
            if any(not ch['reason'] for ch in changes):
                st.error('Для каждого изменённого балла нужна причина.')
            else:
                core.record_appeal(work, changes, note)
                for k in range(1, len(d['scores']) + 1):
                    for key in (f'ap_{wid}_{k}', f'apr_{wid}_{k}', f'score_{wid}_{k}'):
                        st.session_state.pop(key, None)
                st.session_state.pop(f'apnote{wid}', None)
                st.toast('Апелляция зафиксирована')
                st.rerun()
        ready = bool(pub.get('items')) and len(pub['items']) == len(d['scores'])
        with st.expander('Лист проверки на руки (без задания)' + (' · есть подозрение на утечку' if pub.get('leaks') else '')):
            if not ready:
                st.caption('Лист для студента: пункты и комментарии без условия, формул и чисел из задания.')
                if st.button('Подготовить лист', key=f'pubgen{wid}'):
                    with st.spinner('Готовлю формулировки для студента…'):
                        try:
                            core.public_view(work, meta, grade_model)
                            st.rerun()
                        except Exception as exc:  # noqa: BLE001
                            st.error(f'Не удалось подготовить формулировки: {exc}')
            else:
                ed = []
                for k, it in enumerate(pub['items'], 1):
                    n_ = st.text_input(f'Пункт {k}', it['name'], key=f'pubn_{wid}_{k}')
                    c_ = st.text_input(f'Комментарий {k}', it.get('comment', ''), key=f'pubc_{wid}_{k}',
                                       label_visibility='collapsed', placeholder='без комментария')
                    ed.append({**it, 'name': n_, 'comment': c_})
                fb = st.text_area('Отзыв', pub.get('feedback', ''), key=f'pubf_{wid}', height=80)
                b1_, b2_, b3_ = st.columns([1.3, 1.3, 1.6])
                if b1_.button('Сохранить', key=f'pubsave{wid}'):
                    core.save_public(work, meta, ed, fb)
                    st.rerun()
                if b2_.button('Переформулировать', key=f'pubre{wid}', help='ИИ заново, без условия и формул'):
                    with st.spinner('Переформулирую…'):
                        core.public_view(work, meta, grade_model, force=True)
                    for k in range(1, len(pub['items']) + 1):
                        st.session_state.pop(f'pubn_{wid}_{k}', None); st.session_state.pop(f'pubc_{wid}_{k}', None)
                    st.session_state.pop(f'pubf_{wid}', None)
                    st.rerun()
                if pub.get('leaks'):
                    st.warning('; '.join(pub['leaks'][:4]))
                else:
                    import datetime as _dt3
                    items_now = [{**it, 'points': s_['points'], 'max': s_['max']} for it, s_ in zip(pub['items'], d['scores'])]
                    b3_.download_button('Лист проверки (PDF)', export.check_sheets_pdf(
                        [(d, {**pub, 'items': items_now})], meta['name'], _dt3.date.today().strftime('%d.%m.%Y')),
                        f"Лист проверки — {d.get('student') or d['name']}.pdf", 'application/pdf', key=f'pubpdf{wid}')
        if ex_items:
            import datetime as _dt4
            st.download_button('Скачать разбор критериев (PDF)', export.appeal_sheet_pdf(
                d, ex_items, meta['name'], _dt4.date.today().strftime('%d.%m.%Y')),
                f"Разбор критериев — {d.get('student') or d['name']}.pdf", 'application/pdf', key=f'expdf{wid}',
                width='stretch', help='Всё из этой колонки: критерии, что нужно для полного балла, почему снято. '
                                      'На листе пометка об обязательном возврате и строки для подписей.')
        with st.expander('Эталон'):
            ref_panel()
            if ex_items and st.button('Расписать критерии заново', key=f'exre{wid}'):
                with st.spinner('Расписываю заново…'):
                    core.explain_criteria(work, meta, grade_model, force=True)
                st.rerun()
        for a_ in reversed(d.get('appeals') or []):
            ch = '; '.join(f"п.{c['n']} {fmt(c['from'])} → {fmt(c['to'])}: {c['reason']}" for c in a_['changes']) or 'без изменений'
            st.markdown(f'<div class="muted">Апелляция {a_["date"].replace("T", " ")}: оценка {a_["result"]} '
                        f'({fmt(a_["before"])} → {fmt(a_["after"])}). {escape(ch)}'
                        + (f' {escape(a_["note"])}' if a_.get('note') else '') + '</div>', unsafe_allow_html=True)


# ---------- сайдбар ----------
with st.sidebar:
    st.markdown('<div class="brand">Проверка работ</div>', unsafe_allow_html=True)
    if st.button('+ Новая проверка', key='new_project', width='stretch'):
        st.session_state.project = None
        st.rerun()
    st.markdown('<div class="side-title">Проверки</div>', unsafe_allow_html=True)
    for p in core.list_projects():
        m = p.load()
        n = len(p.works())
        active = st.session_state.get('project') == p.path.name
        key = ('projactive_' if active else 'proj_') + p.path.name.replace('-', '_')
        if st.button(m['name'], key=key, width='stretch'):
            st.session_state.project = p.path.name
            st.session_state.section = 'Работы' if n else 'Задание'
            st.session_state.pop('work', None)
            st.rerun()
    st.write('')
    src = core.key_source()
    with st.expander('Ключ API' + ('' if src else ' — не задан'), expanded=not src):
        st.caption('Ключ OpenRouter для распознавания и оценки. '
                   + ('Сейчас используется ключ из интерфейса.' if src == 'interface'
                      else f'Сейчас ключ берётся из {Path(src).parent.name}/.env.' if src else 'Ключ ещё не задан.'))
        new_key = st.text_input('Ключ', type='password', placeholder='sk-or-v1-…', label_visibility='collapsed')
        remember = st.checkbox('Запомнить на этом компьютере', value=True,
                               help='Сохранить в work/app/.env (файл не попадает в git)')
        if st.button('Сохранить ключ', disabled=not new_key.strip(), width='stretch'):
            core.set_api_key(new_key, remember)
            err = core.check_api_key()
            if err:
                st.error(f'Ключ не принят: {err}')
            else:
                st.success('Ключ работает')
    with st.expander('Настройки моделей'):
        ocr_presets = (
            'qwen/qwen3-vl-235b-a22b-instruct', 'qwen/qwen3.5-397b-a17b',
            'qwen/qwen3-vl-8b-instruct', 'qwen/qwen3-vl-30b-a3b-instruct', 'qwen/qwen4-max',
        )

        def model_picker(label, role, default, presets):
            key = f'model_picker_{role}'

            def remember_selection():
                try:
                    model_history.remember(role, st.session_state.get(key) or '')
                except OSError:
                    st.warning('Модель выбрана, но не удалось записать её в историю.')

            selected = st.selectbox(
                label, model_history.choices(role, default, presets), key=key,
                accept_new_options=True, on_change=remember_selection,
                help='Выберите модель из списка или введите её ID в OpenRouter.',
            )
            return (selected or '').strip() or default

        ocr_model = model_picker('OCR', 'ocr', core.OCR_MODEL, ocr_presets)
        grade_model = model_picker('Оценивание', 'grade', core.GRADE_MODEL, ocr_presets[:2])
        use_enhanced = st.checkbox('OCR по обработанному фото', True)

# ---------- новая проверка ----------
if not st.session_state.get('project'):
    st.title('Новая проверка')
    st.markdown('<div class="subtitle">Одна проверка — одна контрольная: эталон, критерии и все работы студентов.</div>',
                unsafe_allow_html=True)
    with st.form('new', border=False):
        c, _ = st.columns([2, 3])
        name = c.text_input('Название', placeholder='Например, МКР 4')
        if st.form_submit_button('Создать проверку', type='primary') and name.strip():
            st.session_state.project = core.create_project(name.strip()).path.name
            st.session_state.section = 'Задание'
            st.rerun()
    st.stop()

project = core.Project(core.PROJECTS / st.session_state.project)
meta = project.load()
if isinstance(meta.get('criteria'), list):  # старый формат таблицей
    meta['criteria'] = '\n'.join(f"{c['name']} — {c['max']:g} б. {c.get('description', '')}" for c in meta['criteria'])
works_all = project.works()
datas = [w.load() for w in works_all]
n_conf = sum(d['confirmed'] for d in datas)

st.title(meta['name'])
sub = f"{plural(len(datas), 'работа', 'работы', 'работ')} · подтверждено {n_conf}" if datas else 'Работ пока нет'
bar = (f'<div class="progress"><div style="width:{100 * n_conf / len(datas):.0f}%"></div></div>' if datas else '')
st.markdown(f'<div class="subtitle">{sub}</div>{bar}', unsafe_allow_html=True)
with st.container(key='sections'):
    section = st.segmented_control('Раздел', ['Задание', 'Работы', 'Проверка', 'Итоги', 'Ассистент'],
                                   key='section', default='Задание', label_visibility='collapsed') or 'Задание'

# ---------- Задание ----------
if section == 'Задание':
    variants = meta.get('variants') or []
    st.markdown('<div class="subtitle">У каждого варианта своё условие, эталон и закреплённые критерии. '
                'Все работы одного варианта оцениваются по одной шкале.</div>', unsafe_allow_html=True)
    vbar = st.container(horizontal=True, gap='small', key='vbar')
    t1 = t2 = vbar
    if t1.button('+ Вариант', width='content'):
        variants.append({'title': f'Вариант {len(variants) + 1}', 'condition': '', 'reference': '', 'criteria': []})
        project.save({**meta, 'variants': variants})
        st.rerun()
    texts = [d.get('transcript', '') for d in datas if d.get('transcript')]
    if t2.button('Найти варианты по работам', width='content', disabled=not texts,
                 help='ИИ соберёт разные условия из шапок обработанных работ'):
        with st.spinner('Ищу разные условия в работах…'):
            found = core.detect_variants(texts, grade_model)
        known = {v['condition'] for v in variants}
        for c in found:
            if c not in known:
                variants.append({'title': f'Вариант {len(variants) + 1}', 'condition': c, 'reference': '', 'criteria': []})
        project.save({**meta, 'variants': variants})
        st.toast(f'Найдено условий: {len(found)}')
        st.rerun()

    common = []  # общие критерии теперь пишутся свободным текстом в «Как оценивать»
    with st.container(key='rules_box'):
        st.markdown('#### Как оценивать')
        st.markdown('<div class="muted">Одно поле на всё: эталон, критерии, шкала, за что снижать, ориентиры по баллам. '
                    'Пишите как удобно — модель сама разберёт и применит к каждой работе. '
                    'Условия и эталоны конкретных вариантов — в карточках ниже.</div>', unsafe_allow_html=True)
        rules = st.text_area('Как оценивать', meta.get('rules', ''), height=320, key='rules_txt', label_visibility='collapsed',
                             placeholder='Оценка по 10-балльной шкале, целые числа.\n'
                                         'Любой предел или теорему нужно записать в общем виде с условиями до применения.\n'
                                         'Полностью верная работа: 8–9 с замечанием, идеальная: 10.\n'
                                         'Ответ в итоговой записи важнее всего.\n'
                                         'Метод верный, ответ неверен: 4–5. Пусто или бессвязно: 1.')
        r1_, r2_, _ = st.columns([1.2, 1.6, 3], vertical_alignment='center')
        integer = r2_.checkbox('Только целые баллы', value=meta.get('integer_scores', False), key='rules_int')
        if r1_.button('Сохранить', type='primary', width='stretch', key='rules_save'):
            project.save({**meta, 'rules': rules, 'integer_scores': integer, 'common_criteria': [],
                          'reference': '', 'criteria': ''})
            st.toast('Сохранено. Чтобы пересчитать баллы — «Переоценить» в разделе «Работы».')
            st.rerun()
    if not core.has_teacher_criteria(project.load()):
        st.warning('Критерии не заданы — проверка работ не начнётся, пока вы не заполните «Как оценивать» '
                   'или критерии вариантов.')
    if variants:
        st.markdown('#### Варианты')
    else:
        st.markdown('<div class="muted" style="margin-top:.6rem">Если у контрольной несколько вариантов, добавьте их кнопкой '
                    '«+ Вариант» или «Найти варианты по работам» — тогда у каждой работы будет свой эталон.</div>',
                    unsafe_allow_html=True)

    for k, v in enumerate(variants):
        total_max = sum(c['max'] for c in core.criteria_for(v, meta))
        n_works = sum(1 for d in datas if d.get('variant_no') == k + 1)
        label = f"**Вариант {k + 1}** · {v['title']} · {total_max:g} б." + (f" · {plural(n_works, 'работа', 'работы', 'работ')}" if n_works else '')
        with st.expander(label, expanded=not v.get('reference')):
            c1, c2 = st.columns([1.15, 1], gap='large')
            with c1:
                title = st.text_input('Название', v['title'], key=f'vt{k}')
                cond = st.text_area('Условие', v['condition'], key=f'vc{k}', height=90)
                ref = st.text_area('Эталонное решение', v['reference'], key=f'vr{k}', height=190,
                                   placeholder='Решение текстом, формулы в $…$. Можно загрузить файл или попросить ИИ.')
                u1, u2 = st.columns([1.3, 1])
                up = u1.file_uploader('Файл с решением', type=['pdf', 'png', 'jpg', 'jpeg', 'txt'], key=f'vu{k}',
                                      label_visibility='collapsed')
                if up is not None and st.session_state.get(f'vu_done{k}') != up.name:
                    with st.spinner('Читаю файл…'):
                        v['reference'] = (v['reference'] + '\n\n' if v['reference'] else '') + core.file_to_text(up.name, up.getvalue())
                    st.session_state[f'vu_done{k}'] = up.name
                    st.session_state.pop(f'vr{k}', None)
                    project.save({**meta, 'variants': variants})
                    st.rerun()
                if u2.button('Решить и составить критерии', key=f'vs{k}', disabled=not cond.strip(), width='stretch'):
                    with st.spinner('Решаю задачу…'):
                        sol = core.solve_variant(cond, meta.get('lecture_text', ''), grade_model)
                    v.update(condition=cond, reference=sol.get('reference', ''),
                             criteria=[{'name': c['name'], 'max': float(c.get('max') or 1), 'description': c.get('description', '')}
                                       for c in sol.get('criteria', [])])
                    if v['title'].startswith('Вариант') and sol.get('title'):
                        v['title'] = sol['title']
                    for key in (f'vt{k}', f'vr{k}', f'vk{k}'):
                        st.session_state.pop(key, None)
                    project.save({**meta, 'variants': variants})
                    st.rerun()
                if ref.strip():
                    with st.container(border=True):
                        st.markdown('<div class="muted">Так эталон увидит проверяющий</div>', unsafe_allow_html=True)
                        st.markdown(ref.replace('\n', '  \n'))
            with c2:
                st.markdown('<div class="muted" style="margin-bottom:.4rem">'
                            + ('Заданы свои критерии — этот вариант оценивается по ним.' if v.get('criteria') else
                               'Своих критериев нет — вариант оценивается по общим из «Как оценивать».')
                            + '</div>', unsafe_allow_html=True)
                crit_txt = st.text_area('Критерии варианта — по строке на пункт: «что — баллы — что засчитывать»',
                                        core.criteria_to_text(v.get('criteria', [])), key=f'vk{k}', height=220,
                                        placeholder='Переход к пределу — 2 б. — записано a = ½(a + 81/a)\n'
                                                    'Отбор корня — 1 б. — объяснено, почему не −9\nОтвет 9 — 2 б.')
                st.markdown('<div class="muted" style="margin:.2rem 0 .3rem">Закреплённые пункты:</div>', unsafe_allow_html=True)
                for c in v.get('criteria', []):
                    st.markdown(f'<div class="crit-chip"><b>{fmt(c["max"])}</b><span>{escape(plain(c["name"]))}'
                                f'<span class="muted"> — {escape(plain(c.get("description", "")))}</span></span></div>'
                                if c.get('description') else f'<div class="crit-chip"><b>{fmt(c["max"])}</b><span>{escape(plain(c["name"]))}</span></div>',
                                unsafe_allow_html=True)
                s1, s2 = st.columns([1.2, 1])
                if s1.button('Сохранить вариант', type='primary', key=f'vsave{k}', width='stretch'):
                    try:
                        crit = core.parse_criteria(crit_txt, grade_model)
                    except Exception as exc:  # noqa: BLE001
                        st.error(f'Не удалось разобрать критерии: {exc}')
                        crit = v.get('criteria', [])
                    v.update(title=title, condition=cond, reference=ref, criteria=crit)
                    st.session_state.pop(f'vk{k}', None)
                    project.save({**meta, 'variants': variants})
                    st.toast('Вариант сохранён. Чтобы применить к работам — «Переоценить» в разделе «Работы».')
                    st.rerun()
                with s2.popover('Удалить', width='stretch'):
                    if st.button('Удалить вариант', key=f'vdel{k}', type='primary'):
                        variants.pop(k)
                        project.save({**meta, 'variants': variants})
                        st.rerun()

    st.write('')
    with st.popover('Удалить проверку'):
        st.write('Проверка и все загруженные работы будут удалены.')
        if st.button('Удалить навсегда', type='primary'):
            core.delete_project(project)
            st.session_state.project = None
            st.rerun()

# ---------- Работы ----------
elif section == 'Работы':
    roster = meta.get('roster') or []
    with st.expander(f'Список группы ({len(roster)})' if roster else 'Список группы — загрузите, чтобы ФИО сопоставлялись'):
        st.markdown('<div class="muted">По строке на студента: «Фамилия Имя Отчество», группа — через «;» или табуляцию. '
                    'Можно вставить столбец из Excel или загрузить файл (первый столбец — ФИО, второй — группа). '
                    'Распознанные ФИО сопоставляются со списком, а кто не сдал работу — попадёт в «Итоги» с нулём.</div>',
                    unsafe_allow_html=True)
        g1, g2 = st.columns([1.4, 1], gap='large')
        roster_txt = g1.text_area('Список', '\n'.join(f"{r['name']}; {r['group']}" if r.get('group') else r['name'] for r in roster),
                                  height=200, key='roster_txt', label_visibility='collapsed',
                                  placeholder='Басак Андрей Олегович; БТАДБ262\nВескин Артемий; БТАДБ262\n…')
        roster_file = g2.file_uploader('Файл', type=['xlsx', 'xls', 'csv', 'txt'], key='roster_file',
                                       label_visibility='collapsed')
        with g2.container(horizontal=True, gap='small'):
            if st.button('Сохранить и сопоставить', type='primary', width='content'):
                new = core.parse_roster(roster_txt, roster_file.getvalue() if roster_file else None,
                                        roster_file.name if roster_file else '')
                project.save({**project.load(), 'roster': new})
                stats = core.match_all(project)
                st.session_state.pop('roster_txt', None)
                st.toast(f"В списке {len(new)}. Сопоставлено: {stats['exact'] + stats['sure']}, "
                         f"проверить: {stats['unsure']}, не найдено: {stats['none']}")
                st.rerun()
            if roster and st.button('Сопоставить заново', width='content', help='Без запросов к модели'):
                stats = core.match_all(project)
                st.toast(f"Сопоставлено: {stats['exact'] + stats['sure']}, проверить: {stats['unsure']}, не найдено: {stats['none']}")
                st.rerun()
        if roster:
            absent = core.absent_students(project)
            if absent:
                g2.markdown(f'<div class="muted" style="margin-top:.5rem">Нет работы: '
                            f'{escape(", ".join(r["name"] for r in absent[:12]))}{" …" if len(absent) > 12 else ""}</div>',
                            unsafe_allow_html=True)

    with st.expander('Добавить работы', expanded=not works_all):
        a, b = st.columns(2, gap='large')
        with a:
            st.markdown('**Из папки**')
            known = core.candidate_folders()
            pick = st.selectbox('Папка', [None] + known, label_visibility='collapsed',
                                format_func=lambda p: 'Выберите папку…' if p is None else f'{p.name}  ·  {len(core.images_in(p))} фото')
            manual = st.text_input('Путь', placeholder='или вставьте путь к папке', label_visibility='collapsed')
            folder = Path(manual).expanduser() if manual.strip() else pick
            if st.button('Добавить из папки', disabled=folder is None):
                if not folder.is_dir():
                    st.error('Папка не найдена')
                else:
                    added = sum(project.add_image(f.name, f.read_bytes(), str(f)) is not None for f in core.images_in(folder))
                    st.toast(f'Добавлено работ: {added}')
                    st.rerun()
        with b:
            st.markdown('**Отдельные файлы**')
            files = st.file_uploader('Фото', type=['jpg', 'jpeg', 'png', 'webp'], accept_multiple_files=True,
                                     label_visibility='collapsed')
            if st.button('Добавить файлы', disabled=not files):
                added = sum(project.add_image(f.name, f.getvalue()) is not None for f in files)
                st.toast(f'Добавлено работ: {added}')
                st.rerun()

    if works_all:
        IDLE = ('загружена', 'ошибка', 'отменена', 'готов черновик')
        # к обработке: новые, с ошибкой, отменённые и «зависшие» (статус обработки, но задачи нет — например, после перезапуска)
        todo = [w for w, d in zip(works_all, datas)
                if d['status'] in ('загружена', 'ошибка', 'отменена') or (d['status'] not in IDLE and not core.is_busy(w))]
        running = [w for w in works_all if core.is_busy(w)]
        drafts = [w for w, d in zip(works_all, datas) if not d['confirmed'] and d['status'] == 'готов черновик']
        ready_crit = core.has_teacher_criteria(meta)
        if not ready_crit:
            st.warning('Проверка не начнётся без критериев: заполните «Как оценивать» в разделе «Задание» '
                       'или задайте критерии вариантам.')
        with st.container(horizontal=True, vertical_alignment='center', gap='small', key='toolbar'):
            run_new = st.button(f'Обработать новые ({len(todo)})', type='primary', disabled=not todo or not ready_crit,
                                width='content')
            regrade = st.button('Переоценить', width='content', disabled=not drafts or not ready_crit,
                                help='Пересчитать баллы неподтверждённых работ без повторного распознавания')
            redo = st.button('Распознать заново', width='content', disabled=not drafts or not ready_crit,
                             help='Повторить OCR и оценку для неподтверждённых работ')
            with st.popover('Распознать все заново', disabled=bool(running) or not ready_crit,
                            help='Повторить распознавание и оценивание всех загруженных работ'):
                st.write(f'Все работы ({len(works_all)}) будут распознаны и оценены заново.')
                st.write('Текущие расшифровки и баллы будут заменены. Оценки нужно будет подтвердить снова.')
                redo_all = st.button('Запустить для всех', key='confirm_redo_all', type='primary')
            if running and st.button(f'Отменить всё ({len(running)})', width='content', key='cancel_all',
                                     help='Снять из очереди и остановить идущую обработку'):
                core.cancel_all(running)
                st.toast('Обработка отменяется')
                st.rerun()
            merge_mode = st.toggle('Склеить страницы', key='merge_mode', width='content',
                                   help='Если одна работа снята на несколько фото: отметьте их и объедините')
        with st.container(horizontal=True, vertical_alignment='center', gap='small', key='filters'):
            flt = st.segmented_control('Фильтр', ['Все', 'Черновики', 'Спорные', 'Подтверждённые'], default='Все',
                                       label_visibility='collapsed', key='flt', width='content') or 'Все'
            query = st.text_input('Поиск', placeholder='Поиск по ФИО или группе', label_visibility='collapsed', width=300)
        batch = works_all if redo_all else todo if run_new else drafts if (regrade or redo) else []
        if batch:
            if not (meta.get('criteria') or meta.get('reference') or meta.get('rules') or meta.get('variants')):
                st.warning('Сначала заполните «Как оценивать» в разделе «Задание».')
            else:
                for w in batch:
                    core.enqueue(w, meta, use_enhanced=use_enhanced, ocr_model=ocr_model,
                                 grade_model=grade_model, redo_ocr=redo or redo_all)
                st.toast(f'В очереди: {len(batch)}. Можно уже проверять готовые работы.')
                st.rerun()

        # подсказка: обработанные фото без ФИО — вероятно, продолжение предыдущей работы
        by_time = sorted(zip(works_all, datas), key=lambda x: x[1].get('name', ''))
        orphans = [(k, w, d) for k, (w, d) in enumerate(by_time)
                   if k > 0 and d['status'] == 'готов черновик' and not d.get('student') and not d['confirmed']]
        if orphans and not merge_mode:
            with st.container(key='orphans'):
                st.markdown(f'**Похоже на вторые страницы: {len(orphans)}.** На этих фото не нашлось ФИО. '
                            'Если это продолжение работы, снятой перед ними, их можно присоединить.')
                for k, w, d in orphans[:6]:
                    pw, pd_ = by_time[k - 1]
                    c0, c1, c2, c3 = st.columns([.6, .6, 4, 1.6], vertical_alignment='center')
                    c0.image(str(pw.enhanced if pw.enhanced.exists() else pw.original), width=56)
                    c1.image(str(w.enhanced if w.enhanced.exists() else w.original), width=56)
                    c2.markdown(f'<div class="w-name">{escape(d["name"])}</div>'
                                f'<div class="w-sub">после «{escape(who(pd_))}» · {escape(pd_["name"])}</div>',
                                unsafe_allow_html=True)
                    if c3.button('Присоединить', key=f'join_{w.path.name}', width='stretch'):
                        core.merge(pw, [w])
                        core.enqueue(pw, meta, use_enhanced=use_enhanced, ocr_model=ocr_model, grade_model=grade_model)
                        st.toast('Страница присоединена, работа переоценивается')
                        st.rerun()

        def keep(d: dict) -> bool:
            if flt == 'Черновики' and (d['confirmed'] or d['status'] != 'готов черновик'):
                return False
            if flt == 'Спорные' and (d['confirmed'] or not any(s.get('doubt') for s in d['scores'])):
                return False
            if flt == 'Подтверждённые' and not d['confirmed']:
                return False
            q = query.strip().lower()
            return not q or q in (d.get('student') or '').lower() or q in (d.get('group') or '').lower()

        n_busy = core.busy(works_all)

        @st.fragment(run_every=2 if n_busy else None)
        def work_list():
            ws = project.works()
            ds = [w.load() for w in ws]
            running = core.busy(ws)
            if n_busy and not running:
                st.rerun()  # всё обработано — обновить страницу целиком
            if running:
                done = sum(d['status'] in ('готов черновик', 'ошибка') for d in ds)
                st.progress(done / len(ds), f'Обрабатывается {running} · готово {done} из {len(ds)}. '
                                            'Готовые работы уже можно открывать.')
            if merge_mode:
                shown = sorted(zip(ws, ds), key=lambda x: x[1].get('name', ''))
            else:
                shown = sorted([(w, d) for w, d in zip(ws, ds) if keep(d)],
                               key=lambda x: (x[1].get('group') or '', x[1].get('student') or 'я'))
            selected = [(w, d) for w, d in shown if st.session_state.get(f'sel_{w.path.name}')]
            if merge_mode:
                with st.container(key='merge_bar'):
                    if len(selected) < 2:
                        st.markdown('<div class="merge-bar">Отметьте фото одной работы — минимум два. '
                                    'Список отсортирован по времени съёмки, страницы встанут в этом порядке.</div>',
                                    unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="merge-bar"><b>Получится одна работа из {len(selected)} страниц.</b> '
                                    'Проверьте порядок и, если нужно, выберите первую страницу.</div>',
                                    unsafe_allow_html=True)
                        names = [d['name'] for _, d in selected]
                        first = st.selectbox('Первая страница (с ФИО)', range(len(selected)),
                                             format_func=lambda k: f'{names[k]} · {who(selected[k][1])}', key='merge_first')
                        order = [selected[first]] + [x for k, x in enumerate(selected) if k != first]
                        cols = st.columns(7)
                        for k, (w, d) in enumerate(order):
                            with cols[k % 7]:
                                st.image(str(w.enhanced if w.enhanced.exists() else w.original), width='stretch')
                                st.caption(f'Стр. {k + 1} · ' + escape(d['name'][-8:]))
                        if st.button(f'Склеить {len(order)} фото в одну работу', type='primary'):
                            core.merge(order[0][0], [w for w, _ in order[1:]])
                            core.enqueue(order[0][0], meta, use_enhanced=use_enhanced, ocr_model=ocr_model,
                                         grade_model=grade_model)
                            for w, _ in order:
                                st.session_state.pop(f'sel_{w.path.name}', None)
                            st.session_state.merge_mode = False
                            st.rerun()
            st.write('')
            st.markdown('<div class="list-head"><span></span><span>Студент</span><span>Вариант</span><span>Статус</span>'
                        '<span>Балл</span><span></span></div>', unsafe_allow_html=True)
            for w, d in shown:
                with st.container(key=f'row_{w.path.name}'):
                    n_pages = len(w.pages)
                    ready_ = d['status'] == 'готов черновик'
                    mstat = (d.get('roster_match') or {}).get('status')
                    mnote = {'unsure': f"проверьте ФИО: прочитано «{d.get('student_raw', '')}»",
                             'none': f"нет в списке: «{d.get('student_raw', '')}»"}.get(mstat, '') if roster and not d.get('student_locked') else ''
                    sub = ' · '.join(x for x in [d.get('group') or 'группа не распознана',
                                                 f'{n_pages} стр.' if n_pages > 1 else '', mnote] if x)
                    err = f'<div class="w-sub w-err">{escape(d["error"][:140])}</div>' if d.get('error') else ''
                    var = (f'<span class="w-var">вар. {escape(str(d["variant"]))}</span>' if d.get('variant')
                           else '<span class="w-var none">—</span>')
                    score = f'{fmt(total(d)[0])}<small> / {fmt(total(d)[1])}</small>' if has_grade(d) else ''
                    info = (f'<div class="w-main" title="{escape(d["name"])}"><div class="w-name">{escape(who(d))}</div>'
                            f'<div class="w-sub">{escape(sub)}</div>{err}</div>{var}'
                            f'<div class="w-pill">{pill(d)}</div><div class="w-score">{score}</div>')
                    if merge_mode:
                        c0, cimg, c1, c4 = st.columns([.35, .55, 7.2, 1.1], vertical_alignment='center')
                        c0.checkbox('Выбрать', key=f'sel_{w.path.name}', label_visibility='collapsed')
                        with cimg.container(key=f'thumb_{w.path.name}'):
                            st.image(str(w.enhanced if w.enhanced.exists() else w.original), width=52)
                        c1.markdown(f'<div class="w-row merge">{info}</div>', unsafe_allow_html=True)
                        c4.button('Открыть', key=f'openb_{w.path.name}', on_click=open_work, args=(w.path.name,),
                                  disabled=not ready_, width='stretch')
                    else:
                        item, actions = st.columns([8.5, 1.15], gap='small', vertical_alignment='center')
                        with item.container(key=f'work_item_{w.path.name}'):
                            hint = f'<div class="open-hint">{"Открыть →" if ready_ else ""}</div>'
                            st.markdown(f'<div class="w-row"><div class="avatar">{escape(initials(d))}</div>{info}{hint}</div>',
                                        unsafe_allow_html=True)
                            if ready_ and st.button('Открыть', key=f'open_{w.path.name}', on_click=open_work,
                                                    args=(w.path.name,)):
                                st.rerun(scope='app')
                        with actions:
                            if core.is_busy(w):
                                if d['status'] != 'отменяется':
                                    st.button('Отменить', key=f'stop_work_{w.path.name}', on_click=core.cancel,
                                              args=(w,), help='Остановить обработку этой работы')
                            else:
                                with st.popover('Удалить', help='Убрать эту работу из проверки'):
                                    st.write(f"Удалить работу «{d['name']}» из проверки?")
                                    if st.button('Подтвердить удаление', key=f'remove_confirm_{w.path.name}'):
                                        try:
                                            remove_work(project, w)
                                        except (ValueError, OSError) as exc:
                                            st.error(f'Не удалось удалить работу: {exc}')
                                        else:
                                            if st.session_state.get('work') == w.path.name:
                                                st.session_state.pop('work', None)
                                            st.session_state.pop(f'sel_{w.path.name}', None)
                                            st.toast('Работа удалена из проверки')
                                            st.rerun(scope='app')
                if merge_mode and st.session_state.get('section') == 'Проверка':
                    st.rerun(scope='app')
            if not shown:
                st.markdown('<p class="muted" style="padding:1rem .4rem">Ничего не найдено.</p>', unsafe_allow_html=True)

        work_list()

# ---------- Проверка ----------
elif section == 'Проверка':
    ready = sorted([(w, d) for w, d in zip(works_all, datas) if d['status'] == 'готов черновик'],
                   key=lambda x: (x[1].get('variant_no') or 99, x[1].get('group') or '', x[1].get('student') or 'я'))
    if not ready:
        st.info('Нет обработанных работ. Добавьте и обработайте их в разделе «Работы».')
        st.stop()
    ids = [w.path.name for w, _ in ready]
    labels = {w.path.name: f"{who(d)}  ·  {d.get('group') or 'группа ?'}"
                           + (f"  ·  вар. {d['variant']}" if d.get('variant') else '') + f"  ·  {status_text(d)}"
              for w, d in ready}
    if st.session_state.get('work') not in ids:
        st.session_state.work = ids[0]
    i = ids.index(st.session_state.work)
    work, d = ready[i]
    wid = work.path.name
    variants = meta.get('variants') or []
    variant = variants[d['variant_no'] - 1] if d.get('variant_no') and d['variant_no'] <= len(variants) else None

    # плашка: вариант, страницы, прогресс, сколько осталось
    import datetime as _dt
    stamps = sorted(_dt.datetime.fromisoformat(x['confirmed_at']) for x in datas if x.get('confirmed_at'))
    gaps = [(b_ - a_).total_seconds() for a_, b_ in zip(stamps, stamps[1:]) if 0 < (b_ - a_).total_seconds() < 900]
    per = (sum(gaps) / len(gaps)) if len(gaps) >= 2 else 90
    left_n = len(datas) - n_conf
    eta = f'≈ {max(1, round(left_n * per / 60))} мин' if left_n else 'всё проверено'
    bits = [f"<b>Вариант {d['variant']}</b> · {escape(plain(variant['title']))}" if variant else '<b>Вариант не определён</b>',
            f'{len(work.pages)} стр.', f'проверено <b>{n_conf}</b> из {len(datas)}', f'осталось {eta}']
    st.markdown('<div class="plaque">' + '<span>·</span>'.join(f'<span>{x}</span>' for x in bits) + '</div>',
                unsafe_allow_html=True)

    nav1, nav2, nav3 = st.columns([.6, 8, .6])
    nav1.button('←', key='nav_prev', disabled=i == 0, width='stretch', on_click=open_work, args=(ids[i - 1],),
                help='Предыдущая (←)')
    jump = nav2.selectbox('Работа', ids, index=i, label_visibility='collapsed', key=f'jump{wid}',
                          format_func=lambda k: f'{ids.index(k) + 1} / {len(ids)}   ·   {labels[k]}')
    if jump != wid:
        open_work(jump)
        st.rerun()
    nav3.button('→', key='nav_next', disabled=i == len(ids) - 1, width='stretch',
                on_click=open_work, args=(ids[min(i + 1, len(ids) - 1)],), help='Следующая (→)')
    components.html("""<script>
    const doc = window.parent.document;
    if (!window.parent.__checkHotkeys) {
      window.parent.__checkHotkeys = true;
      doc.addEventListener('keydown', (e) => {
        const el = doc.activeElement, tag = (el && el.tagName || '').toLowerCase();
        const typing = tag === 'input' || tag === 'textarea' || (el && el.isContentEditable);
        const click = (sel) => { const b = doc.querySelector(sel + ' button'); if (b && !b.disabled) { e.preventDefault(); b.click(); } };
        if (e.key === 'Enter' && (!typing || e.metaKey || e.ctrlKey)) click('.st-key-confirm');
        else if (!typing && e.key === 'ArrowLeft') click('.st-key-nav_prev');
        else if (!typing && e.key === 'ArrowRight') click('.st-key-nav_next');
      });
    }
    </script>""", height=0)

    new_scores = [{**s_, 'points': float(st.session_state.get(f'score_{wid}_{k}', s_['points']))}
                  for k, s_ in enumerate(d['scores'])]
    got, mx = submitted_total(new_scores)

    with st.container(key='review_head'):
        h1, h2, h3, h4 = st.columns([2.6, 1.5, 1.1, 1.7], vertical_alignment='center')
        roster = meta.get('roster') or []
        cur = d.get('student') or ''
        saved_group = d.get('group') or ''
        if roster:
            names = list(dict.fromkeys(r['name'] for r in roster))
            opts = ([cur] if cur and cur not in names else []) + names
            m = d.get('roster_match') or {}
            label = 'ФИО' + {'exact': ' · из списка', 'sure': ' · из списка', 'unsure': ' · проверьте',
                             'none': ' · нет в списке'}.get(m.get('status'), '')
            name = h1.selectbox(label, opts, index=opts.index(cur) if cur in opts else None,
                                key=f'name{wid}:{cur}', accept_new_options=True,
                                placeholder='Выберите из списка или введите ФИО',
                                help=f"Прочитано на листе: «{d.get('student_raw', '')}»" if d.get('student_raw') else None)
        else:
            name = h1.text_input('ФИО', d.get('student', ''), key=f'name{wid}', placeholder='Не распознано')
        name = name or ''
        group = h2.text_input('Группа', saved_group, key=f'group{wid}:{saved_group}', placeholder='Не распознана')
        identity_changed = name.strip() != cur or group.strip() != saved_group
        if h1.button('Сохранить ФИО', key=f'save_identity{wid}', disabled=not identity_changed):
            identity = manual_identity(name, group, roster)
            work.update(**identity)
            st.session_state.pop(f'pdf{wid}', None)
            st.rerun()
        h3.markdown(f'<div class="score-big">{fmt(got)}<small> / {fmt(mx)}</small></div>'
                    f'<div style="text-align:right;margin-top:.5rem">{pill(d)}</div>', unsafe_allow_html=True)
        with h4:
            confirm_btn = st.button('Снять подтверждение' if d['confirmed'] else 'Подтвердить и дальше →',
                                    key='confirm', type='secondary' if d['confirmed'] else 'primary', width='stretch',
                                    help='Enter (в поле ввода — Cmd/Ctrl+Enter)')
            save_btn = st.button('Сохранить черновик', width='stretch')

    pages = work.pages
    m1, m2, m3, m4 = st.columns([2.4, 1.3, 1.2, 1], vertical_alignment='center')
    mode = m1.segmented_control('Режим', ['Сверка', 'Оценка', 'Ассистент', 'Апелляция'], default='Сверка',
                                key=f'mode{wid}', label_visibility='collapsed') or 'Сверка'
    view = m2.segmented_control('Фото', ['Чернила', 'Оригинал'], default='Чернила',
                                key=f'view{wid}', label_visibility='collapsed') or 'Чернила'
    page_no = 1
    if len(pages) > 1:
        page_no = m3.segmented_control('Страница', list(range(1, len(pages) + 1)), default=1,
                                       format_func=lambda k: f'стр. {k}', key=f'pg{wid}',
                                       label_visibility='collapsed') or 1
    page = pages[page_no - 1]
    shown = work.flat(page) if work.flat(page).exists() else page  # выровненный лист, если есть
    img = work.ink(page) if view == 'Чернила' and work.ink(page).exists() else shown
    tkey = f't{wid}'
    if tkey not in st.session_state:
        st.session_state[tkey] = d['transcript']
    regrade_btn = False

    def ref_panel():
        if not variant:
            return
        with st.expander(f"Эталон · вариант {d['variant']}", expanded=False):
            st.markdown(f"**Условие.** {variant['condition']}")
            st.markdown(variant['reference'].replace('\n', '  \n'))
            st.markdown('**Критерии:** ' + '; '.join(f"{c['name']} — {fmt(c['max'])}" for c in core.criteria_for(variant, meta)))

    if mode == 'Апелляция':
        appeal_view(work, d, img, wid, ref_panel)
    elif mode == 'Сверка':
        page_blocks = (d.get('page_blocks') or [])
        blocks = page_blocks[page_no - 1] if page_no - 1 < len(page_blocks) else []
        texts = d.get('page_transcripts') or [d['transcript']]
        dark = getattr(getattr(st.context, 'theme', None), 'type', 'light') == 'dark'
        components.html(sverka.html(img, blocks, dark, 740, texts[min(page_no, len(texts)) - 1] if texts else '',
                                    d.get('header') if page_no == 1 else None),
                        height=760)
        e1, e2, e3, _ = st.columns([1.3, 1.5, 1.6, 2], vertical_alignment='center')
        editing = e1.toggle('Править строки', key=f'edit{wid}')
        if page_no > 1:
            with e3.popover(f'Отделить стр. {page_no}'):
                st.write('Страница станет отдельной работой, эта работа будет переоценена.')
                if st.button('Отделить', type='primary', key=f'split{wid}'):
                    new = core.split_page(project, work, page_no - 1)
                    for w_ in (work, new):
                        core.enqueue(w_, meta, use_enhanced=use_enhanced, ocr_model=ocr_model, grade_model=grade_model)
                    st.rerun()
        if editing:
            if blocks:
                st.markdown('<div class="muted">Номера совпадают со строками выше. Формулы в $…$.</div>', unsafe_allow_html=True)
                cols = st.columns(2)
                new_texts = []
                for k, b_ in enumerate(blocks):
                    new_texts.append(cols[k % 2].text_area(f'Строка {k + 1}', b_['text'], key=f'blk{wid}_{page_no}_{k}',
                                                           height=68))
                if e2.button('Применить правки', type='primary'):
                    for b_, t_ in zip(blocks, new_texts):
                        b_['text'] = t_
                    page_blocks[page_no - 1] = blocks
                    texts = list(texts)
                    texts[page_no - 1] = '\n'.join(t_ for t_ in new_texts if t_.strip())
                    joined = core.join_pages(texts)
                    work.update(page_blocks=page_blocks, page_transcripts=texts, transcript=joined)
                    st.session_state[tkey] = joined
                    st.toast('Расшифровка обновлена. Баллы можно пересчитать во вкладке «Оценка».')
                    st.rerun()
            else:
                transcript_pane(d, tkey, wid)
    else:
        left, right = st.columns([1.1, 1], gap='large')
        with left:
            with st.container(height=780, border=True, key='photo'):
                st.image(str(img), width='stretch')
            st.markdown('<div class="muted" style="margin-top:.4rem"><span class="kbd">←</span> <span class="kbd">→</span> '
                        'соседняя работа · <span class="kbd">Enter</span> подтвердить и дальше</div>', unsafe_allow_html=True)
        with right:
            if mode == 'Ассистент':
                chat_ui(d.get('chat', []), lambda h: work.update(chat=h), [d], f'w{wid}', 720,
                        ['Где в решении ошибка?', 'Сверь расшифровку с фото: что прочитано неверно?',
                         'Почему поставлен такой балл?', 'Есть ли в работе обоснование ответа?'],
                        image=work.ink(page) if work.ink(page).exists() else page, intro='Ассистент видит фото, расшифровку, баллы, эталон и критерии этой работы.')
            else:
                with st.container(height=780, border=False):
                    ref_panel()
                    if not d['scores']:
                        st.warning('Работа не подошла ни к одному варианту. Проверьте условие в шапке '
                                   'или добавьте вариант в разделе «Задание».')
                    for k, s_ in enumerate(d['scores']):
                        with st.container(key=f'crit_{wid}_{k}'):
                            t, p_ = st.columns([4, 1.15])
                            flag = '<span class="flag">сверить с фото</span>' if s_.get('doubt') else ''
                            cur = float(st.session_state.get(f'score_{wid}_{k}', s_['points']))
                            ai = s_.get('ai_points')
                            changed = (f'<span class="changed">ИИ: {fmt(ai)} → вы: {fmt(cur)}</span>'
                                       if ai is not None and abs(ai - cur) > 1e-9 else '')
                            t.markdown(f'**{s_["criterion"]}**' + (' ' if flag or changed else ''))
                            t.markdown(f'<div style="margin-top:-.7rem">{flag}{changed}</div>'
                                       f'<div class="crit-comment">{escape(s_["comment"])}</div>'
                                       + (f'<div class="crit-quote">{escape(s_["evidence"])}</div>' if s_.get('evidence') else ''),
                                       unsafe_allow_html=True)
                            with p_.container(key=f'score_box_{wid}_{k}'):
                                st.number_input(f'из {s_["max"]:g}', 0.0, float(s_['max']), float(s_['points']), 0.5,
                                                format='%g', key=f'score_{wid}_{k}')
                    if d.get('summary'):
                        st.markdown(f'<div class="summary">{escape(d["summary"])}</div>', unsafe_allow_html=True)
                    st.write('')
                    st.markdown('**Отзыв студенту**')
                    fkey = f'fb{wid}'
                    if fkey not in st.session_state:
                        st.session_state[fkey] = d.get('feedback', '')
                    st.text_area('Отзыв', key=fkey, height=110, label_visibility='collapsed',
                                 placeholder='Короткий комментарий для студента. Попадёт в PDF.')
                    r1, r2, r3 = st.columns([1.3, 1.2, 1.4])

                    def gen_feedback():
                        try:
                            st.session_state[fkey] = core.write_feedback({**d, 'scores': new_scores,
                                                                          'transcript': st.session_state[tkey]}, meta, grade_model)
                        except Exception as exc:  # noqa: BLE001
                            st.session_state[f'fberr{wid}'] = str(exc)

                    r1.button('Написать отзыв' if not st.session_state[fkey] else 'Переписать отзыв',
                              on_click=gen_feedback, width='stretch')
                    if st.session_state.pop(f'fberr{wid}', None):
                        st.error('Не удалось написать отзыв')
                    regrade_btn = r2.button('Пересчитать', help='Пересчитать баллы по расшифровке', width='stretch')
                    if r3.button('PDF для студента', width='stretch', key=f'mkpdf{wid}'):
                        item = {**d, 'scores': new_scores, 'transcript': st.session_state[tkey],
                                'feedback': st.session_state[fkey], 'student': name, 'group': group}
                        with st.spinner('Собираю PDF…'):
                            st.session_state[f'pdf{wid}'] = export.to_pdf([(item, work.pages)], meta['name'])
                    if st.session_state.get(f'pdf{wid}'):
                        st.download_button('Скачать PDF', st.session_state[f'pdf{wid}'],
                                           f"{meta['name']} — {name or d['name']}.pdf", 'application/pdf', type='primary')
    transcript = st.session_state[tkey]

    def save(**extra):
        identity = manual_identity(name, group, roster) if identity_changed else {}
        if identity:
            st.session_state.pop(f'pdf{wid}', None)
        work.update(transcript=transcript, scores=new_scores,
                    feedback=st.session_state.get(f'fb{wid}', d.get('feedback', '')), **identity, **extra)

    if confirm_btn:
        if d['confirmed']:
            save(confirmed=False)
        else:
            save(confirmed=True, confirmed_at=_dt.datetime.now().isoformat(timespec='seconds'))
            rest = [x for x in ids[i + 1:] + ids[:i] if not core.Work(work.path.parent / x).load()['confirmed']]
            if rest:
                st.session_state.work = rest[0]
        st.rerun()
    if save_btn:
        save()
        st.toast('Сохранено')
    if regrade_btn:
        save()
        with st.spinner('Оцениваю…'):
            try:
                res = core.grade(transcript, meta, grade_model)
                res.pop('student'), res.pop('group')
                st.session_state.pop(f'fb{wid}', None)
                work.update(confirmed=False, **res)
                for k in range(len(new_scores) + 10):
                    st.session_state.pop(f'score_{wid}_{k}', None)
            except Exception as exc:  # noqa: BLE001
                st.error(str(exc))
        st.rerun()

# ---------- Ассистент по всем работам ----------
elif section == 'Ассистент':
    ready_d = [d for d in datas if d.get('transcript')]
    if not ready_d:
        st.info('Сначала обработайте работы — ассистент ищет по расшифровкам.')
        st.stop()
    chat_ui(meta.get('chat', []), lambda h: project.save({**project.load(), 'chat': h}), ready_d, 'project', 640,
            ['Какие ошибки встречаются чаще всего?', 'У кого ответ без обоснования?',
             'Какие работы стоит перепроверить в первую очередь?', 'Найди, кто использовал определение по Гейне'],
            intro=f'Ассистент видит расшифровки и баллы всех {len(ready_d)} обработанных работ, эталон и критерии. '
                  'Фото не отправляются — для вопросов по почерку откройте работу во вкладке «Проверка».')

# ---------- Итоги ----------
else:
    if not works_all:
        st.info('Работ пока нет.')
        st.stop()
    scored = [d for d in datas if has_grade(d)]
    graded = [total(d)[0] for d in scored]
    maxes = [total(d)[1] for d in scored]
    doubts = sum(any(s.get('doubt') for s in d['scores']) for d in datas if not d['confirmed'])
    n_groups = len({d.get("group") for d in datas if d.get("group")})
    kpis = [(f'{n_conf} из {len(datas)}', 'подтверждено'),
            (f'{sum(graded) / len(graded):.1f}'.replace('.', ',') if graded else '—',
             f'средний балл из {fmt(max(maxes))}' if maxes else 'средний балл'),
            (str(doubts), 'со спорными местами'),
            (str(n_groups), plural(n_groups, 'группа', 'группы', 'групп').split(' ', 1)[1])]
    st.markdown('<div class="kpis">' + ''.join(f'<div class="kpi"><div class="v">{v}</div><div class="l">{l}</div></div>'
                                             for v, l in kpis) + '</div>', unsafe_allow_html=True)
    st.write('')

    only_conf = st.toggle('Только подтверждённые', value=False, key='only_conf')
    base = [d for d in scored if d['confirmed'] or not only_conf]
    accent = '#C96442'
    if base:
        g1, g2 = st.columns(2, gap='large')
        with g1:
            st.markdown('#### Распределение баллов')
            dist = pd.DataFrame({'Балл': [total(d)[0] for d in base]})
            st.altair_chart(alt.Chart(dist).mark_bar(color=accent, cornerRadiusTopLeft=3, cornerRadiusTopRight=3)
                            .encode(x=alt.X('Балл:O', title='Итоговый балл', axis=alt.Axis(labelAngle=0)),
                                    y=alt.Y('count()', title='Работ'), tooltip=['Балл', 'count()'])
                            .properties(height=240), width='stretch')
        with g2:
            st.markdown('#### Где теряют баллы')
            crit = pd.DataFrame([{'Критерий': s['criterion'], 'Набрано, %': 100 * s['points'] / s['max']}
                                 for d in base for s in d['scores'] if s['max']])
            crit = (crit.groupby('Критерий')['Набрано, %'].agg(['mean', 'count']).reset_index()
                    .rename(columns={'mean': 'Набрано, %', 'count': 'Работ'}).sort_values('Набрано, %').head(8))
            st.altair_chart(alt.Chart(crit).mark_bar(color=accent, cornerRadiusEnd=3)
                            .encode(y=alt.Y('Критерий:N', sort='x', title=None, axis=alt.Axis(labelLimit=260)),
                                    x=alt.X('Набрано, %:Q', scale=alt.Scale(domain=[0, 100]), title='Средний % от максимума'),
                                    tooltip=['Критерий', alt.Tooltip('Набрано, %:Q', format='.0f'), 'Работ'])
                            .properties(height=240), width='stretch')
        groups = pd.DataFrame([{'Группа': d.get('group') or '—', 'Балл': total(d)[0], 'Макс': total(d)[1]} for d in base])
        if groups['Группа'].nunique() > 1:
            st.markdown('#### Сравнение групп')
            gstat = groups.groupby('Группа').agg(Средний=('Балл', 'mean'), Работ=('Балл', 'count')).reset_index()
            st.altair_chart(alt.Chart(gstat).mark_bar(color=accent, cornerRadiusEnd=3)
                            .encode(y=alt.Y('Группа:N', title=None), x=alt.X('Средний:Q', title='Средний балл'),
                                    tooltip=['Группа', alt.Tooltip('Средний:Q', format='.1f'), 'Работ'])
                            .properties(height=36 * len(gstat) + 30), width='stretch')

    st.markdown('#### Таблица')
    absent = core.absent_students(project)
    df = export.results_frame(datas, absent)
    st.dataframe(df.drop(columns=['Отзыв студенту']), width='stretch', hide_index=True)

    e1, e2, e3, _ = st.columns([1.3, 1.6, 1.4, 2], vertical_alignment='center')
    e1.download_button('Скачать Excel', export.to_excel(datas, meta['name'], absent), f"{meta['name']}.xlsx",
                       'application/vnd.openxmlformats-officedocument.spreadsheetml.sheet', width='stretch')
    with_photo = e3.checkbox('С фото работ', value=True, key='pdf_photo')
    if e2.button('Собрать PDF всех работ', width='stretch'):
        items = [(w.load(), w.pages) for w in works_all if w.load()['scores'] and (w.load()['confirmed'] or not only_conf)]
        items.sort(key=lambda x: (x[0].get('group') or '', x[0].get('student') or ''))
        with st.spinner(f'Собираю PDF: {len(items)} работ…'):
            st.session_state.pdf_all = export.to_pdf(items, meta['name'], include_photo=with_photo)
    if st.session_state.get('pdf_all'):
        st.download_button('Скачать PDF', st.session_state.pdf_all, f"{meta['name']} — работы.pdf",
                           'application/pdf', type='primary')

    # ---------- листы проверки для студентов и апелляции ----------
    st.write('')
    st.markdown('#### Листы проверки для студентов')
    st.markdown('<div class="muted">По листу нельзя восстановить задание: пункты и комментарии переформулированы без условия, '
                'формул и чисел, фото и расшифровки нет. Перед выдачей каждый лист проверяется на утечку.</div>',
                unsafe_allow_html=True)
    scored_w = [w for w in works_all if w.load().get('scores')]
    with st.container(horizontal=True, gap='small', key='sheets_bar'):
        if st.button(f'Подготовить листы ({len(scored_w)})', type='primary', disabled=not scored_w, width='content',
                     help='ИИ переформулирует пункты для студента; уже готовые и не изменившиеся не пересчитываются'):
            bar = st.progress(0.0, 'Готовлю листы…')
            from concurrent.futures import ThreadPoolExecutor as _TP
            with _TP(4) as ex:
                for i, _ in enumerate(ex.map(lambda w_: core.public_view(w_, meta, grade_model), scored_w), 1):
                    bar.progress(i / len(scored_w), f'Готово {i} из {len(scored_w)}')
            st.rerun()
        appeals_n = sum(len(w.load().get('appeals') or []) for w in works_all)
        st.download_button(f'Протокол апелляций ({appeals_n})', export.appeals_excel([w.load() for w in works_all], meta['name']),
                           f"{meta['name']} — апелляции.xlsx", width='content', disabled=not appeals_n,
                           mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet')
    ready_pub, leaky, missing = [], [], []
    for w in scored_w:
        d_ = w.load()
        pub = d_.get('public') or {}
        if len(pub.get('items') or []) != len(d_['scores']):
            missing.append(d_)
            continue
        items = [{**it, 'points': s_['points'], 'max': s_['max']} for it, s_ in zip(pub['items'], d_['scores'])]
        (leaky if pub.get('leaks') else ready_pub).append((d_, {**pub, 'items': items}))
    if scored_w:
        st.markdown(f'<div class="muted">Готово к выдаче: {len(ready_pub)} · с подозрением на утечку: {len(leaky)} · '
                    f'не подготовлено: {len(missing)}</div>', unsafe_allow_html=True)
    for d_, pub in leaky:
        st.warning(f"{who(d_)}: " + '; '.join(pub['leaks'][:3]) + ' — поправьте во вкладке «Апелляция» работы или подготовьте заново.')
    if ready_pub:
        import datetime as _dt2
        st.download_button(f'Скачать листы проверки ({len(ready_pub)}, PDF)',
                           export.check_sheets_pdf(sorted(ready_pub, key=lambda x: (x[0].get('group') or '', who(x[0]))),
                                                   meta['name'], _dt2.date.today().strftime('%d.%m.%Y')),
                           f"{meta['name']} — листы проверки.pdf", 'application/pdf')
