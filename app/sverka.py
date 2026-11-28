"""Сверка: фото и расшифровка рядом, наведение на строку подсвечивает её на фото (и наоборот)."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

from PIL import Image


def _img64(path: Path, max_side: int = 1600) -> str:
    im = Image.open(path).convert('RGB')
    im.thumbnail((max_side, max_side))
    buf = io.BytesIO()
    im.save(buf, 'JPEG', quality=85)
    return base64.b64encode(buf.getvalue()).decode()


def html(image: Path, blocks: list[dict], dark: bool, height: int = 760, fallback_text: str = '',
         header: dict | None = None) -> str:
    fg, bg, line, muted, paper = (('#F5F4EE', '#262624', 'rgba(255,255,255,.12)', '#9C9A92', '#30302E') if dark
                                  else ('#141413', '#FAF9F5', 'rgba(0,0,0,.10)', '#73726C', '#FFFFFF'))
    def junk(b: dict) -> bool:  # крошечный блок, где модель ничего не прочла
        x1, y1, x2, y2 = b.get('bbox') or (0, 0, 1, 1)
        return b['text'].strip() in ('[неразборчиво]', '') and (x2 - x1) * (y2 - y1) < .01
    from core import clean_block_text, header_block
    has_head = any(b.get('header') for b in blocks)
    hb = None if has_head else header_block(blocks, header)
    blocks = [b if b.get('header') else {**b, 'text': clean_block_text(b['text'], header)} for b in blocks]
    blocks = [b for b in blocks if b['text'] and not junk(b)]
    from lines import merge_overlapping
    head = [b for b in blocks if b.get('header')] or ([hb] if hb else [])
    body = [b for b in blocks if not b.get('header')]
    body = sorted(merge_overlapping([b for b in body if b.get('bbox')]) + [b for b in body if not b.get('bbox')],
                  key=lambda b: (b['bbox'][1] if b.get('bbox') else 9, b['bbox'][0] if b.get('bbox') else 0))
    from core import dedupe_blocks
    body = dedupe_blocks(body)
    framed = [b for b in body if b.get('bbox')]
    if head and not head[0].get('bbox') and framed:  # старые работы: шапка — всё над первым блоком решения
        y_top = min(b['bbox'][1] for b in framed)
        if y_top > .03:
            head = [{**head[0], 'bbox': [min(b['bbox'][0] for b in framed), .01,
                                         max(b['bbox'][2] for b in framed), round(y_top - .004, 4)]}]
    blocks = head + body
    data = json.dumps(blocks or [{'bbox': None, 'text': t} for t in fallback_text.split('\n') if t.strip()],
                      ensure_ascii=False)
    note = '' if blocks else ('<div class="note">Для этой работы нет координат строк — переобработайте её, '
                              'чтобы включить подсветку.</div>')
    return f"""
<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"></script>
<style>
  * {{ box-sizing: border-box; }}
  body {{ margin:0; font-family: -apple-system, "Segoe UI", sans-serif; color:{fg}; background:transparent; }}
  .wrap {{ display:grid; grid-template-columns: 1.05fr 1fr; gap: 18px; height:{height}px; }}
  .photo {{ position:relative; overflow:auto; border:1px solid {line}; border-radius:10px; background:{bg}; }}
  .photo .inner {{ position:relative; }}
  .photo img {{ width:100%; display:block; }}
  .box {{ position:absolute; border:2px solid transparent; border-radius:4px; transition: all .12s; cursor:pointer; }}
  .box:hover, .box.on {{ border-color:#C96442; background: rgba(201,100,66,.16); box-shadow: 0 0 0 2000px rgba(0,0,0,.18); z-index:2; }}
  .text {{ overflow:auto; border-radius:10px; background:{paper}; border:1px solid {line}; padding: 10px 6px; }}
  .ln {{ display:grid; grid-template-columns: 26px 1fr; gap:8px; padding: 7px 10px; border-radius:8px; cursor:pointer;
         font-family: "Latin Modern Roman", "CMU Serif", Georgia, serif; font-size: 16.5px; line-height:1.55; white-space: pre-wrap; }}
  .ln .n {{ font-family:-apple-system, sans-serif; font-size:11px; color:{muted}; padding-top:4px; text-align:right; }}
  .ln:hover, .ln.on {{ background: rgba(201,100,66,.13); }}
  .ln .bad {{ background: rgba(214,150,40,.25); border-radius:3px; padding: 0 3px; }}
  .note {{ font-size:12px; color:{muted}; padding: 4px 12px 8px; }}
  .zoom {{ position:sticky; top:8px; left:8px; z-index:5; display:inline-flex; gap:4px; margin:8px; }}
  .zoom button {{ border:1px solid {line}; background:{paper}; color:{fg}; border-radius:6px; padding:2px 9px; cursor:pointer; }}
</style>
<div class="wrap">
  <div class="photo" id="photo">
    <div class="zoom"><button onclick="z(-1)">−</button><button onclick="z(0)">100%</button><button onclick="z(1)">+</button></div>
    <div class="inner" id="inner"><img id="img" src="data:image/jpeg;base64,{_img64(image)}"></div>
  </div>
  <div class="text" id="text">{note}</div>
</div>
<script>
const blocks = {data};
const inner = document.getElementById('inner'), text = document.getElementById('text'), photo = document.getElementById('photo');
let scale = 1;
function z(d) {{ scale = d === 0 ? 1 : Math.min(3, Math.max(1, scale + d * .5)); inner.style.width = (scale * 100) + '%'; }}
const esc = s => s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');
blocks.forEach((b, i) => {{
  const row = document.createElement('div');
  row.className = 'ln'; row.dataset.i = i;
  row.innerHTML = '<div class="n">' + (i + 1) + '</div><div class="t">' +
      esc(b.text).replace(/\\[неразборчиво\\]/g, '<span class="bad">[неразборчиво]</span>') + '</div>';
  text.appendChild(row);
  if (b.bbox) {{
    const box = document.createElement('div');
    box.className = 'box'; box.dataset.i = i;
    const [x1, y1, x2, y2] = b.bbox;
    Object.assign(box.style, {{left: x1*100+'%', top: y1*100+'%', width: (x2-x1)*100+'%', height: (y2-y1)*100+'%'}});
    inner.appendChild(box);
  }}
}});
function on(i, scrollPhoto, scrollText) {{
  document.querySelectorAll('.on').forEach(e => e.classList.remove('on'));
  const row = text.querySelector('.ln[data-i="' + i + '"]'), box = inner.querySelector('.box[data-i="' + i + '"]');
  if (row) {{ row.classList.add('on'); if (scrollText) row.scrollIntoView({{block:'nearest', behavior:'smooth'}}); }}
  if (box) {{ box.classList.add('on'); if (scrollPhoto) box.scrollIntoView({{block:'center', inline:'nearest', behavior:'smooth'}}); }}
}}
text.addEventListener('mouseover', e => {{ const r = e.target.closest('.ln'); if (r) on(r.dataset.i, false, false); }});
text.addEventListener('click', e => {{ const r = e.target.closest('.ln'); if (r) on(r.dataset.i, true, false); }});
inner.addEventListener('mouseover', e => {{ const b = e.target.closest('.box'); if (b) on(b.dataset.i, false, true); }});
document.addEventListener('mouseleave', () => document.querySelectorAll('.on').forEach(e => e.classList.remove('on')));
const render = () => window.renderMathInElement && renderMathInElement(text, {{delimiters: [
  {{left: '$$', right: '$$', display: true}}, {{left: '\\[', right: '\\]', display: true}}, {{left: '$', right: '$', display: false}}, {{left: '\\(', right: '\\)', display: false}}], throwOnError: false}});
if (window.renderMathInElement) render(); else window.addEventListener('load', render);
</script>"""
