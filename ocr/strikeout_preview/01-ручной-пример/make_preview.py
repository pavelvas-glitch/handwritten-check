"""Manual annotation preview, not an automatic strikeout detector."""
import ast
import json
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[3]
OUT = Path(__file__).resolve().parent
# Reuse the exact saved function without its unavailable preprocess import.
module = ast.parse((ROOT / 'ink_preprocessing.py').read_text())
function = next(n for n in module.body if isinstance(n, ast.FunctionDef) and n.name == 'enhance_ink')
ns = {'np': np, 'cv2': cv2, 'Image': Image}
exec(compile(ast.Module(body=[function], type_ignores=[]), 'ink_preprocessing.py', 'exec'), ns)
source = ROOT / 'мкр 4/IMAGE 2026-10-26 23:04:21.jpg'
page = ImageOps.exif_transpose(Image.open(source)).convert('RGB')
# Handwriting preview with 24 px padding; the personal header is excluded.
core = (95, 160, 744, 1120)
pad = 24
crop_box = (core[0]-pad, core[1]-pad, core[2]+pad, core[3]+pad)
clean = ns['enhance_ink'](page.crop(crop_box)).convert('RGB')
clean.save(OUT / 'enhanced_crop.png')
regions = [(100, 475, 404, 558), (112, 641, 555, 719), (103, 982, 618, 1120)]
marked = clean.copy()
draw = ImageDraw.Draw(marked)
font_path = '/System/Library/Fonts/Supplemental/Arial.ttf'
font = ImageFont.truetype(font_path, 21)
small = ImageFont.truetype(font_path, 18)
for i, box in enumerate(regions, 1):
    b = (box[0]-crop_box[0], box[1]-crop_box[1], box[2]-crop_box[0], box[3]-crop_box[1])
    draw.rectangle(b, outline='#c52b32', width=3)
    label = f'{i}: зачёркнуто'
    tx, ty = b[0], b[1]-25
    text_box = draw.textbbox((tx,ty), label, font=small)
    draw.rectangle((text_box[0]-3,text_box[1]-2,text_box[2]+3,text_box[3]+2), fill='white')
    draw.text((tx,ty), label, font=small, fill='#a51f28')
marked.save(OUT / 'marked_crop.png')
w,h=clean.size
canvas=Image.new('RGB',(2*w+60,h+125),'#f0f1f3')
d=ImageDraw.Draw(canvas)
d.text((20,14),'Работа 21 · после enhance_ink',font=font,fill='#20242b')
d.text((20,49),'Обработанная вырезка',font=small,fill='#20242b')
d.text((w+40,49),'Пример разметки зачёркнутых записей',font=small,fill='#20242b')
canvas.paste(clean,(20,80));canvas.paste(marked,(w+40,80))
d.text((20,h+94),'Рамки размечены вручную. Автоматическая детекция не запускалась.',font=small,fill='#444444')
canvas.save(OUT/'strikeout_preview.png')
(OUT/'annotations.json').write_text(json.dumps({'sample':'21','annotation_method':'manual_visual_preview','coordinate_space':'exif_oriented_original','crop_box':crop_box,'processing':'enhance_ink on crop; no full-page lighting correction in this preview','regions':[{'id':i,'bbox':b,'status':'crossed_out'} for i,b in enumerate(regions,1)]},ensure_ascii=False,indent=2))
assert np.array_equal(np.asarray(clean),np.asarray(Image.open(OUT/'enhanced_crop.png')))
print(f'Created preview: {canvas.size}; manual regions: {len(regions)}')
print(OUT/'strikeout_preview.png')
