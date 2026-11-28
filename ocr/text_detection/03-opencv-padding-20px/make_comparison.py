import ast, cv2, numpy as np
from pathlib import Path
from PIL import Image,ImageOps,ImageDraw,ImageFont
src=ast.parse(Path('ink_preprocessing.py').read_text())
fn=next(n for n in src.body if isinstance(n,ast.FunctionDef) and n.name=='enhance_ink')
exec(compile(ast.Module(body=[fn],type_ignores=[]),'ink_preprocessing.py','exec'))
p=Path('work/ocr/text_detection/03-opencv-padding-20px')
p.mkdir(parents=True,exist_ok=True)
samples={'21':(95,160,744,1120),'36':None,'38':None}
# Use the same masks and row grouping parameters as the earlier OpenCV pilot.
def find(im):
 gray=np.asarray(im.convert('L'))
 mask=np.uint8(gray<155)
 mask[:,:max(14,mask.shape[1]//22)]=0
 n,lab,stats,_=cv2.connectedComponentsWithStats(mask)
 keep=(stats[:,4]>=5)&(stats[:,3]<=mask.shape[0]*.5)
 keep[0]=False
 mask=np.uint8(keep[lab])
 act=cv2.morphologyEx(np.uint8(mask.sum(axis=1)>=5)[:,None],cv2.MORPH_CLOSE,np.ones((13,1),np.uint8)).ravel()
 out=[]
 edges=np.flatnonzero(np.diff(np.r_[0,act,0]))
 for y,z in zip(edges[::2],edges[1::2]):
  _,x=np.nonzero(mask[y:z])
  if z-y>=12 and x.size>=35:
   out.append((max(0,int(x.min())-5),max(0,int(y)-5),min(im.width,int(x.max())+6),min(im.height,int(z)+5)))
 return out
canvas=Image.new('RGB',(1500,1360),'#eee')
d=ImageDraw.Draw(canvas)
font=ImageFont.truetype('/System/Library/Fonts/Supplemental/Arial.ttf',19)
for i,(name,box) in enumerate(samples.items()):
 page=ImageOps.exif_transpose(Image.open(next(Path('мкр 4').glob(f'*23:04:{name}.jpg')))).convert('RGB')
 if box is None:
  w,h=page.size
  box=(round(.09*w),round(.17*h),round(.91*w),round(.8*h))
 crop=page.crop(box)
 counts=[]
 processed=enhance_ink(crop)
 for j,pic in enumerate([processed,processed]):
  boxes=find(pic);counts.append(len(boxes))
  if j:
   boxes=[(max(0,l-20),max(0,t-20),min(pic.width,r+20),min(pic.height,b+20)) for l,t,r,b in boxes]
   directory=p/name
   directory.mkdir(exist_ok=True)
   for n,coords in enumerate(boxes,1):
    pic.crop(coords).save(directory/f"block-{n:02}.png")
  tile=pic.convert('RGB');tile.thumbnail((470,600))
  sx,sy=tile.width/pic.width,tile.height/pic.height
  x,y=i*500+10,j*675+47
  canvas.paste(tile,(x,y))
  d.text((x,y-33),f'Работа {name} · '+('+20 px с каждой стороны' if j else 'рамки OpenCV')+f' · {len(boxes)} рамок',font=font,fill='black')
  for l,t,r,b in boxes:
   d.rectangle((x+l*sx,y+t*sy,x+r*sx,y+b*sy),outline='#ce203b',width=2)
 print(name,counts)
dest=p/'opencv_padding_20px.png'
canvas.save(dest)
with Image.open(dest) as check:check.verify()
