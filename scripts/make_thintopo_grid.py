from pathlib import Path
import json
from PIL import Image,ImageDraw
import numpy as np
from skimage.feature import canny
out=Path('reports/figures');out.mkdir(exist_ok=True)
files=sorted(Path('data/ThinTopo-SR/test/graphs').glob('*.json'))
chosen=[]
for family in ['Y','loop','gap']:
    candidates=[p for p in files if json.loads(p.read_text())['family']==family]
    chosen+=candidates[:2]
for f in chosen:
    key=f.stem;g=json.loads(f.read_text());gt=Image.open(f'data/ThinTopo-SR/test/HR/{key}.png').convert('RGB');lr=Image.open(f'data/ThinTopo-SR/test/LR/{key}x4.png').convert('RGB');panels=[('LR nearest',lr.resize(gt.size,Image.Resampling.NEAREST)),('Bicubic',lr.resize(gt.size,Image.Resampling.BICUBIC))]
    for i in [0,3,4,5]:
        path=Path(f'runs/pilot/E{i}/thintopo/{key}_sr.png')
        if path.exists():panels.append((f'E{i}',Image.open(path).convert('RGB')))
    panels.append(('GT',gt));canvas=Image.new('RGB',(128*len(panels),152),'white');d=ImageDraw.Draw(canvas)
    for i,(name,im) in enumerate(panels):canvas.paste(im,(128*i,24));d.text((128*i+3,4),name,fill='black')
    canvas.save(out/f'thintopo_{g["family"]}_{key}.png')
# Matched edge overlays for the complete predeclared natural test list.
for key in ['baby','bird','butterfly','head','woman']:
    gt=Image.open(f'third_party/SwinIR/testsets/Set5/HR/{key}.png').convert('RGB');b=np.array(gt)/255;w,h=gt.size;side=min(w,h,160);box=((w-side)//2,(h-side)//2,(w+side)//2,(h+side)//2)
    for i in [0,3,4]:
        path=Path(f'runs/E0/set5/{key}_sr.png') if i==0 else Path(f'runs/pilot/E{i}/set5/{key}_sr.png')
        if not path.exists():continue
        im=Image.open(path).convert('RGB');a=np.array(im)/255;p=canny(a.mean(-1),sigma=1,low_threshold=.1,high_threshold=.2);q=canny(b.mean(-1),sigma=1,low_threshold=.1,high_threshold=.2)
        overlay=(np.array(im)*.4).astype('uint8');overlay[p]=[255,0,0];overlay[q]=[0,255,0];overlay[p&q]=[255,255,0]
        Image.fromarray(overlay).crop(box).save(out/f'{key}_E{i}_edge_overlay.png')
