from pathlib import Path
from PIL import Image,ImageDraw,ImageChops
import csv
# Fixed complete Set5 list, no selecting only favorable results.
ids=['baby','bird','butterfly','head','woman'];out=Path('reports/figures');out.mkdir(exist_ok=True)
for key in ids:
    gt=Image.open(f'third_party/SwinIR/testsets/Set5/HR/{key}.png').convert('RGB');lr=Image.open(f'third_party/SwinIR/testsets/Set5/LR_bicubic/X4/{key}x4.png').convert('RGB');panels=[('LR nearest',lr.resize(gt.size,Image.Resampling.NEAREST)),('Bicubic',lr.resize(gt.size,Image.Resampling.BICUBIC))]
    for e in ['E0','E3','E4']:
        path=Path('runs/E0/set5')/f'{key}_sr.png' if e=='E0' else Path(f'runs/pilot/{e}/set5')/f'{key}_sr.png'
        if path.exists():panels.append((e,Image.open(path).convert('RGB')))
    panels.append(('GT',gt));w,h=gt.size;side=min(160,w,h);box=((w-side)//2,(h-side)//2,(w+side)//2,(h+side)//2)
    canvas=Image.new('RGB',(side*len(panels),side+24),'white');draw=ImageDraw.Draw(canvas)
    for i,(title,im) in enumerate(panels):canvas.paste(im.crop(box),(i*side,24));draw.text((i*side+4,4),title,fill='black')
    canvas.save(out/f'{key}_fixed_center.png')
    for e,im in panels:
        if e in ['E0','E3','E4']:ImageChops.difference(im,gt).point(lambda v:min(255,v*8)).save(out/f'{key}_{e}_error_x8.png')
