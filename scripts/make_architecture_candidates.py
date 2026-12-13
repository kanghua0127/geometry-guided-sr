import argparse
from pathlib import Path
from PIL import Image,ImageDraw
p=argparse.ArgumentParser();p.add_argument('--root',default='data/DIV2K');p.add_argument('--out',default='reports/figures/architecture_candidates.png');a=p.parse_args()
files=sorted((Path(a.root)/'DIV2K_valid_LR_bicubic/X4').glob('*.png'));canvas=Image.new('RGB',(240*4,180*((len(files)+3)//4)),'white');draw=ImageDraw.Draw(canvas)
for i,f in enumerate(files):
    im=Image.open(f).convert('RGB');im.thumbnail((230,150));x=(i%4)*240;y=(i//4)*180;canvas.paste(im,(x,y+22));draw.text((x+4,y+4),f.stem,fill='black')
Path(a.out).parent.mkdir(parents=True,exist_ok=True);canvas.save(a.out)
