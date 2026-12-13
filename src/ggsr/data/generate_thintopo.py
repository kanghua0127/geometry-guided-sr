"""Controlled dark strokes on light background, Pillow BICUBIC x4 (not MATLAB)."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw

def generate(out,count=200,seed=2026):
    out=Path(out);rows=[]
    # Families split disjointly: training straight/parallel, validation T, test Y/loop/gap.
    for split,families,offset in [('train',['straight','parallel'],0),('valid',['T'],100000),('test',['Y','loop','gap'],200000)]:
        for d in ('HR','LR','masks','graphs'):(out/split/d).mkdir(parents=True,exist_ok=True)
        rng=np.random.default_rng(seed+offset)
        for i in range(count if split=='train' else max(6,count//5)):
            family=families[i%len(families)];size=128;scale=4;sup=4
            width=int(rng.choice([1,2,3,4,6]));gap=int(rng.choice([1,2,3,4,8,12]));y=int(rng.integers(40,80))
            if family=='straight':paths=[[(20,y),(108,y)]]
            elif family=='parallel':paths=[[(20,y),(108,y)],[(20,y+gap+width),(108,y+gap+width)]]
            elif family=='T':paths=[[(20,32),(108,32)],[(64,32),(64,108)]]
            elif family=='Y':paths=[[(24,24),(64,64),(104,24)],[(64,64),(64,108)]]
            elif family=='loop':paths=[[(24,24),(104,24),(104,104),(24,104),(24,24)]]
            else:paths=[[(16,y),(64-gap/2,y)],[(64+gap/2,y),(112,y)]]
            angle=float(rng.uniform(-30,30));phase=rng.uniform(-.5,.5,2);shift=rng.uniform(-2,2,2)+phase
            rad=np.deg2rad(angle);cs,sn=np.cos(rad),np.sin(rad)
            paths=[[(float(64+cs*(x-64)+sn*(y-64)+shift[0]),float(64-sn*(x-64)+cs*(y-64)+shift[1])) for x,y in pts] for pts in paths]
            mask=Image.new('L',(size*sup,size*sup));draw=ImageDraw.Draw(mask)
            for pts in paths:draw.line([(round(x*sup),round(y*sup)) for x,y in pts],fill=255,width=width*sup)
            mask=mask.resize((size,size),Image.Resampling.LANCZOS)
            fg=int(rng.integers(0,65));bg=int(rng.integers(195,256))
            if rng.random()<.5:fg,bg=bg,fg
            m=np.asarray(mask)/255
            texture=rng.normal(0,1,(size,size));a=np.uint8(np.clip(bg*(1-m)+fg*m+texture,0,255));hr=Image.fromarray(a).convert('RGB');lr=hr.resize((32,32),Image.Resampling.BICUBIC)
            key=f'{seed+offset+i:08d}';hr.save(out/split/'HR'/f'{key}.png');lr.save(out/split/'LR'/f'{key}x4.png');mask.save(out/split/'masks'/f'{key}.png')
            # Positive corridors use the generating mask; disconnected negatives only parallel/gap.
            positive=[[paths[0][0],paths[0][-1]]] if family!='loop' else [[paths[0][0],paths[0][2]]]
            negative=[[paths[0][0],paths[1][-1]]] if family in ('parallel','gap') else []
            graph=dict(paths=paths,positive=positive,negative=negative,foreground=fg,background=bg,width=width,gap=gap,family=family,seed=seed+offset+i,difficulty='UNCLASSIFIED',ambiguity_audit='not performed; excluded from difficulty claims')
            graph.update(angle=angle,phase=phase.tolist(),texture_sigma=1,polarity='dark' if fg<bg else 'light',nodes=[list(pt) for path in paths for pt in path],edges=[[list(a),list(b)] for path in paths for a,b in zip(path,path[1:])],primary_valid=True)
            if family=='gap':
                # Audit matched disconnected/connected variants under identical photometry and sampling.
                alt=Image.new('L',(size*sup,size*sup));ad=ImageDraw.Draw(alt)
                ad.line([(round(x*sup),round(y*sup)) for x,y in [paths[0][0],paths[1][-1]]],fill=255,width=width*sup)
                am=np.asarray(alt.resize((size,size),Image.Resampling.LANCZOS))/255
                ah=Image.fromarray(np.uint8(np.clip(bg*(1-am)+fg*am+texture,0,255))).convert('RGB')
                al=np.asarray(ah.resize((32,32),Image.Resampling.BICUBIC),dtype=float)/255
                rms=float(np.sqrt(np.mean((al-np.asarray(lr,dtype=float)/255)**2)))
                graph.update(matched_variant_lr_rms=rms,ambiguity_threshold=1/255,difficulty='ambiguous' if rms<1/255 else 'medium' if rms<3/255 else 'easy',primary_valid=rms>=1/255,ambiguity_audit='gap vs fully connected same stroke; RMS in [0,1]')
            if graph['primary_valid']:
                # GT-only self-consistency audit before any SR output is examined.
                from ggsr.metrics.structure_quality import connectivity
                audit=connectivity(np.asarray(hr)/255,np.asarray(mask),graph)
                if audit['positive_hits']!=audit['positive_count'] or audit['negative_hits']:
                    graph.update(primary_valid=False,exclusion_reason='gt_raster_anchor_inconsistent')
            (out/split/'graphs'/f'{key}.json').write_text(json.dumps(graph))
            rows.append(dict(id=key,split=split,family=family,width=width,gap=gap,seed=seed+offset+i,hr=f'{split}/HR/{key}.png',lr=f'{split}/LR/{key}x4.png',graph=f'{split}/graphs/{key}.json'))
    with (out/'manifest.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',required=True);a.add_argument('--count',type=int,default=200);a.add_argument('--seed',type=int,default=2026);a.add_argument('--split',default='all');v=a.parse_args();generate(v.out,v.count,v.seed)
