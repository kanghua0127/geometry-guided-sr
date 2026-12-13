import argparse,csv,json,time
from pathlib import Path
import torch,numpy as np
from PIL import Image
from ggsr.data.paired_sr import PairedSR
from ggsr.metrics.image_quality import quality,uint8
from ggsr.metrics.structure_quality import edge_f1,connectivity,orientation_mae
from .common import load_config,build,provenance

def official_forward(model,lr):
    h,w=lr.shape[-2:];hp=(h//8+1)*8-h;wp=(w//8+1)*8-w
    lr=torch.cat([lr,lr.flip(2)],2)[:,:,:h+hp,:]
    lr=torch.cat([lr,lr.flip(3)],3)[:,:,:,:w+wp]
    return model(lr)[:,:,:h*4,:w*4]

def evaluate(model,c,out,dataset='valid'):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);model.eval();device=next(model.parameters()).device
    ds=PairedSR(c['data'][dataset]['hr'],c['data'][dataset]['lr']);rows=[]
    with torch.no_grad():
        for item in ds:
            lr=item['lr'][None].to(device)
            if device.type=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
            start=time.perf_counter();sr=official_forward(model,lr)[0]
            if device.type=='cuda':torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            row={'id':item['id'],**quality(sr,item['hr']),'full_latency_ms_single':elapsed}
            a,b=uint8(sr)/255,uint8(item['hr'])/255;row['edge_f1']=edge_f1(a.mean(-1),b.mean(-1)); row['orientation_mae']=orientation_mae(a,b)
            graph=Path(c['data'][dataset]['hr']).parent/'graphs'/f"{item['id']}.json"
            if graph.exists():
                mask=np.array(Image.open(graph.parent.parent/'masks'/f"{item['id']}.png"));row.update(connectivity(a,mask,json.loads(graph.read_text())))
            Image.fromarray(uint8(sr)).save(out/f"{item['id']}_sr.png");rows.append(row)
    keys=list(dict.fromkeys(k for r in rows for k in r))
    with (out/'per_image.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=keys);w.writeheader();w.writerows(rows)
    result={k:float(np.mean([r[k] for r in rows if k in r and r[k] is not None])) for k in keys if k!='id'};result['images']=len(rows)
    if 'positive_count' in keys:
        for name,hits,total in [('connectivity_recall','positive_hits','positive_count'),('false_connection_rate','negative_hits','negative_count')]:
            n=sum(r.get(total,0) for r in rows);result[name]=sum(r.get(hits,0) for r in rows)/n if n else None
    (out/'metrics.json').write_text(json.dumps(result,indent=2));return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--checkpoint');p.add_argument('--dataset',default='valid');p.add_argument('--out',required=True);a=p.parse_args();c=load_config(a.config)
    model=build(c).to('cuda' if torch.cuda.is_available() else 'cpu')
    if a.checkpoint:model.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=False)['model'],strict=True)
    provenance(c,a.out);print(evaluate(model,c,a.out,a.dataset))
if __name__=='__main__':main()
