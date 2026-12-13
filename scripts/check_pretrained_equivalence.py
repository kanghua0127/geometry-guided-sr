import argparse,json
from pathlib import Path
import torch
from ggsr.engine.common import load_config,build
from ggsr.utils.seed import seed_all

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/base_x4.yaml');a=p.parse_args();c=load_config(a.config);seed_all(c['seed']);c['kind']='direction';m=build(c).cuda().eval();rows=[]
    with torch.no_grad():
        for shape in [(1,3,48,48),(1,3,53,61),(2,3,64,64)]:
            x=torch.rand(shape,device='cuda');ref=m.swinir(x);m.enabled=False;disabled=m(x);m.enabled=True;zero=m(x)
            d=float((ref-zero).abs().max());assert d<=1e-6;assert torch.equal(ref,disabled)
            assert zero.shape==(shape[0],3,shape[2]*4,shape[3]*4)
            rows.append(dict(shape=shape,max_abs=d,disabled_exact=True))
    Path('reports/identity.json').write_text(json.dumps(rows,indent=2));print(rows)
if __name__=='__main__':main()
