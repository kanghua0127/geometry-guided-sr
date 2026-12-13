import argparse,json
from pathlib import Path
import numpy as np,torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ggsr.engine.common import load_config,build
from ggsr.data.paired_sr import PairedSR
from ggsr.geometry.relation_bias import windows,relations
from ggsr.engine.evaluate import official_forward
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--out',required=True);a=p.parse_args();c=load_config(a.config);m=build(c).cuda().eval();m.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=False)['model'])
ds=PairedSR(c['data']['set5']['hr'],c['data']['set5']['lr']);rows=[];out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
with torch.no_grad():
    for item in ds:
        x=item['lr'][None].cuda();m.shuffle=False;m.adapter.geometry_enabled=True;y=official_forward(m,x);stats=dict(m.adapter.last_stats)
        m.adapter.geometry_enabled=False;zero=official_forward(m,x);m.adapter.geometry_enabled=True;m.shuffle=True;shuf=official_forward(m,x)
        rows.append(dict(id=item['id'],geo_vs_zero_max=float((y-zero).abs().max()),geo_vs_shuffle_max=float((y-shuf).abs().max()),**stats))
    x=ds[0]['lr'][None].cuda();x=m.swinir.check_image_size(x);g=m.geometry(x);r,conf=relations(windows(g['tangent']),windows(g['confidence']));bias=(m.adapter.geo_mlp(r)*conf[...,None]);idx=int(conf.mean((1,2)).argmax())
    plt.figure();plt.imshow(bias[idx,:,:,0].cpu());plt.colorbar();plt.title('Trained E4 geometry bias, head 0');plt.savefig(out/'bias.png');plt.close()
(out/'diagnostics.json').write_text(json.dumps(rows,indent=2));print(rows)
