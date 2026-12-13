import json
from pathlib import Path
import torch
from ggsr.models.swinir_wrapper import backbone,GeometryGuidedSwinIR
from ggsr.data.paired_sr import PairedSR
from ggsr.utils.seed import seed_all
seed_all(2026);torch.set_num_threads(4)
m=GeometryGuidedSwinIR(backbone(tiny=True),'direction').cuda().eval();m.set_stage(2,'E4');opt=torch.optim.Adam(m.parameters(),lr=.001)
ds=PairedSR('data/ThinTopo-SR/train/HR','data/ThinTopo-SR/train/LR',16,False)
batch=[ds[i] for i in range(4)];x=torch.stack([r['lr'] for r in batch]).cuda();y=torch.stack([r['hr'] for r in batch]).cuda();losses=[]
for i in range(80):
    opt.zero_grad();loss=(m(x)-y).abs().mean();loss.backward();opt.step();losses.append(float(loss.detach()))
assert losses[-1]<losses[0]*.7,(losses[0],losses[-1])
Path('reports/overfit_smoke.json').write_text(json.dumps(dict(protocol='RANDOM tiny SwinIR; synthetic engineering only',patches=4,steps=80,first_l1=losses[0],last_l1=losses[-1],losses=losses),indent=2));print(losses[0],losses[-1])
