import json
from pathlib import Path
from ggsr.engine.common import load_config,build
for i in range(6):
    c=load_config(f'configs/pilot_e{i}.yaml');m=build(c)
    if i:m.set_stage(2,f'E{i}')
    else:m.requires_grad_(False)
    counts=dict(trainable_params=sum(p.numel() for p in m.parameters() if p.requires_grad),extra_params=sum(p.numel() for p in m.adapter.parameters()),active_trainable_params=sum(p.numel() for n,p in m.named_parameters() if p.requires_grad and not (i==3 and ('geo_mlp' in n or 'strength' in n))))
    out=Path(f'runs/pilot/E{i}');out.mkdir(parents=True,exist_ok=True);(out/'parameter_counts.json').write_text(json.dumps(counts,indent=2));print(i,counts)
