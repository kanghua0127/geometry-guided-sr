import json,hashlib
from pathlib import Path
import torch
from ggsr.engine.common import load_config
from ggsr.models.swinir_wrapper import backbone
reference=backbone('checkpoints/pretrained/001_classicalSR_DIV2K_s48w8_SwinIR-M_x4.pth').state_dict();rows=[];configs=[load_config(f'configs/pilot_e{i}.yaml') for i in range(1,6)]
for key in ['seed','checkpoint','batch','patch','stage1_steps','stage2_steps','adapter_lr','head_lr','data']:
    assert all(c[key]==configs[0][key] for c in configs),key
for i in range(1,6):
    ck=torch.load(f'runs/pilot/E{i}/stage2/last.pth',map_location='cpu',weights_only=False);assert ck['step']==100 and ck['stage']==2
    feature_names=[k for k in reference if not k.startswith(('conv_before_upsample.','upsample.','conv_last.'))]
    assert all(torch.equal(reference[k],ck['model']['swinir.'+k]) for k in feature_names),f'E{i} frozen backbone changed'
    counts=[]
    for stage in [1,2]:
        lines=[json.loads(x) for x in Path(f'runs/pilot/E{i}/stage{stage}/train.jsonl').read_text().splitlines()];assert len(lines)==100 and [r['step'] for r in lines]==list(range(1,101));counts.append(len(lines))
    rows.append(dict(experiment=f'E{i}',optimizer_steps=sum(counts),frozen_tensors_unchanged=len(feature_names),same_config_protocol=True,checkpoint_sha256=hashlib.sha256(Path(f'runs/pilot/E{i}/stage2/last.pth').read_bytes()).hexdigest()))
Path('reports/protocol_audit.json').write_text(json.dumps(rows,indent=2));print(rows)
