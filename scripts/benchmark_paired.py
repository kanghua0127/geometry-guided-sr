"""Interleave arms to reduce clock/order drift; same fixed LR and eval padding."""
import json,time
from pathlib import Path
import numpy as np,torch
from ggsr.engine.common import load_config,build
from ggsr.engine.evaluate import official_forward
rng=np.random.default_rng(2026);models={};times={i:[] for i in [0,3,4]}
for i in times:
    m=build(load_config(f'configs/pilot_e{i}.yaml')).cuda().eval()
    if i:m.load_state_dict(torch.load(f'runs/pilot/E{i}/stage2/last.pth',map_location='cpu',weights_only=False)['model'])
    models[i]=m
x=torch.rand(1,3,64,64,device='cuda')
with torch.no_grad():
    for _ in range(20):
        for i in times:official_forward(models[i],x)
    for _ in range(100):
        for i in rng.permutation(list(times)):
            torch.cuda.synchronize();start=time.perf_counter();official_forward(models[i],x);torch.cuda.synchronize();times[i].append((time.perf_counter()-start)*1000)
for i,v in times.items():
    result=dict(protocol='random-order interleaved E0/E3/E4',size=64,iterations=100,warmup=20,full_p50_ms=float(np.median(v)),full_p95_ms=float(np.percentile(v,95)))
    Path(f'runs/pilot/E{i}/benchmark64_paired.json').write_text(json.dumps(result,indent=2));print(i,result)
