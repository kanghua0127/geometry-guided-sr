import argparse,json,time
from pathlib import Path
import numpy as np,torch
from ggsr.engine.common import load_config,build
from ggsr.engine.evaluate import official_forward
p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--checkpoint');p.add_argument('--size',type=int,default=64);p.add_argument('--warmup',type=int,default=20);p.add_argument('--iterations',type=int,default=100);p.add_argument('--out',required=True);a=p.parse_args();c=load_config(a.config);m=build(c).cuda().eval()
if a.checkpoint:m.load_state_dict(torch.load(a.checkpoint,map_location='cpu',weights_only=False)['model'])
x=torch.rand(1,3,a.size,a.size,device='cuda');times=[]
with torch.no_grad():
    for _ in range(a.warmup):official_forward(m,x)
    torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
    for _ in range(a.iterations):
        torch.cuda.synchronize();t=time.perf_counter();official_forward(m,x);torch.cuda.synchronize();times.append((time.perf_counter()-t)*1000)
    geometry=[]
    for _ in range(a.iterations):
        torch.cuda.synchronize();t=time.perf_counter();m.geometry(x);torch.cuda.synchronize();geometry.append((time.perf_counter()-t)*1000)
result=dict(lr_size=a.size,batch=1,warmup=a.warmup,iterations=a.iterations,full_p50_ms=float(np.median(times)),full_p95_ms=float(np.percentile(times,95)),geometry_p50_ms=float(np.median(geometry)),peak_cuda_bytes=torch.cuda.max_memory_allocated(),parameters=sum(p.numel() for p in m.parameters()),adapter_parameters=sum(p.numel() for p in m.adapter.parameters()),flops='NOT_MEASURED',device=torch.cuda.get_device_name(0))
Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text(json.dumps(result,indent=2));print(result)
