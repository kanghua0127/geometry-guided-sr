"""CPU remote-only integration: interrupted 3+2 steps vs uninterrupted 5 steps."""
import json,subprocess,os
from pathlib import Path
import torch
c=json.loads(Path('configs/smoke_e4.yaml').read_text());env={**os.environ,'CUDA_VISIBLE_DEVICES':'','OMP_NUM_THREADS':'2','OPENBLAS_NUM_THREADS':'2'}
for name,steps,resume in [('continuous',5,None),('interrupted',3,None),('interrupted',5,'runs/resume_check/interrupted/stage1/last.pth')]:
    cc={**c,'output':f'runs/resume_check/{name}','stage1_steps':steps};f=Path('runs/resume_check')/f'{name}.yaml';f.parent.mkdir(parents=True,exist_ok=True);f.write_text(json.dumps(cc))
    cmd=[os.sys.executable,'-m','ggsr.engine.train','--config',str(f),'--stage','1']
    if resume:cmd+=['--resume',resume]
    subprocess.run(cmd,env=env,check=True,stdout=subprocess.DEVNULL)
a=torch.load('runs/resume_check/continuous/stage1/last.pth',map_location='cpu',weights_only=False);b=torch.load('runs/resume_check/interrupted/stage1/last.pth',map_location='cpu',weights_only=False)
diff=max(float((a['model'][k]-b['model'][k]).abs().max()) for k in a['model'] if a['model'][k].is_floating_point());assert diff==0,diff
Path('reports/resume_check.json').write_text(json.dumps(dict(device='remote CPU',continuous_steps=5,interrupted_steps=[3,2],max_weight_abs_diff=diff,restored=['model','optimizer','scheduler','scaler','Python RNG','NumPy RNG','Torch RNG']),indent=2));print(diff)
