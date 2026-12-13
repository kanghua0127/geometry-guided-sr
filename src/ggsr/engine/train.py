import argparse,json,random,time
from pathlib import Path
import numpy as np
import torch
from ggsr.data.paired_sr import PairedSR
from .common import load_config,build,provenance
from .evaluate import evaluate

def main():
    p=argparse.ArgumentParser();p.add_argument('--config',required=True);p.add_argument('--stage',type=int,choices=[1,2],required=True);p.add_argument('--resume');a=p.parse_args();c=load_config(a.config)
    if not c.get('smoke') and not Path('reports/P0_PASS.json').exists():raise RuntimeError('P0 gate missing; run pretrained equivalence + official baseline first')
    if a.stage==2 and not a.resume:raise ValueError('Stage 2 requires --resume stage 1 checkpoint')
    out=Path(c['output'])/f'stage{a.stage}';provenance(c,out)
    device='cuda' if torch.cuda.is_available() else 'cpu';model=build(c).to(device);model.set_stage(a.stage,c['experiment']);model.train();model.swinir.eval()
    head=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('swinir.')];adapter=[p for n,p in model.named_parameters() if p.requires_grad and n.startswith('adapter.')]
    groups=[]
    if adapter:groups.append(dict(params=adapter,lr=float(c['adapter_lr'])))
    if head:groups.append(dict(params=head,lr=float(c['head_lr'])))
    opt=torch.optim.AdamW(groups,weight_decay=0);sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    scaler=torch.cuda.amp.GradScaler(enabled=c.get('amp',False) and device=='cuda');step0=0
    if a.resume:
        ck=torch.load(a.resume,map_location='cpu',weights_only=False);model.load_state_dict(ck['model'],strict=True)
        if ck['stage']==a.stage:opt.load_state_dict(ck['optimizer']);sched.load_state_dict(ck['scheduler']);scaler.load_state_dict(ck['scaler']);step0=ck['step']
        random.setstate(ck['random']);np.random.set_state(ck['numpy']);torch.set_rng_state(ck['torch_rng']);torch.cuda.set_rng_state_all(ck['cuda_rng'])
    ds=PairedSR(c['data']['train']['hr'],c['data']['train']['lr'],c['patch']);logs=[]
    for step in range(step0,c[f'stage{a.stage}_steps']):
        # Seed step explicitly: common sampled patches across E1-E5, deterministic resume.
        sample_seed=c['seed']+a.stage*100000+step;random.seed(sample_seed);np.random.seed(sample_seed)
        batch=[ds[random.randrange(len(ds))] for _ in range(c['batch'])];lr=torch.stack([x['lr'] for x in batch]).to(device);hr=torch.stack([x['hr'] for x in batch]).to(device)
        opt.zero_grad(set_to_none=True);start=time.perf_counter()
        with torch.autocast(device_type=device,dtype=torch.float16,enabled=scaler.is_enabled()):pred=model(lr);loss=(pred-hr).abs().mean()
        if not torch.isfinite(loss):raise FloatingPointError('nonfinite loss')
        scaler.scale(loss).backward();scaler.unscale_(opt);norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.);scaler.step(opt);scaler.update();sched.step()
        row=dict(step=step+1,l1=float(loss.detach()),grad_norm=float(norm),seconds=time.perf_counter()-start,**getattr(model.adapter,'last_stats',{}));logs.append(row)
        with (out/'train.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
        if (step+1)%c.get('log_every',10)==0:print(c['experiment'],a.stage,row,flush=True)
        if (step+1)%c.get('save_every',500)==0 or step+1==c[f'stage{a.stage}_steps']:
            ck=dict(model=model.state_dict(),optimizer=opt.state_dict(),scheduler=sched.state_dict(),scaler=scaler.state_dict(),stage=a.stage,step=step+1,random=random.getstate(),numpy=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),config=c)
            tmp=out/'last.tmp';torch.save(ck,tmp);tmp.replace(out/'last.pth')
    model.eval();result=evaluate(model,c,out/'valid');(out/'metrics.json').write_text(json.dumps(result,indent=2));print(result,flush=True)
if __name__=='__main__':main()
