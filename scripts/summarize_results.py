import argparse,csv,json
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--runs',default='runs');p.add_argument('--out',default='reports/ablation.csv');a=p.parse_args();root=Path(a.runs)
rows=[]
for i in range(6):
    e=f'E{i}';c=json.loads(Path(f'configs/pilot_e{i}.yaml').read_text());metrics=root/'pilot'/e/'stage2/metrics.json' if i else root/'E0/set5/metrics.json'
    r=dict(experiment=e,protocol='natural_DIV2K20_pilot' if i else 'pretrained_Set5',seed=c['seed'],steps=200 if i else 0,status='COMPLETED_PILOT' if i and metrics.exists() else 'COMPLETED_BASELINE' if metrics.exists() else 'NOT_RUN',DIV2K_Y_PSNR='',Urban100_Y_PSNR='',Manga109_Y_PSNR='',Set5_Y_PSNR='',Edge_F1='',Orientation_MAE='',ThinTopo_ConnRecall='',ThinTopo_FalseConn='',full_latency_ms='',extra_params='',trainable_params='',active_trainable_params='',Architecture_Y_PSNR='',Architecture_Edge_F1='',Architecture_Orientation_MAE='',Architecture_images='',reason='Urban100/Manga109 unavailable; full 5000-step experiment not run')
    if metrics.exists():
        v=json.loads(metrics.read_text());r['DIV2K_Y_PSNR' if i else 'Set5_Y_PSNR']=v['y_psnr']
        if i:r['Edge_F1']=v.get('edge_f1','');r['Orientation_MAE']=v.get('orientation_mae','')
    for ds in ['set5','thintopo']:
        f=root/'pilot'/e/ds/'metrics.json'
        if f.exists():
            v=json.loads(f.read_text())
            if ds=='set5':r['Set5_Y_PSNR']=v['y_psnr']
            else:r['ThinTopo_ConnRecall']=v.get('connectivity_recall','');r['ThinTopo_FalseConn']=v.get('false_connection_rate','')
    f=root/'pilot'/e/'valid/metrics.json'
    if not i and f.exists():
        v=json.loads(f.read_text());r['DIV2K_Y_PSNR']=v['y_psnr'];r['Edge_F1']=v.get('edge_f1','');r['Orientation_MAE']=v.get('orientation_mae','')
    f=root/'pilot'/e/'benchmark64.json'
    if f.exists():
        v=json.loads(f.read_text());r['full_latency_ms']=v['full_p50_ms'];r['extra_params']=v['adapter_parameters']
    f=root/'pilot'/e/'benchmark64_paired.json'
    if f.exists():r['full_latency_ms']=json.loads(f.read_text())['full_p50_ms']
    f=root/'pilot'/e/'parameter_counts.json'
    if f.exists():r.update(json.loads(f.read_text()))
    f=root/'pilot'/e/'architecture/metrics.json'
    if f.exists():
        v=json.loads(f.read_text());r.update(Architecture_Y_PSNR=v['y_psnr'],Architecture_Edge_F1=v['edge_f1'],Architecture_Orientation_MAE=v['orientation_mae'],Architecture_images=v['images'])
    rows.append(r)
# Separate full-budget rows; absent is not a measured failure.
for i in range(1,6):
    r={**{k:'' for k in rows[0]},'experiment':f'E{i}','protocol':'full_config_budget','seed':2026,'status':'NOT_RUN','reason':'Full-data/full-budget experiment remains pending; only pilot executed'}
    f=root/f'E{i}'/'stage2/metrics.json'
    if f.exists():
        c=json.loads(next(Path('configs').glob(f'e{i}_*.yaml')).read_text());v=json.loads(f.read_text())
        r.update(status='COMPLETED_FULL_CONFIG',steps=c['stage1_steps']+c['stage2_steps'],seed=c['seed'],DIV2K_Y_PSNR=v['y_psnr'],Edge_F1=v.get('edge_f1',''),Orientation_MAE=v.get('orientation_mae',''),reason='Additional test datasets/efficiency only reported if separately measured')
    rows.append(r)
Path(a.out).parent.mkdir(parents=True,exist_ok=True)
with open(a.out,'w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
print(a.out)
