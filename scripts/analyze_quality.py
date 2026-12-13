import csv,json
from pathlib import Path
import numpy as np

def per(i):
    p=Path('runs/pilot/E0/valid/per_image.csv') if i==0 else Path(f'runs/pilot/E{i}/stage2/valid/per_image.csv')
    return {r['id']:r for r in csv.DictReader(p.open())}
rows=[];a=per(4);rng=np.random.default_rng(2026)
for i in [0,1,2,3,5]:
    b=per(i);ids=sorted(a);assert ids==sorted(b)
    for metric in ['y_psnr','edge_f1','orientation_mae']:
        d=np.array([float(a[k][metric])-float(b[k][metric]) for k in ids]);samples=rng.integers(0,len(d),(10000,len(d)));lo,hi=np.percentile(d[samples].mean(1),[2.5,97.5])
        rows.append(dict(comparison=f'E4-E{i}',metric=metric,mean_delta=float(d.mean()),image_bootstrap_low=float(lo),image_bootstrap_high=float(hi),images=len(ids),seeds=1))
with open('reports/quality_paired_bootstrap.csv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
