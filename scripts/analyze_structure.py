import csv,json
from pathlib import Path
import numpy as np
from scipy.stats import beta
rows=[]
for i in range(6):
    f=Path(f'runs/pilot/E{i}/thintopo/per_image.csv')
    if not f.exists():continue
    data=list(csv.DictReader(f.open()));rng=np.random.default_rng(2026)
    for family in ['all','Y','loop','gap']:
        subset=[r for r in data if family=='all' or json.loads(Path(f"data/ThinTopo-SR/test/graphs/{r['id']}.json").read_text())['family']==family]
        for metric,hits,total in [('connectivity_recall','positive_hits','positive_count'),('false_connection_rate','negative_hits','negative_count')]:
            h=np.array([float(r.get(hits,0)) for r in subset]);n=np.array([float(r.get(total,0)) for r in subset]);values=[]
            if n.sum():
                value=float(h.sum()/n.sum())
                for _ in range(1000):
                    ids=rng.integers(0,len(subset),len(subset));d=n[ids].sum()
                    if d:values.append(h[ids].sum()/d)
                low,high=np.percentile(values,[2.5,97.5])
            else:value=low=high=None
            hits_total=int(h.sum());pairs_total=int(n.sum())
            exact_low=0. if hits_total==0 else float(beta.ppf(.025,hits_total,pairs_total-hits_total+1))
            exact_high=1. if hits_total==pairs_total else float(beta.ppf(.975,hits_total+1,pairs_total-hits_total))
            if not pairs_total:exact_low=exact_high=None
            rows.append(dict(pair_binomial_low=exact_low,pair_binomial_high=exact_high,experiment=f'E{i}',family=family,metric=metric,value=value,ci_low=low,ci_high=high,images=len(subset),anchor_pairs=int(n.sum())))
with open('reports/structure_stratified.csv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
