import json
from pathlib import Path
import numpy as np
from PIL import Image
from ggsr.metrics.structure_quality import connectivity
rows=[]
for f in sorted(Path('data/ThinTopo-SR/test/graphs').glob('*.json')):
    g=json.loads(f.read_text());root=f.parent.parent;a=np.array(Image.open(root/'HR'/f'{f.stem}.png'))/255;mask=np.array(Image.open(root/'masks'/f'{f.stem}.png'));r=connectivity(a,mask,g)
    rows.append(dict(id=f.stem,family=g['family'],difficulty=g['difficulty'],primary_valid=g.get('primary_valid',True),**r))
result=dict(images=len(rows),excluded_ambiguous=sum(r.get('excluded_ambiguous',0) for r in rows),excluded_raster=sum(r.get('excluded_raster',0) for r in rows),gt_positive_hits=sum(r['positive_hits'] for r in rows),gt_positive_count=sum(r['positive_count'] for r in rows),gt_false_connections=sum(r['negative_hits'] for r in rows),gt_negative_count=sum(r['negative_count'] for r in rows),rows=rows)
Path('reports/thintopo_gt_audit.json').write_text(json.dumps(result,indent=2));print({k:v for k,v in result.items() if k!='rows'})
