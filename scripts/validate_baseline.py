import json
from pathlib import Path
import numpy as np
from PIL import Image
from ggsr.metrics.image_quality import official
rows=[]
for sr in sorted(Path('runs/E0/set5').glob('*_sr.png')):
    key=sr.stem.removesuffix('_sr');a=np.array(Image.open(sr));b=np.array(Image.open(f'results/swinir_classical_sr_x4/{key}_SwinIR.png'));assert np.array_equal(a,b),key
    rows.append(dict(id=key,uint8_exact=True,max_abs=int(np.abs(a.astype(int)-b.astype(int)).max())))
assert len(rows)==5
identity=json.loads(Path('reports/identity.json').read_text());assert all(r['max_abs']<=1e-6 for r in identity)
result=dict(set5_outputs=rows,identity=identity,metrics=json.loads(Path('runs/E0/set5/metrics.json').read_text()))
Path('reports/P0_PASS.json').write_text(json.dumps(result,indent=2));print(json.dumps(result,indent=2))
