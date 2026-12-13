import json,csv,hashlib
from pathlib import Path
selection=json.loads(Path('reports/architecture_selection.json').read_text());root=Path('data/Architecture_valid');rows=[]
for d in ['HR','LR']:(root/d).mkdir(parents=True,exist_ok=True)
for item in selection['images']:
    key=item['id'];hr=Path(f'data/Architecture_candidates/DIV2K_valid_HR/{key}.png');lr=Path(f'data/Architecture_candidates/DIV2K_valid_LR_bicubic/X4/{key}x4.png')
    for src,folder in [(hr,'HR'),(lr,'LR')]:
        assert src.exists(),src;dst=root/folder/src.name
        if not dst.exists():dst.symlink_to(src.resolve())
    rows.append(dict(id=key,hr=str(root/'HR'/hr.name),lr=str(root/'LR'/lr.name),selection_reason=item['reason'],hr_sha256=hashlib.sha256(hr.read_bytes()).hexdigest(),lr_sha256=hashlib.sha256(lr.read_bytes()).hexdigest()))
with open('reports/architecture_manifest.csv','w') as f:w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
for i in range(6):
    c=json.loads(Path(f'configs/pilot_e{i}.yaml').read_text());c['data']['architecture']={'hr':str(root/'HR'),'lr':str(root/'LR')};c['architecture_selection']='reports/architecture_selection.json';Path(f'configs/architecture_e{i}.yaml').write_text(json.dumps(c,indent=2))
print(len(rows),'official paired architecture validation images; checkpoints unchanged')
