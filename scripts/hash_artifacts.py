import hashlib,json
from pathlib import Path

def record(p):return dict(path=str(p),bytes=p.stat().st_size,sha256=hashlib.sha256(p.read_bytes()).hexdigest())
files=[]
for root in ['data/DIV2K','data/ThinTopo-SR','data/Architecture_valid','checkpoints/pretrained']:
    files.extend(p for p in Path(root).rglob('*') if p.is_file())
files.extend(p for p in [Path('reports/architecture_selection.json'),Path('reports/architecture_manifest.csv'),Path('reports/architecture_lr_sources.json'),Path('reports/architecture_hr_sources.json')] if p.exists())
for root in ['runs/pilot','runs/E0']:
    files.extend(p for p in Path(root).rglob('*') if p.is_file() and p.suffix in ['.json','.yaml','.csv','.pth'])
Path('reports/artifact_hashes.json').write_text(json.dumps([record(p) for p in sorted(set(files))],indent=2));print(len(files),'hashed artifacts')
