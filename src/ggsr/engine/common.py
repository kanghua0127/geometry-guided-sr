import json,hashlib,subprocess,platform
from pathlib import Path
import torch,yaml
from ggsr.models.swinir_wrapper import backbone,GeometryGuidedSwinIR
from ggsr.utils.seed import seed_all

def load_config(path):return yaml.safe_load(Path(path).read_text())
def build(c):
    seed_all(c['seed']);tiny=c.get('smoke',False)
    if tiny and not c.get('allow_random_smoke',False):raise ValueError('Explicit allow_random_smoke required')
    return GeometryGuidedSwinIR(backbone(None if tiny else c['checkpoint'],tiny),c['kind'],c.get('shuffle',False))
def provenance(c,out):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'config.yaml').write_text(yaml.safe_dump(c))
    def git(path):
        return subprocess.run(['git','-c',f'safe.directory={Path(path).resolve()}','-C',str(path),'rev-parse','HEAD'],capture_output=True,text=True).stdout.strip() or 'UNCOMMITTED'
    files={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('src').rglob('*.py')}
    meta=dict(config=c,source_commit=git('.'),upstream_commit=git('third_party/SwinIR'),source_sha256=files,torch=torch.__version__,python=platform.python_version(),device=torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu',checkpoint_sha256=hashlib.sha256(Path(c['checkpoint']).read_bytes()).hexdigest() if not c.get('smoke') else None)
    (out/'provenance.json').write_text(json.dumps(meta,indent=2))
