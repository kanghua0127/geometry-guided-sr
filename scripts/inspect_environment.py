import argparse,subprocess,json,platform,shutil,os
from pathlib import Path
import torch

def run(args):return subprocess.run(args,capture_output=True,text=True).stdout
p=argparse.ArgumentParser();p.add_argument('--out',default='reports/environment.md');a=p.parse_args()
meta=dict(host=platform.node(),python=platform.python_version(),torch=torch.__version__,cuda=torch.version.cuda,cpu_cores=os.cpu_count(),disk_free_bytes=shutil.disk_usage('.').free,gpu=run(['nvidia-smi']),git=run(['git','rev-parse','HEAD']),upstream=run(['git','-c','safe.directory='+str(Path('third_party/SwinIR').resolve()),'-C','third_party/SwinIR','rev-parse','HEAD']))
Path(a.out).parent.mkdir(parents=True,exist_ok=True);Path(a.out).write_text('# Environment\n\n```json\n'+json.dumps(meta,indent=2)+'\n```\n');Path('reports/pip_freeze.txt').write_text(run([os.sys.executable,'-m','pip','freeze']))
