"""Execute untouched official CLI under the same deterministic FP32 backend settings."""
import runpy,sys
from pathlib import Path
sys.path.insert(0,str(Path("third_party/SwinIR").resolve()))
from ggsr.utils.seed import seed_all
seed_all(2026)
runpy.run_path('third_party/SwinIR/main_test_swinir.py',run_name='__main__')
