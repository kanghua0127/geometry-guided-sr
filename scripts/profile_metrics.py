import time,faulthandler,json
import numpy as np
from PIL import Image
from ggsr.metrics.structure_quality import edge_f1,orientation_mae
faulthandler.dump_traceback_later(20,repeat=True)
a=np.array(Image.open('runs/pilot/E4/stage1/valid/0803_sr.png'))/255;b=np.array(Image.open('data/DIV2K/DIV2K_valid_HR/0803.png'))/255
for name,fn in [('edge',lambda:edge_f1(a.mean(-1),b.mean(-1))),('orientation',lambda:orientation_mae(a,b))]:
    start=time.perf_counter();print(name,'start',flush=True);v=fn();print(name,time.perf_counter()-start,v,flush=True)
