import sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'third_party/SwinIR'))
from utils import util_calculate_psnr_ssim as official

def uint8(x):return (x.detach().clamp(0,1).cpu().numpy().transpose(1,2,0)*255).round().astype(np.uint8)
def quality(sr,hr):
    a,b=uint8(sr),uint8(hr)
    # Official routines expect BGR; preserve RGB PSNR equivalence and correct Y conversion.
    a,b=a[:,:,::-1],b[:,:,::-1]
    return {f'{color}_{metric}':fn(a,b,crop_border=4,test_y_channel=color=='y') for color in ('rgb','y') for metric,fn in [('psnr',official.calculate_psnr),('ssim',official.calculate_ssim)]}
