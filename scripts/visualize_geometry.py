from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch,numpy as np
from PIL import Image,ImageDraw
from ggsr.geometry.sobel_orientation import SobelOrientation
from ggsr.geometry.relation_bias import windows,relations
im=Image.new('RGB',(64,64),'white');d=ImageDraw.Draw(im);d.line((16,8,16,56),fill='black',width=2);d.line((23,8,23,56),fill='black',width=2);d.line((32,8,56,32),fill='black',width=2)
x=torch.tensor(np.array(im).transpose(2,0,1).copy()).float()[None]/255;g=SobelOrientation()(x)
fig,axes=plt.subplots(1,4,figsize=(14,4));axes[0].imshow(im);axes[0].set_title('LR only');axes[1].imshow(g['edge'][0,0],cmap='magma');axes[1].set_title('Sobel edge')
yy,xx=np.mgrid[0:64:4,0:64:4];t=g['tangent'][0].numpy();m=g['confidence'][0,0].numpy();axes[2].imshow(im);axes[2].quiver(xx,yy,t[0,::4,::4]*m[::4,::4],-t[1,::4,::4]*m[::4,::4]);axes[2].set_title('Unsigned tangent');axes[3].imshow(m,vmin=0,vmax=1);axes[3].set_title('Confidence')
for a in axes:a.axis('off')
Path('reports/figures').mkdir(exist_ok=True);fig.tight_layout();fig.savefig('reports/figures/geometry.png',dpi=150)
r,c=relations(windows(g['tangent']),windows(g['confidence']));plt.figure();plt.imshow(r[10,:,:,1]);plt.colorbar();plt.title('One 8x8 window alignment');plt.savefig('reports/figures/alignment.png');plt.close('all')
