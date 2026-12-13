import torch
from torch import nn
from torch.nn import functional as F

class SobelOrientation(nn.Module):
    """LR RGB [0,1]; tangent (x,y), unsigned. Gaussian tensor sigma~1."""
    def __init__(self):
        super().__init__()
        k=torch.tensor([[-1.,0,1],[-2,0,2],[-1,0,1]])/8
        self.register_buffer('kernels',torch.stack([k,k.T])[:,None])
        g=torch.tensor([1.,4,6,4,1]);g=g[:,None]*g[None,:];g=g/g.sum()
        self.register_buffer('smooth',g[None,None].repeat(3,1,1,1))
    def forward(self,rgb):
        y=(rgb.float()*rgb.new_tensor([.299,.587,.114])[None,:,None,None]).sum(1,keepdim=True)
        gx,gy=F.conv2d(F.pad(y,(1,1,1,1),mode='replicate'),self.kernels.float()).chunk(2,1)
        j=F.conv2d(F.pad(torch.cat([gx*gx,gx*gy,gy*gy],1),(2,2,2,2),mode='replicate'),self.smooth.float(),groups=3)
        a,b,c=j.chunk(3,1)
        delta=((a-c)**2+4*b*b).clamp_min(0).sqrt()
        theta=.5*torch.atan2(2*b,a-c)+torch.pi/2
        edge=(gx*gx+gy*gy).clamp_min(0).sqrt()
        energy=(a+c).clamp_min(0).sqrt()
        confidence=(delta/(a+c+1e-8))*(energy/(energy+.02))
        return dict(edge=edge,tangent=torch.cat([theta.cos(),theta.sin()],1),confidence=confidence.clamp(0,1),orientation_cos2=(2*theta).cos(),orientation_sin2=(2*theta).sin())
