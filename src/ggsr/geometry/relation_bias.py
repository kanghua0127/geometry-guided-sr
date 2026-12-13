import torch

def windows(x,w=8):
    b,c,h,k=x.shape
    assert h%w==k%w==0
    return x.reshape(b,c,h//w,w,k//w,w).permute(0,2,4,3,5,1).reshape(-1,w*w,c)

def unwindow(x,b,h,k,w=8):
    c=x.shape[-1]
    return x.reshape(b,h//w,k//w,w,w,c).permute(0,5,1,3,2,4).reshape(b,c,h,k)

def relations(t,m,w=8):
    """[windows,N,2], [windows,N,1] -> [windows,N,N,7]."""
    y,x=torch.meshgrid(torch.arange(w,device=t.device),torch.arange(w,device=t.device),indexing='ij')
    p=torch.stack([x,y],-1).reshape(-1,2).float()
    d=p[None,:,:]-p[:,None,:];dist=d.norm(dim=-1)
    u=d/dist.clamp_min(1e-8)[...,None]
    ti,tj=t[:,:,None,:],t[:,None,:,:]
    ori=(ti*tj).sum(-1).square()
    align=((ti*u).sum(-1).square()+(tj*u).sum(-1).square())/2
    cross=lambda z:(d[...,0]*z[...,1]-d[...,1]*z[...,0]).abs()
    perp=(cross(ti)+cross(tj))/(2*w)
    conf=m.squeeze(-1)[:,:,None]*m.squeeze(-1)[:,None,:]
    static=torch.cat([d/w,dist[...,None]/w],-1)[None].expand(t.shape[0],-1,-1,-1)
    return torch.cat([ori[...,None],align[...,None],perp[...,None],static,conf[...,None]],-1),conf
