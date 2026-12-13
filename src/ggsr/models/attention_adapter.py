import torch
from torch import nn
from ggsr.geometry.relation_bias import windows,unwindow,relations

class AttentionAdapter(nn.Module):
    def __init__(self,channels,heads=4,window=8,direction=True):
        super().__init__();assert channels%heads==0
        self.heads=heads;self.window=window;self.direction=direction;self.geometry_enabled=True
        self.norm=nn.LayerNorm(channels);self.qkv=nn.Linear(channels,channels*3)
        self.out_proj=nn.Linear(channels,channels)
        self.geo_mlp=nn.Sequential(nn.Linear(7,32),nn.GELU(),nn.Linear(32,heads))
        self.strength=nn.Parameter(torch.ones(heads))
        self.pos=nn.Parameter(torch.zeros((2*window-1)**2,heads))
        y,x=torch.meshgrid(torch.arange(window),torch.arange(window),indexing='ij')
        p=torch.stack([y,x]).flatten(1);d=p[:,:,None]-p[:,None,:]+window-1
        self.register_buffer('pos_idx',d[0]*(2*window-1)+d[1])
        nn.init.zeros_(self.out_proj.weight);nn.init.zeros_(self.out_proj.bias)
        self.last_stats={}
    def forward(self,f,g=None):
        b,c,h,k=f.shape;w=self.window;x=windows(f,w);n=w*w
        q,kk,v=self.qkv(self.norm(x)).reshape(-1,n,3,self.heads,c//self.heads).permute(2,0,3,1,4).unbind(0)
        logits=(q@kk.transpose(-1,-2))*(c//self.heads)**-.5
        logits=logits+self.pos[self.pos_idx].permute(2,0,1)[None]
        bias=None
        if self.direction and self.geometry_enabled and g is not None:
            r,conf=relations(windows(g['tangent'],w),windows(g['confidence'],w),w)
            bias=(self.geo_mlp(r)*conf[...,None]).permute(0,3,1,2)*self.strength[None,:,None,None]
            logits=logits+bias.clamp(-2,2)
        attn=logits.float().softmax(-1).to(v.dtype)
        delta=unwindow(self.out_proj((attn@v).transpose(1,2).reshape(-1,n,c)),b,h,k,w)
        self.last_stats={'bias_mean_abs':0. if bias is None else float(bias.detach().abs().mean()),'output_ratio':float(delta.detach().norm()/f.detach().norm().clamp_min(1e-8)),'row_error':float((attn.detach().sum(-1)-1).abs().max())}
        return f+delta

class FusionAdapter(nn.Module):
    def __init__(self,c):
        super().__init__();self.fuse=nn.Sequential(nn.Conv2d(c+4,c,1),nn.GELU(),nn.Conv2d(c,c,1))
        nn.init.zeros_(self.fuse[-1].weight);nn.init.zeros_(self.fuse[-1].bias)
    def forward(self,f,g):
        return f+self.fuse(torch.cat([f,g['edge'],g['orientation_cos2'],g['orientation_sin2'],g['confidence']],1))
