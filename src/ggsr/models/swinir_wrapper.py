from pathlib import Path
import sys
import torch
from torch import nn
from ggsr.geometry.sobel_orientation import SobelOrientation
from .attention_adapter import AttentionAdapter,FusionAdapter
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'third_party/SwinIR'))

def backbone(checkpoint=None,tiny=False):
    from models.network_swinir import SwinIR
    m=SwinIR(upscale=4,in_chans=3,img_size=48,window_size=8,img_range=1.,depths=[1] if tiny else [6]*6,embed_dim=12 if tiny else 180,num_heads=[3] if tiny else [6]*6,mlp_ratio=2,upsampler='pixelshuffle',resi_connection='1conv')
    if checkpoint:
        obj=torch.load(checkpoint,map_location='cpu',weights_only=True)
        key='params_ema' if 'params_ema' in obj else 'params' if 'params' in obj else None
        m.load_state_dict(obj[key] if key else obj,strict=True)
    elif not tiny:raise ValueError('Official pretrained checkpoint required; random full backbone forbidden')
    return m

class GeometryGuidedSwinIR(nn.Module):
    def __init__(self,swinir,kind='none',shuffle=False):
        super().__init__();self.swinir=swinir;self.kind=kind;self.shuffle=shuffle;self.enabled=kind!='none';self.geometry=SobelOrientation()
        c=swinir.embed_dim
        self.adapter=FusionAdapter(c) if kind=='fusion' else AttentionAdapter(c,heads=4 if c%4==0 else 3,direction=kind=='direction') if kind in ('direction','vanilla') else nn.Identity()
    def forward(self,x):
        if not self.enabled:return self.swinir(x)
        s=self.swinir;h,w=x.shape[2:];x=s.check_image_size(x)
        g=None
        if self.kind in ('fusion','direction'):
            g=self.geometry(x)
            if self.shuffle:
                # Fixed spatial permutation, same across runs; jointly permute orientation/confidence.
                gen=torch.Generator(device=x.device).manual_seed(731)
                perm=torch.randperm(x.shape[-2]*x.shape[-1],generator=gen,device=x.device)
                g={k:(v.flatten(2)[:,:,perm].reshape_as(v) if k!='edge' else v) for k,v in g.items()}
        s.mean=s.mean.type_as(x);x=(x-s.mean)*s.img_range
        x=s.conv_first(x);x=s.conv_after_body(s.forward_features(x))+x
        x=self.adapter(x,g);x=s.conv_last(s.upsample(s.conv_before_upsample(x)))
        return (x/s.img_range+s.mean)[:,:,:h*s.upscale,:w*s.upscale]
    def set_stage(self,stage,experiment):
        self.swinir.requires_grad_(False);self.adapter.requires_grad_(True)
        if stage>=2 or experiment=='E1':
            for name in ('conv_before_upsample','upsample','conv_last'):getattr(self.swinir,name).requires_grad_(True)
        return [p for p in self.parameters() if p.requires_grad]
