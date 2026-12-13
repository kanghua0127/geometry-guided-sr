import torch
from ggsr.geometry.sobel_orientation import SobelOrientation
from ggsr.geometry.relation_bias import windows,relations
from ggsr.models.attention_adapter import AttentionAdapter

def test_48_patch_local_shape_and_shuffle():
    torch.manual_seed(2026);m=AttentionAdapter(12,heads=3);x=torch.randn(2,12,48,48);g=SobelOrientation()(torch.rand(2,3,48,48))
    assert m(x,g).shape==x.shape
    r,c=relations(windows(g['tangent']),windows(g['confidence']))
    assert r.shape==(72,64,64,7)
    bias=m.geo_mlp(r)*c[...,None]
    t=g['tangent'].flatten(2).flip(2).reshape_as(g['tangent']);rr,cc=relations(windows(t),windows(g['confidence']))
    assert not torch.allclose(bias,m.geo_mlp(rr)*cc[...,None])

def test_rotation_and_line_center():
    x=torch.ones(1,3,32,32);x[:,:,:,15:17]=0
    extractor=SobelOrientation();a=extractor(x);b=extractor(x.rot90(1,(2,3)))
    assert a['confidence'][0,0,16,15]>.5
    assert a['tangent'][0,1,16,15].abs()>.99
    assert b['tangent'][0,0,16,15].abs()>.99
    assert torch.allclose(a['confidence'].rot90(1,(2,3)),b['confidence'],atol=1e-5)
