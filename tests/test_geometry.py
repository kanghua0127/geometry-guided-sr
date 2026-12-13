import torch
import pytest
from ggsr.geometry.sobel_orientation import SobelOrientation
from ggsr.geometry.relation_bias import windows,relations
@pytest.mark.parametrize('axis',[2,3])
def test_edge_tangent(axis):
    x=torch.zeros(1,3,32,32)
    if axis==3:x[:,:,:,16:]=1
    else:x[:,:,16:,:]=1
    g=SobelOrientation()(x);t=g['tangent'][0,:,15,15].abs()
    assert t[1 if axis==3 else 0]>.99
    assert g['confidence'][0,0,15,15]>.8

def test_blank():
    g=SobelOrientation()(torch.ones(2,3,16,16))
    assert all(torch.isfinite(v).all() for v in g.values())
    assert g['confidence'].max()<1e-5

def test_diagonal():
    x=torch.zeros(1,3,32,32)
    for i in range(32):x[:,:,i,i:]=1
    g=SobelOrientation()(x);t=g['tangent'][0,:,16,16].abs()
    assert torch.allclose(t,torch.ones(2)*2**-.5,atol=.1)

def test_relations():
    t=torch.zeros(1,64,2);t[:,:,1]=1;m=torch.ones(1,64,1);r,c=relations(t,m)
    assert r.shape==(1,64,64,7);assert r[0,0,8,1]>.99;assert r[0,0,1,1]<.01
    assert r[0,0,0,1]==r[0,0,0,2]==0
    assert torch.equal(relations(-t,m)[0],r)
