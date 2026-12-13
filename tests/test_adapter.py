import torch
from ggsr.models.attention_adapter import AttentionAdapter
from ggsr.geometry.sobel_orientation import SobelOrientation

def test_identity_and_gradients():
    torch.manual_seed(0);m=AttentionAdapter(12,heads=3);x=torch.randn(2,12,16,16);g=SobelOrientation()(torch.rand(2,3,16,16));target=torch.randn_like(x);opt=torch.optim.Adam(m.parameters(),lr=.01)
    assert torch.equal(m(x,g),x)
    (m(x,g)-target).square().mean().backward();assert m.out_proj.weight.grad.abs().sum()>0
    opt.step();opt.zero_grad();(m(x,g)-target).square().mean().backward()
    assert sum(p.grad.abs().sum() for p in m.geo_mlp.parameters())>0
    assert m.last_stats['row_error']<1e-6
    assert all(torch.isfinite(p.grad).all() for p in m.parameters() if p.grad is not None)

def test_zero_bias_vanilla():
    a=AttentionAdapter(12,heads=3);b=AttentionAdapter(12,heads=3,direction=False);b.load_state_dict(a.state_dict());torch.nn.init.normal_(a.out_proj.weight);b.load_state_dict(a.state_dict())
    g=SobelOrientation()(torch.ones(1,3,16,16));x=torch.randn(1,12,16,16)
    assert torch.equal(a(x,g),b(x,None))
    g=SobelOrientation()(torch.rand(1,3,16,16));a.geometry_enabled=False
    assert torch.equal(a(x,g),b(x,None))
