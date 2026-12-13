import torch,numpy as np,json
from PIL import Image
from ggsr.models.swinir_wrapper import backbone,GeometryGuidedSwinIR
from ggsr.data.generate_thintopo import generate
from ggsr.data.paired_sr import PairedSR,pair_files
from ggsr.metrics.structure_quality import connectivity

def test_pairs_and_structure(tmp_path):
    generate(tmp_path,10);ds=PairedSR(tmp_path/'train/HR',tmp_path/'train/LR',16)
    s=ds[0];assert s['lr'].shape==(3,16,16);assert s['hr'].shape==(3,64,64)
    graph=next((tmp_path/'train/graphs').glob('*.json'));key=graph.stem;g=json.loads(graph.read_text());im=np.array(Image.open(tmp_path/'train/HR'/f'{key}.png'))/255;mask=np.array(Image.open(tmp_path/'train/masks'/f'{key}.png'))
    r=connectivity(im,mask,g);assert r['positive_hits']==r['positive_count'];assert r['negative_hits']==0
    (tmp_path/'train/LR'/f'{key}x4.png').unlink()
    import pytest
    with pytest.raises(ValueError):pair_files(tmp_path/'train/HR',tmp_path/'train/LR')

def test_frozen_training_reload(tmp_path):
    torch.manual_seed(1);m=GeometryGuidedSwinIR(backbone(tiny=True),'direction');m.set_stage(1,'E4');x=torch.rand(1,3,16,16);y=torch.rand(1,3,64,64)
    m.eval()
    with torch.no_grad():assert torch.equal(m(x),m.swinir(x))
    loss=(m(x)-y).abs().mean();loss.backward()
    assert all(p.grad is None for p in m.swinir.parameters());assert m.adapter.out_proj.weight.grad.abs().sum()>0
    path=tmp_path/'model.pth';torch.save(m.state_dict(),path);n=GeometryGuidedSwinIR(backbone(tiny=True),'direction');n.load_state_dict(torch.load(path,weights_only=True));n.eval()
    with torch.no_grad():assert torch.equal(m(x),n(x))
