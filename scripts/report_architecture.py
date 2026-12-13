import json,csv
from pathlib import Path
import numpy as np,torch
from PIL import Image,ImageDraw,ImageChops
from ggsr.metrics.image_quality import quality
from ggsr.metrics.structure_quality import edge_f1,orientation_mae
selection=json.loads(Path('reports/architecture_selection.json').read_text());rows=[];roi_rows=[]
for i in range(6):
    root=Path(f'runs/pilot/E{i}/architecture');v=json.loads((root/'metrics.json').read_text());rr=[]
    for item in selection['images']:
        key=item['id'];x,y,w,h=item['roi_lr_xywh'];box=(x*4,y*4,(x+w)*4,(y+h)*4)
        sr=Image.open(root/f'{key}_sr.png').convert('RGB').crop(box);gt=Image.open(f'data/Architecture_valid/HR/{key}.png').convert('RGB').crop(box)
        a,b=np.array(sr)/255,np.array(gt)/255
        ts=lambda z:torch.from_numpy(z.transpose(2,0,1).copy()).float()
        q=quality(ts(a),ts(b));r=dict(experiment=f'E{i}',id=key,**q,edge_f1=edge_f1(a.mean(-1),b.mean(-1)),orientation_mae=orientation_mae(a,b));rr.append(r);roi_rows.append(r)
    rows.append(dict(experiment=f'E{i}',images=v['images'],full_y_psnr=v['y_psnr'],full_y_ssim=v['y_ssim'],full_edge_f1=v['edge_f1'],full_orientation_mae=v['orientation_mae'],roi_y_psnr=float(np.mean([r['y_psnr'] for r in rr])),roi_edge_f1=float(np.mean([r['edge_f1'] for r in rr])),roi_orientation_mae=float(np.mean([r['orientation_mae'] for r in rr])),status='FROZEN_CHECKPOINT_EXPLORATORY_EVAL'))
for name,data in [('architecture_ablation',rows),('architecture_roi_per_image',roi_rows)]:
    with open(f'reports/{name}.csv','w') as f:writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
# Native pixel crops; same box for LR, SR and GT. Every selected ID is shown.
for item in selection['images']:
    key=item['id'];x,y,w,h=item['roi_lr_xywh'];box=(x*4,y*4,(x+w)*4,(y+h)*4)
    gt=Image.open(f'data/Architecture_valid/HR/{key}.png').convert('RGB');lr=Image.open(f'data/Architecture_valid/LR/{key}x4.png').convert('RGB');panels=[('LR nearest',lr.resize(gt.size,Image.Resampling.NEAREST).crop(box)),('Bicubic',lr.resize(gt.size,Image.Resampling.BICUBIC).crop(box))]
    for i in [0,3,4,5]:panels.append((f'E{i}',Image.open(f'runs/pilot/E{i}/architecture/{key}_sr.png').convert('RGB').crop(box)))
    panels.append(('GT',gt.crop(box)));pw,ph=panels[0][1].size;canvas=Image.new('RGB',(pw*len(panels),ph+24),'white');d=ImageDraw.Draw(canvas)
    for col,(name,im) in enumerate(panels):canvas.paste(im,(col*pw,24));d.text((col*pw+4,4),name,fill='black')
    canvas.save(f'reports/figures/architecture_{key}_roi.png')
    for name,im in panels:
        if name in ['E0','E3','E4','E5']:ImageChops.difference(im,gt.crop(box)).point(lambda z:min(255,z*8)).save(f'reports/figures/architecture_{key}_{name}_error_x8.png')
text='''## 11. 用户追加：建筑/复杂人工结构验证

在首轮通用验证后追加，属于探索性检查。候选为官方 DIV2K valid 0801–0820 的 LR；选图和 ROI 都先看 LR 固定，再运行任何候选 SR；不更换原6图主结果、不重新训练或选checkpoint。选择记录见 `architecture_selection.json`，原始官方HR/LR和SHA见 `architecture_manifest.csv`。

固定4图：0808（岸边屋顶/建筑群）、0812（建筑立柱/立面）、0814（夜景高层重复窗格）、0820（铁路密集线缆/杆件）。前三张是建筑，最后一张是复杂人工线结构；不能把它们称为完整Urban100测试集。

| arm | full Y PSNR | full Edge F1 | full Ori MAE° | fixed ROI Y PSNR | fixed ROI Edge F1 |
|---|---:|---:|---:|---:|---:|
'''
for r in rows:text+=f"| {r['experiment']} | {r['full_y_psnr']:.6f} | {r['full_edge_f1']:.6f} | {r['full_orientation_mae']:.6f} | {r['roi_y_psnr']:.6f} | {r['roi_edge_f1']:.6f} |\n"
a=rows[4]
text+='\n'
for i in [0,3,5]:
    b=rows[i];text+=f"E4−E{i}：全图 Y PSNR {a['full_y_psnr']-b['full_y_psnr']:+.6f} dB，固定结构 ROI Y PSNR {a['roi_y_psnr']-b['roi_y_psnr']:+.6f} dB，ROI Edge F1 {a['roi_edge_f1']-b['roi_edge_f1']:+.6f}。\n\n"
text+='全图仍是主要附加指标，ROI只用于先固定的结构局部分析；4张探索性图和一个训练种子不足以作普遍/显著性结论。全部4图的原尺度裁剪、误差图、逐图指标都保留，不挑有利样本。\n'
Path('reports/architecture_results.md').write_text(text);print(text)
