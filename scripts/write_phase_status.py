import json
from pathlib import Path
R=Path('reports')
def read(p):
    p=Path(p);return json.loads(p.read_text()) if p.exists() else {}
base=read('runs/E0/set5/metrics.json');e4=read('runs/pilot/E4/stage2/metrics.json');resume=read('reports/resume_check.json');over=read('reports/overfit_smoke.json')
text=f'''# 分阶段实际完成情况

## P0 — 官方复现与数据

1. 代码/文件：`models/swinir_wrapper.py`、`data/paired_sr.py`、`metrics/image_quality.py`、环境/manifest/官方运行/identity/验证脚本；官方 SwinIR 原样 pin 为 submodule。
2. 命令：`scripts/inspect_environment.py`、`scripts/download_div2k_subset.py`、`scripts/run_official.py ...`、`scripts/check_pretrained_equivalence.py --config configs/base_x4.yaml`、E0 `engine.evaluate --dataset set5`、`scripts/validate_baseline.py`。详细参数和失败尝试见 `executed_commands.md`、对应日志。
3. 结果/路径：三种输入 max_abs=0.0；五张输出与官方逐像素一致。Set5 Y PSNR={base.get('y_psnr')}、SSIM={base.get('y_ssim')}；`reports/P0_PASS.json`、`runs/E0/set5/`。真实 DIV2K20 train/6 valid pairs 已获取并有 manifest。
4. 未完成：DIV2K800/100 未全量获取/评估（本轮选择固定20/6 pilot），Urban100/Manga109 官方 Drive 下载 TLS 失败；不是对缺失数据填入估计值。

## P1 — LR 几何和局部关系

1. 代码/文件：`geometry/sobel_orientation.py`、`structure_tensor.py`、`relation_bias.py`，`tests/test_geometry.py`、`test_controls.py` 和方向可视化。
2. 命令：`pytest -q tests`、`scripts/visualize_geometry.py`。最终测试日志见 `reports/pytest.log`。
3. 结果/路径：空白/横/竖/对角、thin-line center、旋转、一条线沿切向 vs 跨平行线、无符号方向和 `[72,64,64,7]` 局部形状检查通过；可视化 `reports/figures/geometry.png`、`alignment.png`。
4. 未完成：没有把多方向 junction 强行解释为单一可靠方向；HAWP 仍为 P4。

## P2 — Adapter 和分阶段训练

1. 代码/文件：`models/attention_adapter.py`、`engine/train.py`、`evaluate.py`、`common.py`、E1–E5/pilot/smoke 配置和梯度、冻结、重载测试。
2. 命令：E4 `engine.train --stage 1`、`--stage 2 --resume .../stage1/last.pth`，末步恢复验证；synthetic `scripts/overfit_smoke.py` 和 `scripts/verify_resume.py`。
3. 结果/路径：自然 DIV2K 100+100 步闭环完成，Y PSNR={e4.get('y_psnr')}（6张固定验证）；`runs/pilot/E4/stage{{1,2}}/`。随机 tiny-SwinIR 4-patch overfit L1={over.get('first_l1')}→{over.get('last_l1')}，仅工程 smoke。真正3+2 vs5步恢复权重差={resume.get('max_weight_abs_diff')}（远端CPU）；optimizer/scheduler/scaler/RNG 恢复验证通过。
4. 未完成：可选 last-RSTB stage3、AMP一致性、tile/full 边界容差未验证。5000步长预算未运行，不能作收敛结论。

## P3 — E0–E5 和独立结构评估

1. 代码/文件：`scripts/run_pilot.sh`、`summarize_results.py`、`benchmark.py`、`benchmark_paired.py`、`generate_thintopo.py`、`structure_quality.py`、`analyze_structure.py`、GT审计和拼图脚本。
2. 命令：`bash scripts/run_pilot.sh`、`bash scripts/finalize_validation.sh`；逐臂100+100步并统一 Set5/ThinTopo 评估；64×64 所有臂、256×256 E0/E3/E4的完整前向测量（20warmup/100iter），E0/E3/E4另做64交错测量。
3. 结果/路径：真实数字和运行状态见 `reports/ablation.csv`；逐图CSV、checkpoint、配置、source SHA/环境元信息和SR位于 `runs/pilot/E*/`；分层/CI在 `reports/structure_stratified.csv`；结论、最不利样本和所有固定裁剪在 `reports/summary.md`、`reports/figures/`。
4. 未完成：完整800/100、Urban100/Manga109、多种子及大规模 ThinTopo。当前是预声明同预算的单种子 pilot；负结果按实测保留。未测LPIPS/FLOPs，不作物理拓扑或通用提升结论。

## P4 — 非阻塞扩展

HAWP NOT_RUN。没有假设API，没有替代真值。`reports/extractability.md` 保留明确状态。
'''
if Path('reports/architecture_ablation.csv').exists():
    text+='\n## 用户追加的结构场景验证\n\n固定0808/0812/0814/0820，LR视觉选图和ROI先固定，冻结原E0–E5 checkpoint，只追加全图及结构ROI评估。代码/命令：`prepare_architecture_subset.py`、`run_architecture.sh`、`report_architecture.py`；原始数值、逐图结果、完整选图依据见 `architecture_ablation.csv`、`architecture_roi_per_image.csv`、`architecture_selection.json`，并已合入主ablation.csv与summary.md。探索性4图，不能替代完整Urban100/多种子测试。\n'
(R/'phase_status.md').write_text(text)
