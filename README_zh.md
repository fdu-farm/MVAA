# MVAA · 二尖瓣分割

[English](README.md) · [比赛论文](https://papers.miccai.org/miccai-2026-sat/MVAA_022.html) · [赛事主页](https://www.codabench.org/competitions/15662/) · [方法详解](METHODS_zh.md)

复旦大学 FARM 团队在 MICCAI 2026 二尖瓣解剖分析挑战赛中获**总榜第二、术中视频赛道第一**。

| 任务与模型 | 平均 Dice ↑ | 复现入口 |
| --- | ---: | --- |
| **Task 1 · 心脏 CT**<br>STU-Net + SegResNetDS | **0.8462** | [训练指南](Task1/README_zh.md) · [推理代码](Task1/inference/final_docker/) |
| **Task 3 · 术中视频**<br>SAM3 + LoRA | **0.8546** | [训练指南](Task3/README_zh.md) · [推理脚本](Task3/scripts/predict_final_ensemble.sh) |

成绩取自[隐藏测试集初榜](https://www.codabench.org/competitions/17301/)（提交编号 `871519`）。Task 2（三维经食管超声）仅提供[方法说明](METHODS_zh.md)。

## 快速开始

两个任务各有独立的 Conda 环境，展开下方任务即可查看安装命令。代码检查无需 GPU 或比赛数据。

```bash
git clone https://github.com/fdu-farm/MVAA.git
cd MVAA
```

<details>
<summary><strong>Task 1 · 心脏 CT</strong></summary>

Python 3.8 / PyTorch 2.1.0 / CUDA 12.1

```bash
cd Task1
conda env create -f environment.yml
conda activate mvaa-task1
bash scripts/verify_code.sh
```

按 [CT 训练指南](Task1/README_zh.md)准备 CT、掩膜和 [STU-Net 基础权重](https://github.com/uni-medical/STU-Net)（`STU_Base.model`）。[推理代码](Task1/inference/final_docker/)沿用提交时的 Docker 目录结构，需要两个分支的十份模型权重。

</details>

<details>
<summary><strong>Task 3 · 术中视频</strong></summary>

Python 3.10 / PyTorch 2.5.1 / CUDA 12.4

```bash
cd Task3
conda env create -f environment.yml
conda activate mvaa-task3
bash scripts/verify_code.sh
```

按[视频训练指南](Task3/README_zh.md)准备视频帧、掩膜和 [SAM3 基础权重](https://huggingface.co/facebook/sam3)（`sam3.pt`）。[推理脚本](Task3/scripts/predict_final_ensemble.sh)加载五组学生模型的 LoRA 权重，输出二值 PNG 掩膜。

</details>

训练前请按[数据与权重清单](MODELS_AND_DATA_NOT_INCLUDED.md)准备[比赛数据](https://www.codabench.org/competitions/15662/)和基础权重。仓库不分发数据集或模型权重。

## 方法概览

### Task 1 · 心脏 CT

两个分支共用 27 例有标注 CT。STU-Net 从预训练权重微调，SegResNetDS 通过在线 FixMatch 和三维 CutMix 额外利用 906 例无标注 CT。

推理时，先在各分支内对五折预测取平均，再等权融合两个分支的概率图。以 **0.40** 为阈值二值化后，保留 26 邻域下的最大连通域。

[STU-Net 训练](Task1/scripts/train_stunet_5fold.sh) · [SegResNetDS 训练](Task1/scripts/train_segresnet_fixmatch_5fold.sh) · [五折划分](Task1/configs/)

### Task 3 · 术中视频

按视频划分五折，以 `mitral valve` 为提示词，用 LoRA 微调 SAM3。五个教师模型为无标注帧生成伪标签，保留预测熵最低的 50% 帧，并忽略低置信度像素。

五个学生模型从原始 SAM3 权重开始训练，数据集共含 159 张人工标注帧和 580 张伪标签帧。推理时对原图和三种翻转视图的预测取平均，候选得分和掩膜阈值均为 **0.35**。

[教师训练](Task3/scripts/train_stage1_5fold.sh) · [伪标签生成](Task3/scripts/generate_stage1_pseudo_labels.sh) · [学生训练](Task3/scripts/train_stage2_final_5fold.sh) · [五折统计](Task3/provenance/fold_summary.json)

## 论文与引用

**[From CT to Surgical Video: Robust Mitral Valve Segmentation across Multimodal Clinical Imaging](https://papers.miccai.org/miccai-2026-sat/paper/MVAA_022.pdf)**<br>
Jie Xu, Bowen Guo, Wutong Li, Shangkun Li, Yi Guo, Yuanyuan Wang, Zeju Li<br>
*MICCAI 2026 Workshops and Challenges*

论文介绍了较早版本的 CT 方案。复现比赛最终提交版本时，请参考[方法详解](METHODS_zh.md)和 [Docker 版本说明](PROVENANCE.md)。

<details>
<summary>复制 BibTeX</summary>

```bibtex
@inproceedings{XuJie_From_MICCAISAT2026,
  author    = {Xu, Jie and Guo, Bowen and Li, Wutong and Li, Shangkun and
               Guo, Yi and Wang, Yuanyuan and Li, Zeju},
  title     = {From {CT} to Surgical Video: Robust Mitral Valve Segmentation
               across Multimodal Clinical Imaging},
  booktitle = {Medical Image Computing and Computer Assisted Intervention
               -- MICCAI 2026 Workshops and Challenges},
  publisher = {Springer Nature Switzerland},
  year      = {2026},
  url       = {https://papers.miccai.org/miccai-2026-sat/MVAA_022.html}
}
```

</details>
