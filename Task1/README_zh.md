# Task 1 — STU-Net + 半监督 SegResNet 训练说明

本目录整理的是最终提交中真正使用的 Task 1 双分支训练代码。最终前景概率为：

~~~text
0.5 × mean(STU-Net 五折) + 0.5 × mean(SegResNet 五折)
~~~

最终 Docker 的 Task 1 不使用 TTA；融合概率以 0.40 二值化，再保留一个 26 连通最大连通域。

## 代码与最终训练配方

| 分支 | 保留代码 | 最终训练设置 |
| --- | --- | --- |
| STU-Net | stunet/nnunet/ | nnU-Net v1 的 STUNetTrainer_base_ft、nnUNetPlansv2.1、5 折、1,000 epoch、初始学习率 1e-3，由 STU_Base.model 初始化。 |
| SegResNet | segresnet_fixmatch/scripts/ | 5 折，ROI [160,128,96]，1,250 epoch，AdamW 学习率 2e-4；27 例有标注 CT + 906 例无标注 CT；在线 FixMatch 阈值 0.95、无监督权重 0.5、warm-up/ramp-up 为 5/20、3D CutMix 概率 0.5、比例 [0.25,0.5]。 |

provenance/final_configs/ 保存原始每折 SegResNet 配置；provenance/auto3dseg_generated/datalist_5fold_original.json 保存原始生成的数据清单。为保持溯源，它们仍含原机器绝对路径；实际运行请使用下文的可移植脚本。

## 环境与依赖

最终 Docker 的 Task 1 环境为 Python 3.8、PyTorch 2.1.0、CUDA 12.1。

~~~bash
cd Task1
conda env create -f environment.yml
conda activate mvaa-task1
bash scripts/verify_code.sh
~~~

environment.yml 固定 Python/PyTorch/CUDA 代际，requirements.txt 记录最终 Docker 的 Python 包版本及训练入口所需的 fire、torchinfo。

## 数据目录约定

以 $T1_DATA 为数据根目录时，SegResNet 使用如下结构（与原始 manifest 同名）：

~~~text
$T1_DATA/
├── train/labeled/images/0001.nii.gz ... 0027.nii.gz
├── train/labeled/labels/0001-seg.nii.gz ... 0027-seg.nii.gz
└── train/pseudo/unlabeled_sanitized_for_auto3dseg/*.nii.gz   # 906 例
~~~

STU-Net 数据准备脚本允许通过多个 --images-dir、--labels-dir 同时传入多个目录；若 27 例有标注数据分散在 train/valid 文件夹中，可同时传入。病例 ID 必须与 configs/stunet_splits_final.json 中的 0001–0027 一致。

## 运行 STU-Net 五折训练

先生成 nnU-Net v1 的 Task501 数据布局。此步骤仅复制或软链接文件，不会重采样图像：

~~~bash
cd Task1
export T1_DATA=/path/to/task1_data
export NNUNET_RAW_DATA_BASE=/path/to/nnunet_raw_base
python tools/prepare_stunet_data.py --images-dir "$T1_DATA/train/labeled/images" --labels-dir "$T1_DATA/train/labeled/labels" --output-task-dir "$NNUNET_RAW_DATA_BASE/nnUNet_raw_data/Task501_MVAA_T1CT" --splits-json configs/stunet_splits_final.json
~~~

随后指定可写的预处理/结果目录和另行提供的 STU-Net 预训练权重：

~~~bash
export NNUNET_PREPROCESSED=/path/to/nnunet_preprocessed
export NNUNET_RESULTS=/path/to/nnunet_results
export STUNET_PRETRAINED_WEIGHTS=/path/to/STU_Base.model
bash scripts/train_stunet_5fold.sh
~~~

启动脚本会写入本包中保存的最终 splits_final.pkl 和 plans.pkl。只训练某一折时可设 FOLDS=0；若已完成预处理，可设 RUN_PREPROCESSING=0。

## 运行 SegResNet FixMatch/CutMix 五折训练

先生成去除绝对路径的数据清单。--strict-final-counts 会检查是否正好是最终配方中的 27 例有标注 + 906 例无标注：

~~~bash
cd Task1
export DATA_ROOT=/path/to/task1_data
python tools/build_segresnet_datalist.py --data-root "$DATA_ROOT" --labeled-images-dir "$DATA_ROOT/train/labeled/images" --labeled-labels-dir "$DATA_ROOT/train/labeled/labels" --unlabeled-images-dir "$DATA_ROOT/train/pseudo/unlabeled_sanitized_for_auto3dseg" --folds-json configs/segresnet_final_fold_assignment.json --output work/datalist_5fold.json --strict-final-counts
GPU_ID=0 DATA_ROOT="$DATA_ROOT" bash scripts/train_segresnet_fixmatch_5fold.sh
~~~

脚本会在 outputs/ 下为每折生成无绝对路径的配置，再调用保留下来的 Auto3DSeg 训练入口。可通过 FOLDS="0 1" 训练部分折，或通过 OUTPUT_ROOT=/path/to/output 修改输出位置。

## 最终推理快照

inference/final_docker/ 是最终提交 Docker 中 Task 1 推理程序和启动脚本的原样副本。它需要 Docker 中的 5 个 STU-Net 和 5 个 SegResNet 权重布局；这些权重未包含在本包内。该目录用于说明最终融合和后处理，而实际训练请使用前述参数化脚本。

## 未包含内容

本包不分发 27 例有标注 CT、906 例无标注 CT、STU_Base.model 和任何训练好的折权重。详见仓库根目录的 MODELS_AND_DATA_NOT_INCLUDED.md。

