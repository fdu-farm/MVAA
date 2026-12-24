# Task 3 — 两阶段 SAM3-LoRA 训练说明

本目录包含 Task 3 最终使用的两阶段训练链路，以及最终 Docker 的精确推理快照。两个阶段被明确拆开，便于复现和核查。

~~~text
有标注图像 + 掩膜
        │
        ├─ prepare_labeled_coco.sh
        ├─ build_stage1_5fold.sh
        └─ train_stage1_5fold.sh  → 五个监督教师 LoRA 权重
                                      │
无标注图像 ────────────────────────────┤
                                      ├─ generate_stage1_pseudo_labels.sh
                                      │  （五教师集成 + all-flips TTA）
                                      ▼
                       有标注 + 伪标签 COCO 数据
                                      │
        ├─ build_stage2_5fold.sh
        └─ train_stage2_final_5fold.sh → 五个最终自训练权重
                                      │
                                      └─ predict_final_ensemble.sh
~~~

## 保留的真实代码

- training/ 保存原始 SAM3-LoRA 训练、数据转换、伪标签、五折构建、验证和评估代码。
- configs/stage1_supervised_fold0.yaml 至 fold4.yaml 是监督教师阶段的归档设置。
- configs/stage2_final_fold0.yaml 至 fold4.yaml 是最终提交第二阶段设置的副本。启动时由 scripts/render_config.py 替换其中的 Docker 绝对路径。
- inference/final_docker/ 是最终提交 Docker 中的 Task 3 推理快照，包含对应的 SAM3 源码树。
- provenance/final_docker_configs/ 保存未修改的最终 Docker 配置。
- provenance/fold_summary.json 保存最终第二阶段的折叠统计：159 张有标注图像和 580 张伪标签图像。

训练工程和最终推理工程均被保留是有意的：原始工作目录在最终 Docker 构建后继续演进，因此不能用后续推理版本冒充提交时的推理代码。

## 最终训练配方

| 设置 | 第一阶段：监督教师 | 第二阶段：最终自训练 |
| --- | --- | --- |
| 折数 | 5 个按视频划分的折 | 5 个按视频划分的折 |
| 基础模型 | 离线 sam3.pt | 离线 sam3.pt |
| LoRA | rank 16、alpha 32、dropout 0.1；使用配置中列出的全部编码器/解码器目标模块 | 相同 |
| 优化器 | AdamW，LR 2e-4，weight decay 0.01 | 相同 |
| 训练 | batch 4、累积 8、100 epoch、warm-up 200 step、cosine | 相同 |
| 数据组成 | 仅有标注图像 | 平衡 batch：2 张有标注 + 2 张伪标签；以有标注长度定义 epoch |
| 伪标签损失权重 | 1.0 | 0.5 |
| 教师/伪标签设置 | 不适用 | 五教师 all-flips TTA；union 选择；score 0.30、mask 0.40；熵筛选 top 50%；FixMatch 前景/背景置信度 0.95/0.05 |
| 验证 | hard Dice，union，score 0.30，mask 0.40，无 TTA | 相同 |
| 最终 Docker 推理 | 不适用 | FP16，原图 → 512x288 → 1008x1008，all-flips TTA，union，score/mask 均为 0.35 |

第二阶段的伪标签损失权重 0.5 是最终提交设置。provenance/original_shell_scripts/train/ 中较早的启动脚本默认值为 0.2，不能用于最终提交复现；请使用 scripts/train_stage2_final_5fold.sh。

## 环境与依赖

最终 Docker 的 Task 3 运行时为 PyTorch 2.5.1 + CUDA 12.4；训练代码维护时使用 Python 3.10。Task 1 使用另一套 PyTorch/CUDA，因此建议单独建环境。

~~~bash
cd Task3
conda env create -f environment.yml
conda activate mvaa-task3
bash scripts/verify_code.sh
~~~

environment.yml 固定 Python、PyTorch、torchvision 和 CUDA。requirements-final-runtime.txt 是最终 Docker 的精确运行时依赖清单；requirements-training.txt 额外加入训练代码导入的包，包括 SAM3 所需 Transformers 支持。原始训练源码只要求 Transformers 不低于 4.48.0，并未提供更严格的固定版本。

## 原始数据目录约定

数据转换脚本接收一个包含 images/ 和 masks/ 的有标注训练目录，也可接收单独的有标注验证目录。例如：

~~~text
$T3_RAW/
├── train/images/*.png
├── train/masks/*.png
├── valid/images/*.png          # 若所有标签都在 train/ 中，此目录可省略
├── valid/masks/*.png           # 可省略
└── unlabeled/images/*.{png,jpg,jpeg,bmp,tif,tiff}
~~~

图像与掩膜文件名主干必须匹配。转换脚本生成 COCO RLE 标注，不会改变源图像像素。

## 完整两阶段运行步骤

激活环境后，在 Task3 目录执行以下步骤。

### 1. 将有标注图像/掩膜转换为 COCO RLE

~~~bash
export T3_RAW=/path/to/task3_data
export TRAIN_ROOT="$T3_RAW/train"
export VALID_ROOT="$T3_RAW/valid"                 # 若没有独立 valid 目录，请取消该变量
export LABELED_DATA_DIR="$PWD/data/mvaa_task3_512"
OVERWRITE=1 bash scripts/prepare_labeled_coco.sh
~~~

### 2. 构建仅有标注的五折，并训练第一阶段

五折构建器仅依据有标注视频分配折，因此其视频划分与后续加入伪标签后的划分相同。严格复现时，请将生成的 fold_summary.json 与 provenance/fold_summary.json 对照。

~~~bash
export STAGE1_FOLD_DATA_DIR="$PWD/data/mvaa_task3_512_supervised_5fold"
OVERWRITE=1 bash scripts/build_stage1_5fold.sh

export SAM3_CHECKPOINT=/path/to/sam3.pt
export OUTPUT_ROOT="$PWD/outputs/stage1_supervised"
DEVICE=0 bash scripts/train_stage1_5fold.sh
~~~

每一折会生成 run_config.yaml 和 best_hard_lora_weights.pt，目录形式为：

~~~text
outputs/stage1_supervised/foldN/rank16_lr_2e-4/
~~~

只训练一折时可设 FOLDS=0。生成最终伪标签前必须先完成五折第一阶段教师训练。

### 3. 用五个教师权重生成伪标签

~~~bash
export STAGE1_OUTPUT_ROOT="$PWD/outputs/stage1_supervised"
export UNLABELED_IMAGES_DIR="$T3_RAW/unlabeled/images"
export PSEUDO_OUTPUT_ROOT="$PWD/outputs/pseudo_labels/stage1_5fold"
export SELFTRAIN_SOURCE_DIR="$PWD/data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50"
DEVICE=auto bash scripts/generate_stage1_pseudo_labels.sh
~~~

该脚本使用全部五个教师、all-flips TTA、union 选择、score 阈值 0.30、mask 阈值 0.40、熵保留比例 0.5、前景/背景置信度 0.95/0.05、bbox 阈值 0.40、最小面积 16。

### 4. 构建第二阶段五折并训练最终第二阶段

~~~bash
export STAGE2_FOLD_DATA_DIR="$PWD/data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50_5fold"
OVERWRITE=1 bash scripts/build_stage2_5fold.sh

export OUTPUT_ROOT="$PWD/outputs/stage2_final_lambda_0.5"
DEVICE=0 bash scripts/train_stage2_final_5fold.sh
~~~

第二阶段启动脚本由最终 Docker 配置生成每折配置，只改变基础模型路径、数据目录和输出目录。它保留 rank 16、LR 2e-4、100 epoch、累积 8、最大梯度范数 1.0、2+2 源平衡 batch 和伪标签损失权重 0.5。

## 复现最终五折集成推理

最终推理需要五个第二阶段权重和 sam3.pt。下面的包装脚本调用最终 Docker 的推理快照：

~~~bash
export SAM3_CHECKPOINT=/path/to/sam3.pt
export WEIGHT_ROOT="$PWD/outputs/stage2_final_lambda_0.5"
export INPUT_IMAGES_DIR=/path/to/task3_test_images
export OUTPUT_DIR=/path/to/task3_predictions
bash scripts/predict_final_ensemble.sh
~~~

该流程输出带 _pred 后缀的二值 PNG 掩膜及 Task 3 预测 manifest。注意它使用的最终阈值为 0.35，和生成训练伪标签时的 0.30/0.40 不同。

## 未包含的外部资产

本包不包含比赛有标注/无标注数据、sam3.pt 或任意训练好的 LoRA 权重。详见 ../MODELS_AND_DATA_NOT_INCLUDED.md。

