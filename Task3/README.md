# Task 3 — two-stage SAM3-LoRA training

This package contains the actual two-stage Task-3 training chain and the exact final-Docker inference snapshot. The stages are intentionally kept separate.

~~~text
labelled images + masks
        │
        ├─ prepare_labeled_coco.sh
        ├─ build_stage1_5fold.sh
        └─ train_stage1_5fold.sh  → five supervised teacher LoRA weights
                                      │
unlabelled images ────────────────────┤
                                      ├─ generate_stage1_pseudo_labels.sh
                                      │  (five-teacher ensemble, all-flips TTA)
                                      ▼
                     merged labelled + pseudo COCO data
                                      │
        ├─ build_stage2_5fold.sh
        └─ train_stage2_final_5fold.sh → five submitted self-training weights
                                      │
                                      └─ predict_final_ensemble.sh
~~~

## What was retained

- training/ contains the native SAM3-LoRA training, data conversion, pseudo-label, fold-building, validation and evaluation code.
- configs/stage1_supervised_fold0.yaml through fold4.yaml are the archived supervised teacher settings.
- configs/stage2_final_fold0.yaml through fold4.yaml are copies of the final submitted stage-2 settings. Their original Docker paths are replaced at launch time by scripts/render_config.py.
- inference/final_docker/ is the exact submitted Task-3 inference snapshot, including its SAM3 source tree.
- provenance/final_docker_configs/ preserves the original final Docker configs unchanged.
- provenance/fold_summary.json records the final stage-2 fold construction: 159 labelled images and 580 pseudo-labelled images.

The retained training tree and final-inference tree are both necessary. The original working project evolved after the Docker was built; preserving both avoids presenting a later inference revision as the submitted inference code.

## Final recipe

| Setting | Stage 1: supervised teachers | Stage 2: submitted self-training |
| --- | --- | --- |
| Folds | 5 video-level folds | 5 video-level folds |
| Base model | offline sam3.pt | offline sam3.pt |
| LoRA | rank 16, alpha 32, dropout 0.1; all listed encoder/decoder target modules | same |
| Optimizer | AdamW, LR 2e-4, weight decay 0.01 | same |
| Training | batch 4, accumulation 8, 100 epochs, 200 warm-up steps, cosine schedule | same |
| Data composition | labelled images only | balanced batches: 2 labelled + 2 pseudo; labelled-length epoch |
| Pseudo-loss weight | 1.0 | 0.5 |
| Teacher/pseudo settings | not applicable | five-teacher all-flips TTA; union selection; score 0.30, mask 0.40; entropy top 50%; FixMatch confidence 0.95 foreground / 0.05 background |
| Validation | hard Dice, union, score 0.30, mask 0.40, no TTA | same |
| Final Docker inference | not applicable | FP16, source image → 512x288 → 1008x1008, all-flips TTA, union, score/mask thresholds 0.35 |

The stage-2 pseudo-loss value 0.5 is deliberate. The older original launcher in provenance/original_shell_scripts/train/ has a 0.2 default; do not use it for the submitted recipe. Use scripts/train_stage2_final_5fold.sh.

## Environment

The submitted Task-3 runtime used PyTorch 2.5.1 with CUDA 12.4. The training source was maintained with Python 3.10. Create a separate environment because Task 1 uses a different PyTorch/CUDA generation.

~~~bash
cd Task3
conda env create -f environment.yml
conda activate mvaa-task3
bash scripts/verify_code.sh
~~~

environment.yml pins Python, PyTorch, torchvision and CUDA. requirements-final-runtime.txt is the exact final-Docker runtime manifest. requirements-training.txt adds the packages imported by training code, including Transformers support for SAM3. The original source specified Transformers as version 4.48.0 or newer rather than a stricter pin.

## Expected input layout

The preparation script accepts a labelled training root containing images/ and masks/. It can also take a separate labelled validation root. Use a layout such as:

~~~text
$T3_RAW/
├── train/images/*.png
├── train/masks/*.png
├── valid/images/*.png          # optional if labels are all in train/
├── valid/masks/*.png           # optional
└── unlabeled/images/*.{png,jpg,jpeg,bmp,tif,tiff}
~~~

Image and mask file stems must match. The image/mask converter creates COCO RLE annotations; it does not alter the source image pixels.

## Full two-stage run

Run the following from Task3 after activating the environment.

### 1. Convert labelled images and masks to COCO RLE

~~~bash
export T3_RAW=/path/to/task3_data
export TRAIN_ROOT="$T3_RAW/train"
export VALID_ROOT="$T3_RAW/valid"                 # unset this if no separate validation folder exists
export LABELED_DATA_DIR="$PWD/data/mvaa_task3_512"
OVERWRITE=1 bash scripts/prepare_labeled_coco.sh
~~~

### 2. Make labelled-only video-level folds and train stage 1

The fold builder uses only labelled videos to assign folds. Therefore its video assignment is the same assignment later used after pseudo labels are added. Compare its generated fold_summary.json with provenance/fold_summary.json before a strict reproduction run.

~~~bash
export STAGE1_FOLD_DATA_DIR="$PWD/data/mvaa_task3_512_supervised_5fold"
OVERWRITE=1 bash scripts/build_stage1_5fold.sh

export SAM3_CHECKPOINT=/path/to/sam3.pt
export OUTPUT_ROOT="$PWD/outputs/stage1_supervised"
DEVICE=0 bash scripts/train_stage1_5fold.sh
~~~

Each fold writes its run_config.yaml and best_hard_lora_weights.pt below:

~~~text
outputs/stage1_supervised/foldN/rank16_lr_2e-4/
~~~

For a single fold, set FOLDS=0. A stage-1 five-fold run must finish before the submitted pseudo-label stage.

### 3. Generate pseudo labels from the five teacher weights

~~~bash
export STAGE1_OUTPUT_ROOT="$PWD/outputs/stage1_supervised"
export UNLABELED_IMAGES_DIR="$T3_RAW/unlabeled/images"
export PSEUDO_OUTPUT_ROOT="$PWD/outputs/pseudo_labels/stage1_5fold"
export SELFTRAIN_SOURCE_DIR="$PWD/data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50"
DEVICE=auto bash scripts/generate_stage1_pseudo_labels.sh
~~~

This script uses all five teachers, all-flips TTA, union selection, score threshold 0.30, mask threshold 0.40, entropy keep fraction 0.5, foreground/background confidence 0.95/0.05, bbox threshold 0.40 and minimum area 16.

### 4. Make stage-2 folds and train the submitted stage 2

~~~bash
export STAGE2_FOLD_DATA_DIR="$PWD/data/mvaa_task3_512_selftrain_tta_union_s03_fixmatch095_top50_5fold"
OVERWRITE=1 bash scripts/build_stage2_5fold.sh

export OUTPUT_ROOT="$PWD/outputs/stage2_final_lambda_0.5"
DEVICE=0 bash scripts/train_stage2_final_5fold.sh
~~~

The stage-2 launcher renders one configuration per fold from the final-Docker config and changes only checkpoint path, data directory and output directory. In particular, it preserves rank 16, LR 2e-4, 100 epochs, gradient accumulation 8, maximum gradient norm 1.0, source-balanced 2+2 batches, and pseudo-loss weight 0.5.

## Reproduce final ensemble inference

Final inference requires the five stage-2 weights plus sam3.pt. The final Docker inference snapshot is invoked by the wrapper below.

~~~bash
export SAM3_CHECKPOINT=/path/to/sam3.pt
export WEIGHT_ROOT="$PWD/outputs/stage2_final_lambda_0.5"
export INPUT_IMAGES_DIR=/path/to/task3_test_images
export OUTPUT_DIR=/path/to/task3_predictions
bash scripts/predict_final_ensemble.sh
~~~

It writes binary PNG masks named with the _pred suffix and the Task-3 prediction manifests. Its final thresholds are 0.35, rather than the 0.30/0.40 thresholds used while generating training pseudo labels.

## External assets

This release deliberately excludes labelled/unlabelled competition data, sam3.pt and all trained LoRA checkpoint files. See ../MODELS_AND_DATA_NOT_INCLUDED.md.

