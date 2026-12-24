# Task 1 — STU-Net + semi-supervised SegResNet training

This is the code used by the submitted Task-1 ensemble. The final foreground probability was:

~~~text
0.5 × mean(STU-Net folds 0–4) + 0.5 × mean(SegResNet folds 0–4)
~~~

The final Docker used no test-time augmentation for Task 1, thresholded the combined probability at 0.40, and kept one 26-connected largest component.

## Contents and final recipe

| Branch | Retained implementation | Final training recipe |
| --- | --- | --- |
| STU-Net | stunet/nnunet/ | nnU-Net v1 STUNetTrainer_base_ft, nnUNetPlansv2.1, five folds, 1,000 epochs, initial LR 1e-3, initialized from STU_Base.model. |
| SegResNet | segresnet_fixmatch/scripts/ | Five folds, ROI [160,128,96], 1,250 epochs, AdamW LR 2e-4; 27 labelled CTs plus 906 unlabeled CTs; online FixMatch threshold 0.95, unsupervised weight 0.5, warm-up/ramp-up 5/20, 3-D CutMix probability 0.5 and ratio [0.25,0.5]. |

provenance/final_configs/ contains the original per-fold SegResNet configs. provenance/auto3dseg_generated/datalist_5fold_original.json is the original generated datalist, retained as evidence and therefore still has its original absolute paths. The portable tools below create equivalent runtime files without those paths.

## Environment

The final Docker used Python 3.8, PyTorch 2.1.0 and CUDA 12.1 for Task 1.

~~~bash
cd Task1
conda env create -f environment.yml
conda activate mvaa-task1
bash scripts/verify_code.sh
~~~

environment.yml pins the Python/PyTorch/CUDA generation. requirements.txt records the final-Docker Python package pins plus the direct training entry-point dependencies fire and torchinfo.

## Expected data layout

Use a data root such as $T1_DATA. The SegResNet layout below reproduces the original manifest names.

~~~text
$T1_DATA/
├── train/labeled/images/0001.nii.gz ... 0027.nii.gz
├── train/labeled/labels/0001-seg.nii.gz ... 0027-seg.nii.gz
└── train/pseudo/unlabeled_sanitized_for_auto3dseg/*.nii.gz   # 906 volumes
~~~

The STU-Net preparation tool accepts one or more image and label directories. If the 27 labelled cases are stored in separate train/valid folders, pass both folders. Case IDs must be the 0001–0027 IDs in configs/stunet_splits_final.json.

## Run the STU-Net branch

First make the nnU-Net v1 Task501 layout. This only copies/symlinks files and does not resample voxels.

~~~bash
cd Task1
export T1_DATA=/path/to/task1_data
export NNUNET_RAW_DATA_BASE=/path/to/nnunet_raw_base
python tools/prepare_stunet_data.py --images-dir "$T1_DATA/train/labeled/images" --labels-dir "$T1_DATA/train/labeled/labels" --output-task-dir "$NNUNET_RAW_DATA_BASE/nnUNet_raw_data/Task501_MVAA_T1CT" --splits-json configs/stunet_splits_final.json
~~~

Then specify writable preprocessing/results directories and the separately supplied STU-Net initialization checkpoint.

~~~bash
export NNUNET_PREPROCESSED=/path/to/nnunet_preprocessed
export NNUNET_RESULTS=/path/to/nnunet_results
export STUNET_PRETRAINED_WEIGHTS=/path/to/STU_Base.model
bash scripts/train_stunet_5fold.sh
~~~

The launcher installs the exact splits_final.pkl and final plans.pkl stored in configs/. Use FOLDS=0 for one fold, or RUN_PREPROCESSING=0 when preprocessing already exists.

## Run the SegResNet FixMatch/CutMix branch

Build the portable datalist first. The strict flag checks the submitted recipe's 27 labelled and 906 unlabeled counts.

~~~bash
cd Task1
export DATA_ROOT=/path/to/task1_data
python tools/build_segresnet_datalist.py --data-root "$DATA_ROOT" --labeled-images-dir "$DATA_ROOT/train/labeled/images" --labeled-labels-dir "$DATA_ROOT/train/labeled/labels" --unlabeled-images-dir "$DATA_ROOT/train/pseudo/unlabeled_sanitized_for_auto3dseg" --folds-json configs/segresnet_final_fold_assignment.json --output work/datalist_5fold.json --strict-final-counts
GPU_ID=0 DATA_ROOT="$DATA_ROOT" bash scripts/train_segresnet_fixmatch_5fold.sh
~~~

The launcher renders one path-free config per fold below outputs/ and calls the preserved Auto3DSeg training entry point. Use FOLDS="0 1" for a subset or OUTPUT_ROOT=/path/to/output to change the checkpoint location.

## Final inference snapshot

inference/final_docker/ is an unmodified copy of the submitted Task-1 inference program and launcher. It expects the Docker model layout, with five STU-Net and five SegResNet checkpoints, which is intentionally not included here. It documents the exact final ensemble and postprocessing; use the parameterized scripts above for training.

## Not included

The 27 labelled CTs, 906 unlabeled CTs, STU_Base.model, and all trained fold checkpoints are external competition/model assets. See ../MODELS_AND_DATA_NOT_INCLUDED.md.

