# Structured Method Description for the MVAA Submission

## 1. Scope and provenance

This document describes the final submitted Docker recipe for all three tasks: Task 1 (t1_ct), Task 2 (t2_tee), and Task 3 (t3_vid). Model selection, ensemble logic, inference settings, and post-processing are stated only when supported by the final Docker, archived final configuration, or saved training run configuration.

## 2. Overview

| Task | Input | Model | Training strategy | Final prediction |
| --- | --- | --- | --- | --- |
| Task 1 | 3-D CT | STU-Net + SegResNet | Five-fold STU-Net fine-tuning and five-fold online semi-supervised SegResNet | Equal branch-weight probability fusion, threshold 0.40, 26-connected largest component |
| Task 2 | 3-D TEE NIfTI | Auto3DSeg SegResNetDS | Five Stage1-best fold models | Equal probability fusion, full8 flip TTA, overlap 0.8, class-wise largest component |
| Task 3 | 2-D video frames | SAM3 with LoRA | Video-level five-fold supervised teachers followed by five-fold self-training | Five-fold LoRA ensemble, all-flips TTA, union selection |

All tasks use probability- or candidate-level ensembling before applying spatial post-processing.

## 3. Task 1: CT binary segmentation

### Data and folds

The final recipe uses 27 labelled CT cases. The SegResNet branch additionally uses 906 unlabeled CT volumes. STU-Net and SegResNet each use their own archived five-fold split. No hidden-test pseudo-label generation or test-time self-training is performed.

### STU-Net branch

The STU-Net branch uses nnU-Net v1 3-D full-resolution training with STUNetTrainer_base_ft and nnUNetPlansv2.1.

| Item | Final setting |
| --- | --- |
| Architecture | STU-Net base; dimensions [32, 64, 128, 256, 512, 512], depth 1 at each level |
| Initialization | Fine-tuning from STU_Base.model |
| Folds | 5 |
| Initial learning rate | 1e-3 |
| Optimizer | SGD, momentum 0.99, Nesterov, weight decay 3e-5 |
| Epochs | 1,000 |
| Inference | CUDA FP16, no TTA |

The five fold probabilities are averaged in the original input space.

### Online semi-supervised SegResNet branch

The second branch uses MONAI Auto3DSeg SegResNetDS with online FixMatch and 3-D CutMix.

| Item | Final setting |
| --- | --- |
| Architecture | SegResNetDS, init_filters 32, blocks_down [1,2,2,4,4], deep-supervision depth 4 |
| Classes | background and foreground |
| ROI | [160, 128, 96] |
| Intensity processing | CT range normalization, [-90.2211, 496.4147] |
| Resampling | disabled |
| Optimizer | AdamW, LR 2e-4, weight decay 1e-5 |
| Batch/crops | labelled batch 1, two crops per image |
| Epochs / folds | 1,250 / 5 |
| Unlabelled data | 906 volumes |
| FixMatch confidence threshold | 0.95 |
| Unsupervised loss weight | 0.5 |
| Warm-up / ramp-up | 5 / 20 epochs |
| Strong augmentation | 3-D CutMix, probability 0.5, ratio [0.25, 0.5] |

Weakly augmented unlabeled volumes create high-confidence pseudo-labels, which supervise their strongly augmented counterparts. Low-confidence voxels are excluded from the unsupervised objective.

### Final Task-1 prediction

~~~text
Pfinal = 0.5 × mean(P_STU-Net folds)
       + 0.5 × mean(P_SegResNet folds)
~~~

The combined foreground probability is thresholded at 0.40, followed by one 26-connected largest-component operation. This is probability fusion, not discrete label voting.

## 4. Task 2: 3-D TEE multi-class segmentation

The final Docker uses Auto3DSeg SegResNetDS and five 1,500-epoch checkpoints named stage1best_fold0.pt through stage1best_fold4.pt.

| Item | Final setting |
| --- | --- |
| Dataset identifier | Dataset713 / train_data_v1 |
| Architecture | SegResNetDS, init_filters 32, blocks_down [1,2,2,4,4], deep-supervision depth 4 |
| Classes | background plus two foreground classes |
| ROI | [224, 160, 96] |
| Pre-processing | RAS orientation, foreground crop, mean/std normalization |
| Resampling | enabled; target spacing [0.372658, 0.539581, 0.456120] |
| Optimizer | AdamW, LR 2e-4, weight decay 1e-5 |
| Batch / epochs | 1 / 1,500 |
| Loss | DiceCE |

For each case, five checkpoint probabilities and all eight flip views are averaged after inverse transformation to the original orientation. Sliding-window overlap is fixed at 0.8. The fused output is converted to a three-class label map by argmax.

Each foreground class is then processed independently with a 26-connected largest-component filter. The final Docker writes NIfTI masks named <case_id>-pred.nii.gz and validates that the input, raw-prediction, post-processed-prediction, and submission counts match.

“Stage1-best” is the archived final checkpoint naming and selection label. This document does not infer unarchived historical-stage details beyond the final model bundle and its saved configuration.

## 5. Task 3: two-stage SAM3-LoRA video-frame segmentation

### Data representation and split policy

Labelled frame/mask pairs are converted to COCO RLE format. The five folds are assigned at video level, so neighboring frames from the same video cannot occur in both training and validation splits.

The final stage-2 five-fold summary contains 159 labelled images and 580 high-confidence pseudo-labelled images.

### Shared SAM3-LoRA setup

The offline base model is sam3.pt. LoRA uses rank 16, alpha 32, dropout 0.1, and covers the configured vision, text, geometry, DETR encoder/decoder, and mask-decoder target modules.

| Item | Setting |
| --- | --- |
| Batch size / accumulation | 4 / 8 |
| Optimizer | AdamW, LR 2e-4, weight decay 0.01 |
| Adam parameters | beta1 0.9, beta2 0.999, epsilon 1e-8 |
| Epochs / warm-up | 100 / 200 steps |
| Scheduler | cosine |
| Precision | BF16 training |
| Seed | 42 with deterministic settings |
| Augmentation | horizontal/vertical flips, rotation, brightness and contrast |
| Validation | hard Dice, union, score 0.30, mask 0.40, no TTA |

### Stage 1: supervised five-teacher training

Each fold trains from sam3.pt using labelled data only and writes one best_hard_lora_weights.pt. The pseudo-loss weight is 1.0 and source-balanced sampling is disabled. The five resulting models are the teachers for pseudo-label generation.

### Pseudo-label generation

Each unlabeled image is evaluated with all five teachers and all-flips TTA. Candidates are combined with union selection. The fixed filtering settings are:

- union score threshold: 0.30;
- mask threshold: 0.40;
- NMS IoU: 0.5;
- maximum candidates: 100;
- binary-entropy keep fraction: 0.5;
- FixMatch foreground/background confidence: 0.95 / 0.05;
- bounding-box threshold: 0.40;
- minimum area: 16.

The retained pseudo-labels are merged with the labelled COCO data before stage-2 fold construction.

### Stage 2: submitted self-training

Stage 2 also starts from sam3.pt. Each batch contains two labelled and two pseudo-labelled images; the epoch length follows the labelled source. The submitted setting uses pseudo-loss weight 0.5 and maximum gradient norm 1.0. All other shared settings remain fixed. Each fold produces one final best_hard_lora_weights.pt.

This controlled 2+2 sampling prevents the much larger pseudo-labelled pool from overwhelming the manually labelled loss while still exploiting high-confidence unlabeled frames.

### Final Task-3 inference

~~~text
original image → 512×288 pre-resize → 1008×1008 SAM3 input
               → five-fold LoRA ensemble + all-flips TTA + union
               → original-resolution binary PNG mask
~~~

Final inference uses FP16 and batch size 1. Both the union score threshold and final mask threshold are 0.35. Output PNG values are 0 or 255 and use the _pred suffix. These final inference thresholds differ intentionally from the 0.30/0.40 pseudo-label generation thresholds.

## 6. Reproducibility boundary

- Tasks 1 and 2 use the Python 3.8 / PyTorch 2.1.0 / CUDA 12.1 generation in the final Docker.
- Task 3 uses Python 3.10 / PyTorch 2.5.1 / CUDA 12.4.
- Complete parameterized Task-1 and Task-3 training instructions are in Task1/ and Task3/.
- Final configuration snapshots and original generated artifacts are retained in provenance/ and inference/final_docker/.
- Competition data, STU_Base.model, sam3.pt, and trained checkpoints are intentionally excluded from this code-only release.

