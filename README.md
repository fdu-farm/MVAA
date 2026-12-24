# MVAA 2026 · Mitral Valve Segmentation

[简体中文](README_zh.md) · [Paper](https://papers.miccai.org/miccai-2026-sat/MVAA_022.html) · [Challenge](https://www.codabench.org/competitions/15662/) · [Methods](METHODS.md)

Team FARM at Fudan University placed **2nd overall** and **1st in surgical video** at the MICCAI 2026 Mitral Valve Anatomy Analysis Challenge.

| Task and model | Mean Dice ↑ | Code |
| --- | ---: | --- |
| **Task 1 · Cardiac CT**<br>STU-Net + SegResNetDS | **0.8462** | [Training](Task1/README.md) · [Inference](Task1/inference/final_docker/) |
| **Task 3 · Surgical video**<br>SAM3 + LoRA | **0.8546** | [Training](Task3/README.md) · [Inference](Task3/scripts/predict_final_ensemble.sh) |

[Preliminary results](https://www.codabench.org/competitions/17301/) · Submission `871519` · [Task 2 (3D TEE)](METHODS.md) is documented only.

## Quick start

Each task has its own Conda environment. Expand a task below to set it up and check the code without a GPU or training data.

```bash
git clone https://github.com/fdu-farm/MVAA.git
cd MVAA
```

<details>
<summary><strong>Task 1 · Cardiac CT</strong></summary>

Python 3.8 / PyTorch 2.1.0 / CUDA 12.1

```bash
cd Task1
conda env create -f environment.yml
conda activate mvaa-task1
bash scripts/verify_code.sh
```

Follow the [CT guide](Task1/README.md) to prepare the volumes, masks and [STU-Net weights](https://github.com/uni-medical/STU-Net) (`STU_Base.model`). [Inference](Task1/inference/final_docker/) requires the original Docker layout and ten trained checkpoints.

</details>

<details>
<summary><strong>Task 3 · Surgical video</strong></summary>

Python 3.10 / PyTorch 2.5.1 / CUDA 12.4

```bash
cd Task3
conda env create -f environment.yml
conda activate mvaa-task3
bash scripts/verify_code.sh
```

Follow the [video guide](Task3/README.md) to prepare frames, masks and [SAM3 weights](https://huggingface.co/facebook/sam3) (`sam3.pt`). The [inference script](Task3/scripts/predict_final_ensemble.sh) loads five student adapters and writes binary PNG masks.

</details>

Use the [asset checklist](MODELS_AND_DATA_NOT_INCLUDED.md) to prepare the [challenge data](https://www.codabench.org/competitions/15662/) and base checkpoint. This repository does not include datasets or model weights.

## Methods

### Task 1 · Cardiac CT

We fine-tune STU-Net on 27 labelled CT volumes. SegResNetDS uses the same cases plus 906 unlabelled volumes with online FixMatch and 3D CutMix.

We average the five folds within each branch, then blend the two probability maps equally. We threshold the result at **0.40** and keep the largest 26-connected component.

[STU-Net training](Task1/scripts/train_stunet_5fold.sh) · [SegResNetDS training](Task1/scripts/train_segresnet_fixmatch_5fold.sh) · [Fold assignments](Task1/configs/)

### Task 3 · Surgical video

We split the data by video and train five SAM3 teachers with LoRA and the prompt `mitral valve`. For pseudo-labelling, we keep the 50% of frames with the lowest predictive entropy and ignore uncertain pixels.

Five students start from the original SAM3 weights. The training pool contains 159 labelled and 580 pseudo-labelled frames. We average four views per student and set both the score and mask thresholds to **0.35**.

[Teacher training](Task3/scripts/train_stage1_5fold.sh) · [Pseudo-label generation](Task3/scripts/generate_stage1_pseudo_labels.sh) · [Student training](Task3/scripts/train_stage2_final_5fold.sh) · [Fold summary](Task3/provenance/fold_summary.json)

## Citation

**[From CT to Surgical Video: Robust Mitral Valve Segmentation across Multimodal Clinical Imaging](https://papers.miccai.org/miccai-2026-sat/paper/MVAA_022.pdf)**<br>
Jie Xu, Bowen Guo, Wutong Li, Shangkun Li, Yi Guo, Yuanyuan Wang and Zeju Li<br>
*MICCAI 2026 Workshops and Challenges*

The paper describes an earlier CT pipeline. For the final submission, see the [method details](METHODS.md) and [Docker provenance](PROVENANCE.md).

<details>
<summary>Copy BibTeX</summary>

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
