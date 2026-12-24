![MVAA 2026 · Mitral valve segmentation · Team FARM, Fudan University](assets/mvaa.svg)

<p align="center">
  <a href="README_zh.md">简体中文</a> &nbsp;·&nbsp;
  <a href="https://papers.miccai.org/miccai-2026-sat/MVAA_022.html">Paper</a> &nbsp;·&nbsp;
  <a href="https://www.codabench.org/competitions/15662/">Challenge</a> &nbsp;·&nbsp;
  <a href="METHODS.md">Methods</a>
</p>

Team FARM at Fudan University placed **2nd overall** and **1st in surgical video** at the MICCAI 2026 Mitral Valve Anatomy Analysis (MVAA) Challenge. We release code for cardiac CT and surgical video.

| Task and model | Mean Dice ↑ | Code |
| --- | ---: | --- |
| **Task 1 · Cardiac CT**<br>STU-Net + SegResNetDS | **0.8462** | [Training](Task1/README.md) · [Inference](Task1/inference/final_docker/) |
| **Task 3 · Surgical video**<br>SAM3 + LoRA | **0.8546** | [Training](Task3/README.md) · [Inference](Task3/scripts/predict_final_ensemble.sh) |

Scores follow the [preliminary hidden-test leaderboard](https://www.codabench.org/competitions/17301/) (submission `871519`). For Task 2 (3D TEE), we include only the [method description](METHODS.md).

## Quick start

Clone the repository and expand one of the setup guides below. Each task uses a separate Conda environment. The code and configuration checks run without a GPU or training data.

```bash
git clone https://github.com/fdu-farm/MVAA.git
cd MVAA
```

<details>
<summary><strong>Task 1 · Cardiac CT</strong> &nbsp; — &nbsp; Python 3.8 / PyTorch 2.1.0 / CUDA 12.1</summary>

```bash
cd Task1
conda env create -f environment.yml
conda activate mvaa-task1
bash scripts/verify_code.sh
```

Prepare the CT volumes, masks and [STU-Net base checkpoint](https://github.com/uni-medical/STU-Net) (`STU_Base.model`). The [CT guide](Task1/README.md) covers data preparation and training for both branches. The [inference snapshot](Task1/inference/final_docker/) expects the submitted Docker directory layout and ten trained checkpoints.

</details>

<details>
<summary><strong>Task 3 · Surgical video</strong> &nbsp; — &nbsp; Python 3.10 / PyTorch 2.5.1 / CUDA 12.4</summary>

```bash
cd Task3
conda env create -f environment.yml
conda activate mvaa-task3
bash scripts/verify_code.sh
```

Prepare the labelled frames, masks, unlabelled frames and [SAM3 checkpoint](https://huggingface.co/facebook/sam3) (`sam3.pt`). Follow the [video guide](Task3/README.md) to train the teachers, generate pseudo-labels and train the students. The [inference script](Task3/scripts/predict_final_ensemble.sh) loads the five student adapters and writes binary PNG masks.

</details>

**Before training**, obtain the [challenge data](https://www.codabench.org/competitions/15662/) and the base checkpoint for your task. The repository excludes datasets, pretrained weights and trained fold checkpoints. See the [asset checklist](MODELS_AND_DATA_NOT_INCLUDED.md).

## How the models work

### Task 1 · Cardiac CT

We fine-tune STU-Net on 27 labelled CT volumes. A second branch, SegResNetDS, also learns from 906 unlabelled volumes using online FixMatch and 3D CutMix. Each branch averages its five folds. We give the two probability maps equal weight, threshold at **0.40** and keep the largest 26-connected component.

[STU-Net training](Task1/scripts/train_stunet_5fold.sh) · [SegResNetDS training](Task1/scripts/train_segresnet_fixmatch_5fold.sh) · [Fold assignments](Task1/configs/)

### Task 3 · Surgical video

We split the data by video and train five SAM3 teachers with LoRA using the prompt `mitral valve`. To generate pseudo-labels, we retain the 50% of frames with the lowest predictive entropy and ignore uncertain pixels. We initialise five students from the original SAM3 weights. The full training pool contains **159 labelled and 580 pseudo-labelled frames**. At inference, we average predictions over four views per student and use **0.35** for both score and mask thresholds.

[Teacher training](Task3/scripts/train_stage1_5fold.sh) · [Pseudo-label generation](Task3/scripts/generate_stage1_pseudo_labels.sh) · [Student training](Task3/scripts/train_stage2_final_5fold.sh) · [Fold summary](Task3/provenance/fold_summary.json)

## Paper and citation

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
