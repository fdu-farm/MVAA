# External data and model assets / 未包含的数据与模型

This is intentionally a source-code release. The following assets are required to reproduce training, but are not copied here.

- Task 1: 27 labelled CT volumes and masks, 906 unlabeled CT volumes for the SegResNet branch, and the STU_Base.model initialization checkpoint.
- Task 3: labelled image/mask folders, unlabeled images, the offline sam3.pt base checkpoint, and, for final inference only, the five trained best_hard_lora_weights.pt files.

The original final Docker contained the trained checkpoints only for inference. They are deliberately excluded from this release to keep the training package code-only and to avoid redistributing competition assets.

本整理包刻意只发布源码。复现训练仍需另行提供：Task 1 的 27 例有标注 CT、906 例无标注 CT 和 STU_Base.model；Task 3 的图像/掩膜、无标注图像及离线 sam3.pt。若要复现最终推理，还需要五个 best_hard_lora_weights.pt。最终 Docker 中的已训练权重不在本代码包内分发。

