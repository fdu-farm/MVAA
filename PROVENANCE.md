# Provenance / 溯源说明

The package was organized from the submitted Docker build context:

AUTO3DSEG_MVAA_T1CT/15_final_submission_stunet_segresnetssl_ens050_t1thr040_t3selftraining5fold/mvaa_final_submission

Task 1 retains the Docker's vendored nnU-Net/STU-Net source under Task1/stunet/nnunet, the original SegResNet FixMatch/CutMix algorithm scripts under Task1/segresnet_fixmatch/scripts, and the final inference snapshot under Task1/inference/final_docker.

Task 3 retains the native SAM3-LoRA training project snapshot under Task3/training, its final-Docker inference snapshot under Task3/inference/final_docker, and final trained-fold configurations under Task3/provenance/final_docker_configs. The training and final-inference snapshots are intentionally both retained because their surrounding source tree evolved after the final Docker was built.

The initial code-release scope requested Task 1 and Task 3 only, so Task 2 source is not duplicated in this directory. METHODS.md and METHODS_zh.md nevertheless document the Task-2 method from the final Docker's fixed Auto3DSeg bundle, five checkpoint declarations, and inference launcher.

The provenance/ files preserve original generated configs, manifests, fold summaries, and shell launchers as evidence of the submitted recipe. They may contain original machine-specific paths and are not the recommended entry points. Use the parameterized scripts documented in each task README instead.

本包从上述最终提交 Docker 上溯整理。provenance/ 保留原始生成配置、数据清单、折叠摘要和启动脚本，用于证明最终配方；其中可能包含原机器绝对路径，不能直接作为可移植入口。请使用两个 Task README 中说明的参数化脚本。
