# MVAA 最终提交训练代码整理包

本目录根据最终提交 Docker 的内容整理而成，仅包含训练与推理代码、配置和说明；不包含比赛数据、SAM3/STU-Net 基础权重或任何已训练权重。

- Task1/README_zh.md：Task 1 中文训练说明。
- Task1/README.md：Task 1 English README。
- Task3/README_zh.md：Task 3 两阶段中文训练说明。
- Task3/README.md：Task 3 English README。
- METHODS_zh.md：所有参赛任务的中文结构化方法说明。
- METHODS.md：All-task English method description。
- PROVENANCE.md：本整理包与最终 Docker 的对应关系。
- MODELS_AND_DATA_NOT_INCLUDED.md：需要另行提供的数据和权重。

可执行脚本已改为通过环境变量传入数据、权重和输出路径，因此不依赖原机器的绝对路径。原始最终配置和最终 Docker 的推理快照分别保留在各任务的 provenance/ 与 inference/final_docker/ 下。
