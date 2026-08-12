# 场景卡检测训练与部署记录

## 数据与训练

- 数据来源：机器人采集的场景图像；
- 任务：10 类 YOLO 格式目标检测；
- 样本：915 张，训练集 778 张、验证集 137 张；
- 框架：PyTorch / YOLOv5 迁移学习；
- 增强：HSV、缩放、翻转、Mosaic；
- 本次训练：300 epochs，输入尺寸 640，batch size 32。

最终训练配置、类别顺序和逐 epoch 指标均已保留在 [training/scene_card_300_outputs](../training/scene_card_300_outputs)。原始数据集和可执行模型不随仓库发布。

## 最优验证结果

| Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| ---: | ---: | ---: | ---: |
| 0.613 | 0.775 | 0.721 | 0.570 |

评估后针对误检、漏检样本迭代训练配置与数据集。指标仅代表该验证集和当时的采集条件，现场环境变化时应重新采样评估。

## Jetson 部署链路

```text
best.pt → ONNX / TensorRTx 权重 → 目标 Jetson 上构建 TensorRT engine
       → ROS 图像话题推理 → 连续帧稳定判定 / 投票 → 运输状态机
```

不要跨 Jetson/CUDA/TensorRT 版本直接复用 `.engine`。部署版本应同时记录模型来源、类别文件、JetPack、TensorRT、CUDA、设备型号和构建命令，便于出现推理差异时定位。
