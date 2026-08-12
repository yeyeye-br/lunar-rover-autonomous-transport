# 月球车自主识别、导航与抓取运输

基于 ROS 1 的轮式月球车项目。项目将视觉感知、RGB-D 目标定位、机械臂逆运动学、导航和运输状态机串联为实机闭环：识别场景卡与矿石目标，导航至指定区域，执行抓取、运输和放置。

> 仓库只保留可审阅的源码、配置和训练记录；数据集、`.pt`/ONNX/TensorRT engine、语音与实机采集媒体文件均不提交。请按 [模型与资产说明](models/README.md) 放置本地资产。

## 项目亮点

- 基于机器人采集图像构建 10 类场景卡 YOLO 数据集（915 张，训练/验证集 778/137），使用 PyTorch/YOLOv5 迁移学习与 HSV、缩放、翻转、Mosaic 增强训练 300 epochs。
- 最优验证结果：Precision **0.613**、Recall **0.775**、mAP@0.5 **0.721**、mAP@0.5:0.95 **0.570**；完整训练参数和逐 epoch 指标见 [training/scene_card_300_outputs](training/scene_card_300_outputs)。
- 将 YOLOv5 模型导出并部署至 Jetson TensorRT，接入 ROS 图像话题；利用连续帧稳定判定与投票输出场景类别，降低运输状态机的误触发。
- 基于 RGB-D 与 OpenCV 进行矿石深度分割、轮廓提取和形状分类；由相机内参反投影获得三维坐标，并结合机械臂逆运动学计算抓取位姿。
- 通过 ROS move_base、全局/局部代价地图与 TEB 参数完成导航；以状态机协调搜索、对准、抓取、运输、释放与复位。

## 目录

```text
.
├── src/competition/                 # ROS 包：launch、导航参数、感知/控制节点
│   ├── config/                      # move_base、costmap、TEB 等配置
│   ├── launch/                      # 导航、标定、抓取与 RViz 启动文件
│   ├── scripts/navigation_transport/# 视觉识别、RGB-D、任务状态机
│   └── src/                         # 机械臂逆运动学求解节点
├── training/scene_card_300_outputs/ # 已脱敏的训练参数、类别与指标
├── docs/                            # 架构、部署与训练说明
└── models/                          # 本地模型/engine 的放置约定（不含二进制）
```

## 快速开始

运行环境为 **Ubuntu + ROS Noetic + Python 3 + Jetson/TensorRT（部署时）**。在 ROS 工作空间父目录克隆：

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL> ~/ros_ws
cd ~/ros_ws
catkin_make
source devel/setup.bash
```

然后按实际硬件补齐依赖包、相机与底盘驱动，并将私有模型放至对应目录。详细环境和启动顺序见 [docs/setup.md](docs/setup.md)。

## 可复现范围

本仓库提供项目逻辑、ROS 配置、YOLO 推理封装及训练配置；以下内容因体积、设备耦合或数据权限不随仓库发布：

- 实机采集图像、RGB-D 流、ROS bag 和标签数据集；
- YOLO 权重、ONNX、TensorRT `.engine`、TensorRTx `.wts` 等二进制模型；
- 机器人厂商 SDK、硬件驱动及以 Git submodule 管理的第三方 ROS 包；
- 与具体机器人标定强绑定的相机参数、地图和语音资源。

## 文档

- [系统架构](docs/architecture.md)
- [环境配置与运行](docs/setup.md)
- [模型训练与部署记录](docs/model-training.md)
- [模型与资产放置约定](models/README.md)

## 许可证

本仓库采用 [MIT License](LICENSE)。第三方 SDK、模型和数据集分别遵循其原有许可证与使用约束。
