# 模型与私有资产约定

模型、TensorRT engine、训练数据和 ROS bag 不提交 Git。部署前请按源码中的相对路径放入本地资产，并自行确认类别顺序与训练时一致。

常见目录：

```text
src/competition/scripts/navigation_transport/
├── scene_card/model/   # 场景卡类别文件与本地推理模型
└── yolo5/model/        # 矿石检测模型与 TensorRT engine
```

建议用独立的受控存储（如对象存储或内部文件库）分发模型，并记录：模型版本、输入尺寸、类别文件 SHA256、TensorRT/JetPack 版本和生成 engine 的 Jetson 型号。TensorRT `.engine` 与 GPU 架构、TensorRT 和 CUDA 版本强相关，通常应在目标 Jetson 上重新构建。
