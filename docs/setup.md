# 环境配置与实机运行

## 基础环境

- Ubuntu 20.04、ROS Noetic、catkin；
- Python 3、OpenCV、NumPy、PyTorch；
- Jetson 部署时需要与本机 JetPack 匹配的 CUDA、TensorRT、PyCUDA；
- 机器人侧需要相机、深度相机、雷达、底盘/机械臂控制及厂商 ROS 驱动。

Python 依赖参考根目录 [requirements-python.txt](../requirements-python.txt)。它不替代机器人厂商 SDK 和 ROS 驱动的安装说明。

## 构建

```bash
cd ~/ros_ws
rosdep install --from-paths src --ignore-src -r -y
catkin_make
source devel/setup.bash
```

`competition` 依赖 `custom_interfaces`、`kinematics`、`ros_robot_controller`、`sdk`、`servo_controller` 等机器人工作空间包；它们未包含在本仓库。请基于所用平台的 SDK 文档添加，并确认 `package.xml` 中的依赖均可被 `rospack find` 找到。

## 上机前检查

1. 校准相机内参和相机到机械臂/底盘的外参；检查 TF 树、时间戳与图像/深度对齐。
2. 在目标 Jetson 上生成或验证 TensorRT engine，确认 engine、类别文件、输入尺寸和 TensorRT 版本一致。
3. 核对 ROS topic、frame id、地图和导航参数；先在空旷区域低速验证底盘控制。
4. 先单独验证感知、逆运动学和夹爪，再开放完整状态机。异常时应优先停止底盘和机械臂输出。

## 常用启动入口

仓库提供 `position_correction_pick.launch`、`rviz_navigation.launch`、`yolo5_test.launch` 等启动文件。具体命令取决于硬件驱动和模型路径；请先阅读对应 launch 文件并在启动前准备模型与设备。
