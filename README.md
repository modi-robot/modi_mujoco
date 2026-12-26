<p align="center">
  <img src="docs/images/modi.png" alt="墨的智能 MODI" width="300">
</p>

<h1 align="center">CoArm7 MuJoCo</h1>

<p align="center">
  基于 MuJoCo 的 CoArm7 双臂与夹爪物理仿真
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Version-v0.1.0-2f80ed" alt="Version v0.1.0">
  <img src="https://img.shields.io/badge/Platform-Linux-fcc624?logo=linux&amp;logoColor=black" alt="Platform Linux">
  <img src="https://img.shields.io/badge/Python-3.10%2B-5c6bc0?logo=python&amp;logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/MuJoCo-3.8.1%2B-22314e" alt="MuJoCo 3.8.1+">
  <img src="https://img.shields.io/badge/Scenes-17%20Tasks-0082c9" alt="Scenes 17 Tasks">
  <img src="https://img.shields.io/badge/License-Apache%202.0-2e7d32" alt="License Apache 2.0">
</p>

<p align="center">
  <a href="#快速开始"><strong>快速开始</strong></a>
  ·
  <a href="#场景与关键帧"><strong>场景与关键帧</strong></a>
  ·
  <a href="#python-抓取示例"><strong>Python 抓取示例</strong></a>
  ·
  <a href="#控制接口"><strong>控制接口</strong></a>
  ·
  <a href="#ros-2"><strong>ROS 2</strong></a>
  ·
  <a href="#常见问题"><strong>常见问题</strong></a>
</p>

---

MODI CoArm7 双臂机器人的 MuJoCo 仿真模型。用原生查看器调试两条七轴机械臂和 EG2 4CX 双夹爪，用 Python 验证接触与抓取，也可以通过 ROS 2 话题控制仿真。

| 固定立柱 · Pedestal | 工作站 · Cell |
|:---:|:---:|
| [![CoArm7 双臂处于 Home 姿态](media/coarm7.png)](coarm7/pedestal/pedestal.xml) | [![左夹爪对准橙色方块，旁边是黑色放置框](media/cell.png)](coarm7/cell/task_scenes/demo.xml) |
| 检查关节、夹爪和力矩响应 | 调试桌面抓取、装配和工具操作 |

提供 **4 个基础场景** 和 **17 个任务场景**，支持位置控制和力矩控制。

MJCF、网格和关键帧随 Python 包分发。基础仿真只依赖 MuJoCo 和 NumPy，无需 ROS 2、真机驱动或其他仓库。

## 快速开始

### 首次安装

```bash
git clone https://github.com/modi-robot/modi_mujoco.git
cd modi_mujoco
```

已有源码时直接进入包含 [pyproject.toml](pyproject.toml) 的目录。已有 `train_robot` 环境时跳过第一行。

```bash
conda create -n train_robot python=3.12 pip
conda activate train_robot
python -m pip install -e .
```

### 启动双臂

安装后可在任意目录运行。默认打开固定立柱场景并加载 `home` 姿态。

```bash
conda activate train_robot
python -m modi_mujoco.coarm7.launch
```

**第一次操作推荐从握住方块开始。** 关闭上一个窗口，再运行以下命令。左夹爪会停在橙色方块两侧。

```bash
python -m modi_mujoco.coarm7.launch --scene cell/demo --keyframe cube
```

1. 在查看器的 **Control** 面板找到 `L_4C2_r_1_joint`，把目标角从 `0` 逐渐调到 `0.85536`，让指尖夹紧方块。
2. 缓慢减小 `L_joint1` 的目标角约 `0.22 rad`，观察方块是否离开桌面。
3. 把肩关节调回初始位置，再将夹爪目标调回 `0` 释放方块。也可以直接运行下方的 [Python 抓取示例](#python-抓取示例)。

### 无窗口自检

```bash
python -m modi_mujoco.coarm7.launch --headless 1000
```

默认步长为 1 ms，1000 步对应 1 秒仿真时间。正常输出示例为：

```text
pedestal.xml  nq=26  nu=16  t=1.000s  contacts=0
```

`contacts` 是最后一步的接触点数。桌面任务中的物体会接触桌面，因此该值可以大于零。

## 场景与关键帧

### 选择基础模型

| `--scene` 参数 | 模型入口 | 适用场景 |
|---|---|---|
| `pedestal`（默认） | [固定立柱](coarm7/pedestal/pedestal.xml) | 位置控制、关节跟踪、相机观察 |
| `effort` | [直接力矩](coarm7/pedestal/pedestal_effort.xml) | 自定义控制器、重力响应实验 |
| `bimanual` | [独立双臂](coarm7/bimanual/bimanual.xml) | 自建环境，保留双臂安装坐标，移除立柱和地面 |
| `cell` | [完整工作站](coarm7/cell/cell.xml) | 固定立柱、操作桌、框架、透明护板和相机 |

```bash
# 在 Ready 姿态静态检查双臂
python -m modi_mujoco.coarm7.launch --scene bimanual --keyframe ready --static

# 启用三面透明护板的碰撞，隐藏桌垫
python -m modi_mujoco.coarm7.launch --scene cell --walls --no-sheet

# 从仓库根目录加载指定的 MJCF
python -m modi_mujoco.coarm7.launch coarm7/pedestal/pedestal.xml

# 查看全部启动选项
python -m modi_mujoco.coarm7.launch --help
```

Cell 的桌面高 0.52 m，正面开放。结构梁和桌面始终参与碰撞。`--walls` 只改变透明护板的碰撞设置，`--no-sheet` 只隐藏白色桌垫。工作站尺寸和相机位姿采用仿真配置。

### 选择任务

从表格复制场景名和对应的关键帧。两列分别链接到 [10 个 Pedestal 任务](coarm7/pedestal/task_scenes) 和 [7 个 Cell 任务](coarm7/cell/task_scenes)。同一行的两个场景共用物体和关键帧。

| 任务 | Pedestal 场景名 | Cell 场景名 | 可用任务关键帧 |
|---|---|---|---|
| 方块与放置框 | — | `cell/demo` | `cube`、`drop` |
| 抽屉与柜门 | `pedestal/articulated` | `cell/articulated` | `drawer`、`door` |
| 托盘小球 | `pedestal/balance` | — | `plate` |
| 旋转瓶盖 | `pedestal/bottle` | `cell/bottle` | `cap` |
| 接球 | `pedestal/catch` | — | `catch_ready` |
| 桌面推块 | `pedestal/move_puck` | `cell/move_puck` | `puck`、`goal_a`、`goal_b` |
| 插销与插座 | `pedestal/peg_socket` | `cell/peg_socket` | `peg`、`insert` |
| 单球投掷 | `pedestal/throw` | — | `throw_ready` |
| 五球投掷 | `pedestal/throw_multi` | — | `throw_ready`、`orange`、`red`、`green`、`blue`、`purple` |
| 工具推块 | `pedestal/tool` | `cell/tool` | `stick`、`push`、`finish` |
| 旋转阀门 | `pedestal/valve` | `cell/valve` | `valve` |

```bash
python -m modi_mujoco.coarm7.launch --scene pedestal/catch --keyframe catch_ready
python -m modi_mujoco.coarm7.launch --scene pedestal/balance --keyframe plate
python -m modi_mujoco.coarm7.launch --scene cell/peg_socket --keyframe peg --walls
```

**加载关键帧会重置整个场景**，包括机械臂、物体位姿和速度。若要连续搬运方块，从 `cube` 切到 `drop` 会丢失当前抓取状态。应保持仿真运行，逐步更新 `data.ctrl`。部分姿态提供了中间点，例如 `home → via_cube → cube`。

- **接球** · `catch_ready` 给球设置初速度，让它在约 0.3 秒后经过右夹爪的末端控制点。只加载 `home` 时，球会自然下落。
- **托盘平衡** · 托盘起初放在支架上。`plate` 将右手移到托盘附近，辅助焊接约束默认关闭。若需要固定托盘，应先设置抓取相对位姿，再激活 `plate_to_right_ee`。
- **工具与投掷** · 工具姿态考虑了棒长和方块尺寸。投掷姿态用于接近球。自动平衡、抓取规划和投掷入筐需要另行实现控制策略。

## Python 抓取示例

以下脚本从预设抓取位开始，用左夹爪夹紧一个边长 40 mm、质量 50 g 的自由方块，再抬起左臂。脚本无需图形窗口，抓取依靠指尖接触和摩擦。安装项目后可直接在 Python 中运行。

```python
import mujoco as mj
import numpy as np

from modi_mujoco.coarm7 import JointResolver, scenes
from modi_mujoco.coarm7.launch import initialize_pose

model = mj.MjModel.from_xml_path(scenes()["cell/demo"])
data = mj.MjData(model)
initialize_pose(model, data, "cube")
driver = JointResolver(model)
z0 = data.body("orange_cube").xpos[2]

# 先夹紧，保持其余关节的目标角不变。
target = driver.get_driver(data.qpos, "left")
target[-1] = 0.85536
driver.set_ctrl(data.ctrl, target, "left")
mj.mj_step(model, data, nstep=600)

# 用 0.9 秒逐渐抬起左臂，再保持 0.5 秒。
start = target[0]
for t in np.linspace(0, 1, 900):
    target[0] = start - 0.22 * t
    driver.set_ctrl(data.ctrl, target, "left")
    mj.mj_step(model, data)

mj.mj_step(model, data, nstep=500)
mj.mj_forward(model, data)
height = data.body("orange_cube").xpos[2] - z0
print(f"方块提升了 {height * 1000:.1f} mm")
```

当前模型的回归测试要求提升超过 70 mm。测试逻辑见 [test_demo_lift](tests/test_tasks.py)。

## 控制接口

### 关节状态与动作向量

基础模型有 **26 个关节位置、16 个独立控制量和 10 个夹爪联动约束**。每侧夹爪有 6 个可动关节，其中 5 个跟随主关节。任务物体还会增加 `qpos` 的长度，建议用 [JointResolver](src/modi_mujoco/coarm7/joint_resolver.py) 按名称读写机器人状态。

| `segment` | 向量长度 | 排列顺序 |
|---|---:|---|
| `left` | 8 | 左臂 J1–J7、左夹爪主关节 |
| `right` | 8 | 右臂 J1–J7、右夹爪主关节 |
| `bimanual`（默认） | 16 | 左侧 8 个值，随后右侧 8 个值 |

- `get_driver(data.qpos, segment)` 返回实测关节角的副本。
- `set_ctrl(data.ctrl, values, segment)` 写入执行器目标，调用 `mj_step` 后才会产生运动。
- `set_qpos(data.qpos, values, segment)` 用于重置关节和夹爪从动关节。重置后按控制模式设置目标，再调用 `mj_forward` 更新位姿。

| 控制模式 | J1–J7 输入 | EG2 输入 | 重力响应 |
|---|---|---|---|
| [位置控制](coarm7/components/actuators/position.xml) | 目标角，rad | 0 到 0.85536 rad | 运动连杆带理想重力补偿 |
| [力矩控制](coarm7/components/actuators/effort.xml) | 力矩，N·m | 0 到 0.85536 rad | 初始臂力矩为零，机械臂会下落 |

**夹爪始终使用位置控制**，0 为全开，0.85536 为闭合目标。力矩模式下请勿将 `get_driver` 返回的机械臂角度直接写入 `data.ctrl`。

在 `home` 姿态，肩关节静态重力矩约为 10.64 N·m，超过 URDF 中的 9.9 N·m 限值。位置模式的理想补偿独立于伺服力矩限幅。真机负载能力不能由此推断。增益、阻尼、反射惯量和接触参数均为仿真初值。

### 坐标系、相机与碰撞

使用米、千克、秒、弧度。基座坐标系的 X 向前、Y 向左、Z 向上。左右末端控制点（TCP）分别继承 `L_4C2_ee_link_4` 和 `R_4C2_ee_link_4` 的位姿。

| 查询对象 | 名称 | 适用范围 |
|---|---|---|
| 末端 site | `left_ee_control_point`、`right_ee_control_point` | 所有场景 |
| 腕部相机 | `L_wrist`、`R_wrist` | 所有场景 |
| 外部相机 | `front`、`overview` | 固定立柱、Cell 和任务场景 |
| 工作台相机 | `top`、`workbench` | Cell 和任务场景 |
| 工作站相机 | `cell_head` | Cell 及其任务 |

用下面的代码查看任意场景的关键帧、相机和世界坐标系下的 TCP 位置。把 `cell/demo` 改成其他场景名即可。

```python
import mujoco as mj
from modi_mujoco.coarm7 import scenes
from modi_mujoco.coarm7.launch import initialize_pose

model = mj.MjModel.from_xml_path(scenes()["cell/demo"])
data = mj.MjData(model)
initialize_pose(model, data)
print("关键帧", [model.key(i).name for i in range(model.nkey)])
print("相机", [model.camera(i).name for i in range(model.ncam)])
print("左侧 TCP (m)", data.site("left_ee_control_point").xpos)
```

在查看器的 **Group Enable → Geom groups** 中关闭组 2，打开组 3，可检查机器人碰撞几何。模型使用网格凸包和 SRDF 碰撞过滤，额外排除同一手指四连杆的内部接触，保留跨指、跨臂和环境接触。

## ROS 2

[Python Bridge](src/modi_mujoco/coarm7/ros_bridge.py) 直接连接 MuJoCo 和 ROS 2，无需 MoveIt、ros2_control 或硬件驱动。只运行原生仿真时可跳过本节。

### 准备 Humble 环境

桥接器需要 `rclpy`、`std_msgs`、`sensor_msgs` 和 `rosgraph_msgs`。Ubuntu 22.04 的 ROS 2 Humble 通常使用系统 Python 3.10。如果 Conda 环境使用 Python 3.12，可在仓库根目录用下面的命令为系统 Python 单独准备依赖。已配置 `.ros-humble` 时可跳过。

```bash
conda activate train_robot
python -m pip install --target .ros-humble --only-binary=:all: \
    --python-version 3.10 'mujoco==3.8.1' 'numpy<2'
```

### 运行桥接器

在新终端进入仓库根目录。示例限定本机通信并使用 ROS 域 92。请选用没有真机节点的独立域，所有参与仿真的终端使用相同设置。

```bash
source /opt/ros/humble/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=92
export PYTHONPATH="$PWD/.ros-humble:$PWD/src:$PYTHONPATH"
/usr/bin/python3 -m modi_mujoco.coarm7.ros_bridge --scene cell/demo --headless
```

去掉 `--headless` 可打开查看器。切换到力矩模式用 `--scene effort`。也可通过 [example/ros_bridge.py](example/ros_bridge.py) 启动。

**另开终端检查反馈**，只读取一条关节状态消息。

```bash
source /opt/ros/humble/setup.bash
export ROS_LOCALHOST_ONLY=1 ROS_DOMAIN_ID=92
ros2 topic echo /joint_states --once
```

### 话题约定

将 `SIDE` 替换为 `left` 或 `right`。桥接器根据当前场景选择位置或力矩指令话题，同时接收两侧夹爪指令。

| 方向 | 话题 | 消息与数据 |
|---|---|---|
| 订阅 | `/SIDE_forward_position_controller/commands` | `std_msgs/msg/Float64MultiArray`，7 个关节角，rad |
| 订阅 | `/SIDE_forward_torque_controller/commands` | `std_msgs/msg/Float64MultiArray`，7 个关节力矩，N·m |
| 订阅 | `/SIDE_gripper_position_controller/commands` | `std_msgs/msg/Float64MultiArray`，1 个夹爪角，rad |
| 发布 | `/joint_states` | `sensor_msgs/msg/JointState`，26 个机器人关节的位置、速度和执行器力矩 |
| 发布 | `/clock` | `rosgraph_msgs/msg/Clock`，每个物理步更新 |

各侧保持最后一条有效指令。桥接器拒绝维度错误或含非有限值的指令，并按执行器范围限幅。关节状态默认每仿真秒发布 100 次，用 `--state-rate` 调整。已有时钟源时加 `--no-publish-clock`。

关闭桥接器后，可在配置好上述 `PYTHONPATH` 和隔离域的终端运行 `/usr/bin/python3 tests/ros_loopback.py`。该测试会自行启动仿真进程并发送位置、力矩和夹爪指令。

## 测试与模型更新

### 运行测试

在仓库根目录的 Conda 环境中执行：

```bash
conda activate train_robot
python -m unittest discover -s tests -v
```

| 检查项 | 测试内容 |
|---|---|
| [基础物理](tests/test_simulation.py) | 三种机器人入口、力矩响应、关节映射、双侧夹取并释放 50 mm、60 g 的测试方块 |
| [工作站和任务](tests/test_tasks.py) | 17 个任务的姿态、关节限位、目标位置、碰撞和 Cell 方块提升 |
| [启动器](tests/test_launch.py) | 从仓库外部加载内置场景和自定义 XML |
| [ROS 2 适配](tests/test_ros_bridge.py) | 指令检查、限幅和关节反馈，无需启动 ROS |
| [运动学对照](tests/test_kinematics.py) | 有同级 ROS 描述仓库和 PyYAML 时，对照 URDF 检查连杆位姿、轨迹和夹爪联动 |

任务测试会启用护板碰撞，在每段预设关节路径上采样 101 个姿态，并用正向运动学核对 TCP 目标位置。采样结果仅覆盖这些参考路径，不能保证任意轨迹无碰撞。

### 从机器人描述重新生成 MJCF

仅在更新机器人模型时执行。生成脚本会重写模型组件和基础场景，建议先保存本地修改。默认布局为本仓库与 [modi_coarm7_ros2](https://github.com/modi-robot/modi_coarm7_ros2) 同级。

```bash
python -m pip install -e '.[build-model]'
python tools/build_mjcf.py --source ../modi_coarm7_ros2
python -m unittest discover -s tests -v
```

[转换工具](tools/build_mjcf.py) 读取 Xacro 中的静态 link 和 joint、初始关节配置、SRDF 和 STL。如果几何定义使用宏，请用 `--urdf` 指定展开后的文件。生成后可在 [manifest.json](coarm7/assets/manifest.json) 核对源版本和文件哈希。

### 修改位置速查

| 想修改的内容 | 文件或目录 |
|---|---|
| 场景清单和加载路径 | [scenes.json](coarm7/scenes.json) 和 [Python 路径接口](src/modi_mujoco/coarm7/__init__.py) |
| 机械臂、夹爪、执行器和约束 | [生成工具](tools/build_mjcf.py) → [components](coarm7/components) |
| 地面、灯光和固定相机 | [pedestal/scene_common.xml](coarm7/pedestal/scene_common.xml) |
| 工作站框架、护板和桌面 | [cell/assembly.xml](coarm7/cell/assembly.xml) 和 [tasks/table.xml](coarm7/tasks/table.xml) |
| 共享物体、物理参数和任务关键帧 | [tasks](coarm7/tasks) |
| 启动选项和初始化 | [launch.py](src/modi_mujoco/coarm7/launch.py) |

## 常见问题

**提示 `No module named modi_mujoco` 怎么办？**

先执行 `conda activate train_robot`，再用 `python -m pip show modi-mujoco` 确认安装位置。如果没有找到包，在包含 `pyproject.toml` 的目录执行 `python -m pip install -e .`。

**没有桌面环境怎么运行？**

原生启动器用 `--headless 1000` 指定物理步数，运行完成后退出。ROS 2 桥接器的 `--headless` 不接步数，会持续运行直到按下 Ctrl+C。`--static` 仍然需要图形窗口。

**为什么 `effort` 场景一启动机械臂就下落？**

该场景的机械臂初始力矩为零。只想查看姿态可以加 `--static`，需要保持位置可先使用 `pedestal`，或在力矩模式下接入自己的控制器。

**为什么加载关键帧后没有自动完成任务？**

关键帧提供初始状态。只有部分关键帧还包含初速度，例如 `catch_ready`。抓取、搬运和释放需要随时间更新控制量，可参考 [Python 抓取示例](#python-抓取示例)。

## 许可

本项目采用 [Apache License 2.0](LICENSE)。CoArm7 机器人描述来自 [MODI CoArm7 ROS 2](https://github.com/modi-robot/modi_coarm7_ros2)，部分任务物体和 ROS 2 桥接代码改编自 [OpenArm MuJoCo](https://github.com/enactic/openarm_mujoco)。来源版本、版权和修改说明见 [NOTICE](NOTICE)。
