# CoArm7 MuJoCo

在 MuJoCo 中运行 CoArm7 双臂与两只 4C2 夹爪。默认场景包含支架、棋盘格地面、关节位置伺服、夹爪联动和接触碰撞。模型源自 [coarm7_description](https://github.com/modi-robot/modi_coarm7_ros2/tree/main/coarm7_description)，生成的 MJCF 和网格随 Python 包分发。

[离线网页](web/README.md) · [Gymnasium 任务与训练](benchmarks/README.md) · [人在环 SAC](joint_hil/README.md) · [资源来源](NOTICE)

| 双臂连续到达 | 左右手分别举起方块 | 左手开抽屉 |
|---|---|---|
| ![连续到达](media/reach.gif) | ![方块举升](media/lift.gif) | ![左臂开抽屉](media/drawer.gif) |

上图为本项目实际训练后在 MuJoCo 的网络回放。每个任务使用 20 条模拟专家示范、行为克隆和在线 PPO。按控制周期记录视频后缩小为动图。网页使用手动模式，操作和评测独立。

## 浏览器操作

分发包中的 `CoArm7-Playground.html` 可用新版桌面浏览器直接打开，无需本地服务。只拿到源码时执行 `python3 web/build.py`，首次构建下载校验过的依赖，生成 `web/dist/index.html`。可在断网时直接打开生成文件。

![浏览器中的 CoArm7 双臂控制台](media/web.png)

## 获取源码

```bash
git clone https://github.com/modi-robot/modi_mujoco.git modi_coarm7_mujoco
cd modi_coarm7_mujoco
```

## 第一次运行

以下命令从本仓库根目录执行。推荐在 Linux 上使用 Python 3.10 或更高版本的独立环境。普通演示只需 MuJoCo 和 NumPy，不需要 ROS、Isaac Sim、PyTorch、训练数据或 NVIDIA 显卡。

~~~bash
conda create -n coarm7_mujoco python=3.10 pip
conda activate coarm7_mujoco
python -m pip install .
coarm7-mujoco-launch --headless --steps 100
~~~

默认模型以 1 ms 为一个物理步。100 步后应显示以下数据。

~~~json
{"steps": 100, "seconds": 0.1, "joints": 26, "actuators": 16, "mimic": 10, "contacts": 0}
~~~

有桌面和 OpenGL 时执行 `coarm7-mujoco-launch` 打开 MuJoCo 原生窗口。右侧 **Control** 面板可调节电机目标，空格暂停或继续。初始位姿保持静止。没有显示服务时使用 `--headless`。这里的 0.1 秒是仿真时间。

### 在其他机器离线安装

在与目标机的系统、架构、Python 版本一致的联网环境中构建本地 wheel 和依赖，然后复制整个 `wheelhouse` 目录。仅构建本项目可加 `--no-deps`，此时需提前安装兼容的依赖。

~~~bash
python -m pip wheel . --wheel-dir ../wheelhouse
# 在目标机中运行，目录位置按实际情况修改
python -m pip install --no-index --find-links ../wheelhouse modi-coarm7-mujoco
coarm7-mujoco-launch --headless --steps 100
~~~

## 用 Python 控制双爪

~~~python
from coarm7_mujoco import CoArm7, scene_path

sim = CoArm7(scene_path())
targets = sim.data.ctrl.copy()
for side in "LR":
    targets[sim.drives.index(f"{side}_4C2_r_1_joint")] = 0.4
if not sim.command(sim.drives, targets):
    raise ValueError("目标帧无效")
sim.step(1000)
positions, velocities = sim.feedback()
print(dict(zip(sim.joints, positions)))
~~~

14 个臂关节加 2 个夹爪主关节共 16 路驱动，另有 10 个从动关节。`command` 要求整帧、关节名无重名、每项均为有限数，超出限位的目标会被裁剪。`feedback` 返回积分后的全部 26 个位置和速度。角度和角速度单位分别为 rad 和 rad/s。在源码目录运行 `python examples/grippers.py` 可查看两爪闭合、张开的反馈。

## 选择安装方式

| 用途 | 依赖 | 入口 |
|---|---|---|
| 独立物理仿真和查看 | `python -m pip install .` | `coarm7-mujoco-launch` |
| ROS 2 Humble、模型生成和一致性测试 | `requirements.txt` 固定 MuJoCo 3.3.7，另备对应 ROS 源码 | `ros2/bridge.py`、`viewer.py`、`tools/build_mjcf.py` |
| Gymnasium 双臂到达、方块、抽屉 | `python -m pip install '.[rl]'`，独立 Python 3.12 | [训练、回放和评测](benchmarks/README.md) |
| 传送带 PPO | 源码和 `line/requirements.txt`，MuJoCo 3.8.1 | [训练与评估](line/README.md) |
| LeRobot 示范、SAC、人工接管 | 源码和 `requirements-hil.txt`，建议 Linux、Python 3.12、支持 CUDA 的 PyTorch | [关节级任务](joint_hil/README.md)、[任务空间示例](showcase/README.md)、[装配](line/HIL_SERL.md) |

**ROS 和训练请使用独立环境。** 训练需要新版接触传感器。wheel 包含独立场景和三个 Gymnasium 任务。ROS、原有 LeRobot 训练、流水线、网页构建和测试请使用源码。训练所需的 PPO、初始姿态和物理验证指令已收录在 `line/ball_ppo.py` 和 `line/data/`，无需检出 Isaac 仓库。网络权重和示范数据随独立实验包提供，源码仓库保留预览动图。

## ROS 2 与 RViz

把本仓库和支持 `coarm7_sim_hardware` 的 `modi_coarm7_ros2` 放在同一个工作区的 `src/` 下。安装 ROS 侧所需依赖后，从工作区根目录执行。请确保桥接脚本所用的 ROS Python 可以导入 `mujoco` 和 `numpy`。

~~~bash
source /opt/ros/humble/setup.bash
python3 -m pip install -r src/modi_coarm7_mujoco/requirements.txt
colcon build --packages-up-to coarm7_mujoco coarm7_sim_hardware coarm7_bringup
source install/setup.bash
ros2 launch coarm7_bringup sim.launch.py engine:=mujoco teleop:=true
~~~

RViz 中的交互标记向控制链发送目标。桥接进程订阅 `/coarm7/mujoco/command`，执行仿真后向 `/coarm7/mujoco/state` 发布反馈。ROS 查看器只读状态。选择 `teleop:=false` 可切换至 MoveIt 规划模式，需安装对应的 MoveIt 配置。独立 CLI 与 ROS 进程各自持有仿真状态，观察 RViz 动作时请使用启动文件自带的窗口。

## 源码、测试与边界

- [场景入口](scenes/pedestal.xml) 引用 [双臂模型](assets/robot.xml) 以及 `assets/components/` 下的碰撞过滤、夹爪联动和位置控制定义。`assets/line_scene.xml` 提供训练展示所用光照和背景。
- 执行 `python -m unittest discover -s tests -v` 检查已安装的包、驱动和场景。工作区缺少同级 ROS 描述时，四项跨仓库测试会跳过。重新生成模型见 [贡献说明](CONTRIBUTING.md)。
- Reach、Lift 可读取三维相对状态，抽屉使用模拟投影。奖励和验收可读取物体真值。尚未验证真实视觉检测、遮挡或实际机械臂的控制表现。仿真伺服增益和接触力未经实机标定。
- 训练脚本会校验部分文件与检查点的摘要。旧版运行目录可能因环境源码变化而拒绝加载，建议在本版中使用新目录录制、训练和评测。

许可与来源见 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。
