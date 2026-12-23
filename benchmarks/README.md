# CoArm7 · Gymnasium 任务、训练和回放

[模型与场景](../README.md) · [手动网页](../web/README.md) · [原有 LeRobot 人在环训练](../joint_hil/README.md)

这套入口面向从示范起步的短任务，支持完全关闭示范。每一帧用真实的 MuJoCo 动力学重新计算物体和机械臂。训练时可用仿真专家采集示范，回放过程只加载模型和环境，不读示范轨迹、不调用专家。

## 运行第一个任务

从 MuJoCo 仓库根目录运行。CPU 复现使用 Python 3.12，渲染需要图形驱动。GPU 只加速 PyTorch 网络，MuJoCo 物理仍在 CPU 上运行。请另建环境以免改变 ROS 或 LeRobot 项目的依赖。

~~~bash
conda create -n coarm7_p1 python=3.12 pip -y
conda activate coarm7_p1
python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0
python -m pip install -r benchmarks/requirements.txt '.[rl]'
python -m pip check
coarm7-mujoco list
coarm7-mujoco train --task reach --out runs/reach
coarm7-mujoco play --task reach --checkpoint runs/reach/latest.pt --targets 7
coarm7-mujoco eval --task reach --checkpoint runs/reach/latest.pt --episodes 100 --report runs/reach/test.json
~~~

有窗口时可直接观看。鼠标左键转动视角，右键平移，滚轮缩放。按空格暂停或继续，Home 恢复视角，Esc 关闭窗口。Linux 无桌面且有 EGL 时，使用以下命令写 MP4，输出目录及文件名可以自选。每个视频帧来自仿真渲染，第一帧是 reset 的画面。多局录像会在回合结束后直接复位。

~~~bash
coarm7-mujoco train --task lift --out runs/lift
MUJOCO_GL=egl coarm7-mujoco play --task lift --checkpoint runs/lift/latest.pt \
    --episodes 2 --seed 84000 --width 1200 --height 800 --video runs/lift/demo.mp4
coarm7-mujoco train --task drawer --demo-seed 81140 --bc-steps 4400 --seed 1 --out runs/drawer
coarm7-mujoco play --task drawer --checkpoint runs/drawer/latest.pt
~~~

仅做环境开发时安装 `python -m pip install '.[gym]'`。注册模块不依赖 PyTorch。使用本地 wheel 时，安装对应的 `.whl` 与 [requirements.txt](requirements.txt) 中的依赖。命令支持短名和完整的任务 ID。

~~~python
import gymnasium as gym
import coarm7_mujoco.benchmarks as tasks

with gym.make(tasks.LIFT) as env:
    obs, info = env.reset(seed=84000)
    action = env.action_space.sample()
    obs, reward, terminated, truncated, info = env.step(action)
    print(obs.shape, reward, info["is_success"])
~~~

## 任务定义

| 简称 | Gymnasium 环境 ID | 环境观测 | 关节动作 | 控制频率 |
|---|---|---:|---:|---:|
| reach | MuJoCo-Reach-CoArm7-Bi-v0 | 54 | 14 | 25 Hz |
| lift | MuJoCo-Lift-Cube-CoArm7-Bi-v0 | 60 | 16 | 25 Hz |
| drawer | MuJoCo-Open-Drawer-CoArm7-Bi-v0 | 38 | 8 | 50 Hz |

**双臂到达**　[reach.py](reach.py) 中的 TCP 指两指之间的工具中心。复位时，在关节空间内随机采样，用正运动学计算两只夹爪可达的目标位姿。采样关节角不提供给网络。起始位移各为 13–52 cm。两侧采用镜像坐标共用网络。每侧 27 个数包括 7 个关节相对初始角、7 个角速度、7 个伺服跟踪误差，以及位置差和旋转向量各 3 个数。动作是双臂 14 个关节的目标角增量，上限 0.046 rad，夹爪保持全开。奖励鼓励同时减少位置误差和姿态误差，并扣除用时和动作幅度。检测到接触时失败。两臂必须同时小于 5 cm 和 0.2 rad，连续保持 6 次决策即 0.24 秒。单对目标上限 85 步。多目标回放只更换目标，不重置双臂，`--targets 7` 要连续满足 7 对目标。

**方块举升**　[lift.py](lift.py) 的桌面高 496 mm，橙色方块为 50 mm、60 g 的自由刚体，无吸附约束。随机选左右工作区，初始位置在中心点附近 X ±20 mm、Y ±15 mm，目标中心高度为 629–659 mm。指定工作区和双臂的编码器、速度、跟踪误差、方块相对夹爪的三维坐标、目标相对方块的三维坐标、物体线速度及双指接触标志共同构成输入。右侧场景通过镜像与左侧共用网络。网络输出左右各 7 个关节和 1 个夹爪增量。此任务已提供左右侧标志，未训练网络自行选手。目标框只有视觉标记，不能托住方块。

仅距离小于 60 mm 且同爪两指分别测到大于 0.04 N 的接触力，才计举升和对准进度。成功还要求方块离开桌面、上升超过 75 mm、距目标小于 25 mm、速度低于 55 mm/s，连续 0.24 秒。超时为 4 秒。接触与速度按控制帧采样，未估计所有物理子步的峰值。用 `--arm left` 或 `--arm right` 可单独测试一侧。

**开抽屉**　[drawer.py](drawer.py) 封装原有 [关节级抽屉](../joint_hil/j_drawer.py)，保留关节限速、触碰限制、奖励和右臂停放。抽屉导轨无电机。手腕相机提供把手色带的模拟像素投影。环境返回 38 维状态，当前网络提取 8 个由关节和伺服误差重建的命令、4 个标记坐标。左手必须双指带载拉动超过 130 mm，打开超过 150 mm，松开、撤回并稳定 0.30 秒。超时为 7 秒。非预期接触、穿透超 1.5 mm 或指力超 65 N 会失败。该适配层沿用原始场景，和原 LeRobot SAC 流程独立训练，权重不通用。

## 学习方式与源码

1. [collect.py](collect.py) 默认连续生成 20 局。Reach 每局采集 3 对目标。Lift 与 Drawer 每局一个任务。采集时分别给 Reach 和 Lift 的执行量加入标准差 0.055、0.02 的噪声，让示范包含小偏差后的修正。抽屉默认无噪声。保留全部回合，`label` 是专家建议，`action` 是实际输入。已有数据可用 `--dataset path/to/demos.npz` 复用。
2. [learning.py](learning.py) 用行为克隆拟合动作。抽屉对每局未来十步的动作求平均，遇到回合末尾按零增量补齐，并学习小扰动的修正。预测时不读未来帧。Reach 和 Lift 采用两层 128 单元网络，抽屉使用 256、384、256 单元和层归一化。
3. [train.py](train.py) 用当前网络加探索噪声采样。PPO 用奖励、价值估计和下一帧计算优势，限制新旧策略的概率比，额外保留示范拟合损失。真正终止时后续价值为零，超时可估计末帧价值，均不把下一局的奖励传进来。默认 4 个 CPU 环境，64 步一轮，32 轮共 8,192 条在线转移。配置 `--demos 0` 从随机参数直接训练，完全不调用专家和模仿损失。短测预算不保证纯 PPO 学会任务。
4. [play.py](play.py) 在关闭探索后按新观察逐帧推理，动作经物理伺服和限位执行。评测用固定种子，保留失败和超时。对照 `bc.pt` 与 `latest.pt` 应使用同一批种子。

## 输出和复查

- `config.json` 保存运行配置。`demos.npz` 在本轮录制示范时生成。`metrics.jsonl` 记录每轮平均奖励、各项损失、策略改变量及结束的回合。没有结束回合的轮次不报告成功率。
- `bc.pt` 是行为克隆权重，纯 PPO 使用 `initial.pt`。`latest.pt` 是末轮权重，编号快照默认每 8 轮保存。检查点只供本任务推理及评测，不包含优化器或物理状态。请使用新的训练目录。
- 评测 JSON 包含文件 SHA-256、任务、种子、回报、回合长度、终止指标及超时。分母为请求的完整回合数。系统库、硬件和浮点误差可能改变接触结果。
- 示例使用仿真状态及模拟特征，无真实 RGB 识别或真机成功率数据。网页为单独的手动练习。请勿用网页达标提示替代网络评测。

任务设计参考 [OpenArm 任务说明](https://github.com/enactic/openarm_isaac_lab/tree/cec6b0e17b2be6eebc65bd7063b99c5ba192e87b) 和 [Gymnasium 接口](https://gymnasium.farama.org/api/env/)。模型、任务 ID、随机范围和奖励按 CoArm7 单独实现。
