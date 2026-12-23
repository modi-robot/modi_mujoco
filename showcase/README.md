# CoArm7 任务空间训练

此目录使用较低维的动作，目标为分拣、抽屉和平衡。需要直接控制各关节时使用 [joint_hil](../joint_hil/README.md)。每个任务用独立专家在仿真中生成 20 条连续示范并回读 LeRobot 数据，随后进行行为克隆预训练和 SAC 在线更新。训练使用 LeRobot 的 GaussianActorPolicy、ReplayBuffer、OnlineOfflineMixer 和 SACAlgorithm。人工纠偏是可选项。

## 具体学了哪些动作

- **分拣**。两条传送带各来一个工件，红蓝位置随机交换，左右各有一红一蓝两只筐。带速 31 至 41 mm/s。初始纵向位置与速度相关，拦截点附近加约 ±4 mm 的纵向扰动和 ±2.5 mm 的横向扰动。每只手有 XYZ 速度和夹爪速度，合计 8 维动作，控制周期 40 ms。观测是关节正解、上次命令、理想腕部二维目标投影与颜色。用接近、双指夹持、抬高、入筐和释放的进度计分。两件均进入正确筐，释放且低速稳定 0.68 s 才算成功。工件靠接触和摩擦移动。每局两件，未测试连续多批来料。
- **抽屉**。左手在固定竖直平面执行前后、上下、开合三个速度动作，右臂停放。每 25 ms 使用关节、控制目标、滤波动作及模拟侧视相机的把手横向像素。滑轨带摩擦和阻尼，起始开度在 0 至 18 mm 之间。双指接触连续 3 步，双指夹住时相对初始位移曾超过 130 mm，开度超过 150 mm，松爪抬起并稳定 0.20 s。
- **平衡球**。双夹爪通过 MuJoCo 的两个固定约束预握托盘把手，策略每 25 ms 输出两个倾角指令。逆运动学同时驱动双臂。球是有摩擦和重力的自由刚体。输入是理想校正图像中球心的二维像素偏移、差分速度和已命令倾角。奖励鼓励球接近中心、低速停稳并限制动作突变。球心距目标小于 42 mm、球速小于 35 mm/s、贴合盘面连续 1.2 s 才成功。未学习拿起托盘。

这三项均没有使用真实 RGB 图像识别。图像特征由仿真几何投影生成，尚未引入遮挡、检测误差及标定漂移。机械臂沿用 CoArm7 模型。底层 rig.py 解算关节目标，网络控制任务空间指令。示范函数只在 collect.py 中调用。评测开始后如果尝试调取专家函数会抛出异常。仿真训练没有验证实机安全或跨环境泛化。

## 运行

从源码仓库根目录激活独立的 Python 3.12 训练环境。以下用分拣举例。抽屉或平衡可将 sorter 换为 drawer 或 balance。训练默认在 cuda:0 上运行，使用新的空输出目录。

~~~bash
python -m pip install -r requirements-hil.txt
BASE="$PWD/var/showcase"
cd showcase
TASK=sorter
python collect.py "$TASK" "$BASE/$TASK"
python learn.py "$BASE/$TASK/sac"
python online.py "$BASE/$TASK/sac"
python evaluate.py "$BASE/$TASK/sac" --count 100 --seed 945300
~~~

评估默认从预先验证过的快照中选择，结果在 evaluation/report.json。抽屉可在 learn.py 使用 --grip --floor .15 --bc 6500。不要将不同动作维度的检查点混用。

## 人在环

三个任务都生成检查点后，可从窗口选择任务并接管。需要图形桌面、支持 OpenGL 的环境和 Noto Sans CJK 字体。

~~~bash
python panel.py --runs "$BASE/sorter/sac" "$BASE/drawer/sac" "$BASE/balance/sac"
~~~

1、2、3 切换任务，Tab 接管或交还，空格暂停，退格重开，Shift 微动，V 全景，Home 还原相机。录制的人工纠偏需要学习进程实际读取才能改变权重。使用 online.py --listen 等待新包，已有训练目录恢复时加 --resume。每个目录只启动一份学习器。在对应目录创建 STOP 文件可停止学习器。film.py 用于导出已评估的轨迹，需要支持 NVENC 的 FFmpeg。
