# CoArm7 双臂传送带装配与人在环训练

## 交互窗口

在本地图形桌面点击标题为 CoArm7 | LeRobot • HIL-SERL 的窗口。左侧是仿真全景，右上是观察近景。它们仅供人观看。上方显示谁在控制，底部显示进度。右下的成功次数只统计无人接管的成功，含接管的成功另存 assisted_success。

| 按键 | 功能 |
|---|---|
| V | 训练面板与纯仿真全景之间切换。全景下暂停或接管仍会显示提示 |
| 鼠标左键拖动、右键拖动、滚轮 | 在全景画面内旋转、平移、缩放视角。操作不发送关节指令 |
| Home | 恢复初始视角，保留正在进行的回合 |
| Tab | 接管或交还。松开方向键会保持当前目标。不会因一段时间无输入而自动交还 |
| 空格 | 暂停或继续物理仿真。暂停时仍可切换接管、手臂和控制模式 |
| Z / X | 选左臂或右臂 |
| W / S，A / D，Q / E | 沿基座坐标前后、左右、上下移动 |
| U / J，I / K，O / L | 分别绕基座 X、Y、Z 轴旋转 |
| F / G | 张开或合拢选中夹爪 |
| Shift | 按住降低至四分之一速度 |
| M，1 至 7，← / → | 切换关节模式、选关节、反向或正向转动 |
| R | 重置当前回合，保持当前接管状态 |
| Esc | 关闭交互窗口，后台学习器消耗完队列后等待 |

右手拿到内存条后，如果发现一端先碰插槽，可以先暂停，再按 Tab 接管并按 X 选择右臂。继续仿真后微调，先卸掉卡住时的接触力，确认两端对齐再试插入。松开按键时物理仿真仍在推进。需要观察时用空格暂停。发生掉落或严重倾斜时该回合仍会正常结束。这里的力取自仿真指垫接触传感器，不能用作实机安全限值。

## 画面与成功率

直播和评测回放共用 [line_scene.xml](../assets/line_scene.xml) 中的棋盘格地面、灯光和默认相机。双臂、夹爪和内存条按仿真状态显示。地面及机架是展示用几何体，训练中的带面、工件和插槽碰撞体由 [model.py](model.py) 建立。调整视角不改变策略输入或奖励。

直播显示当前采样过程，包括探索、失败和人工接管。固定权重评测停用探索与人工接管，按达到各关卡的回合数统计。每批评测只保存一个代表回合，优先取进度最远的，再优先选择后段左手无重触、两端水平误差更小的回合。带评测信息的视频标明选段及全程完成数。比较两个模型时应使用相同开局，查看各自的 summary.json。不能将两个模型重复测试的相同开局合并为更多独立样本。

## 数据和模型

工作目录为仓库根目录。仿真每 1 ms 积分一次，每 18 ms 接受一组新的 16 路指令。动作顺序为左臂 J1 至 J7 和左夹爪，再是右臂 J1 至 J7 和右夹爪。每个动作是归一化的位置目标增量，仿真统一做电机速度、目标差和关节限位裁剪。

1. expert_record.py 使用独立仿真专家重新生成 20 个完整回合。每个回合从运动的传送带开局，到松开后稳定结束。额外 70 个控制步仅用于验证。export_experts.py 导出 LeRobot v3.0 数据集。专家控制器只用于离线数据采集。
2. hil_learner.py 从 var/mjline/expert_lerobot20 读取明确的下一个状态，避免跨回合串联。先用行为克隆让策略在示范状态上拟合专家动作。hil_sac.py 使用 LeRobot 0.7.1 GaussianActorPolicy、SACAlgorithm、ReplayBuffer 和 OnlineOfflineMixer。训练使用两个 Q 网络、目标网络和自动温度调节，给动作网络增加示范误差与已学策略的偏离惩罚。当前训练用 128 条在线和 128 条离线转移组成一个批次。为适配同机双臂仿真，采样进程和学习进程用本地原子文件队列通信。
3. hil_actor.py 的自主阶段仅用神经网络和小幅探索噪声，接管后用实际键盘指令替换。人工模式下雅可比只用于把操作者指定的方向转换为关节速度。所有实际执行的动作进入在线缓冲区。人工有方向输入的帧额外进入示范缓冲区和纠偏缓冲区，暂停时不写入。静止的接管帧保留 manual 标志，避免大量静止帧挤占纠偏样本。policy_action 供对照，训练取 action。学习器支持用参考网络约束策略更新。该参考只在学习器里使用。每回合开始与交还时加载最近发布的权重。
4. 输入是 16 个电机位置、16 个速度、16 个控制目标与实际的差、16 个上一步动作、24 个腕部二维特征，共 88 维。每只腕部观察两个夹取点和两个槽端点的二维投影及可见标志。投影由仿真合成，尚未模拟遮挡、误检和实机标定误差。没有给动作网络传入目标三维真值。真实几何和接触用于算奖励及验收。仿真内存条和插槽均为简化模型，不含真实触点、锁扣或电气测试。
5. hil_eval.py 每 2,500 次更新固定权重，从 32 个移动带开局独立测试。屏蔽键盘和探索噪声。reached 依次统计夹稳、离带、两爪同时夹稳、右手独持、对准、落底、双手松开后稳定。右手独持判据为连续 6 个控制步。对准需连续 3 个控制步两端最大水平偏差小于 3.8 mm，倾斜高度差小于 4 mm，并在规定高度范围。落底与释放还需满足支撑力、姿态及速度判据。单次最小水平距离不等于成功。
6. actor.json 与 learner.json 是实时统计。online 归档含接管标志的实际动作。episodes.jsonl 按回合保存进度和峰值，训练时与受过人工辅助的结果分开看。hil01_eval/results.jsonl 是独立评测。评测示例会保存 sample.json、audit.npz 和 contacts.json，重新积分检查碰撞与左手重触。只有成功且通过复算的回合才自动输出 verified.mp4。未通过时可能仍有用于分析的失败回合。

## 生成示范

使用单独的 Python 3.12 训练环境。从仓库根目录执行。首先完成 [PPO 训练](README.md) 和 [交接训练](TRANSFER.md)，并评估模型是否可以稳定地夹持和递送。再按 [LeRobot 依赖与短测](../joint_hil/README.md) 切换到独立 HIL 环境。仓库未附专家使用的 PPO 权重或伺服参数。下面给出独立专家参数搜索、数据录制和导出的示例。搜索轮数、权重和任务成功率会影响能否采集到 20 条完整示范。

~~~bash
python -m pip install -r requirements-hil.txt
WEIGHTS=var/mjline/bridge/latest.pt
python line/fit_assembly.py --device cpu --weights "$WEIGHTS" --count 24 --repeats 3 --rounds 10 --out var/mjline/controller
python line/expert_record.py --weights "$WEIGHTS" --config var/mjline/controller/model.json
python line/export_experts.py
~~~

## 启动和恢复

分别打开三个终端。先运行学习器，等生成 latest.pt 后启动采样窗口和独立评测。窗口需图形桌面、中文字体与 OpenGL。自动视频导出需要 EGL、FFmpeg 和 libx264。

~~~bash
python line/hil_learner.py --out var/mjline/hil01 --device cuda:0
python line/hil_actor.py --out var/mjline/hil01
python line/hil_eval.py --run var/mjline/hil01 --out var/mjline/hil01_eval --count 32 --threads 5
~~~

默认训练上限为 200,000 次 SAC 更新。关闭窗口、等学习器读完队列后，可在运行目录创建 STOP 提前结束。恢复时确认旧进程已退出，移走 STOP 和 finished.json 标志后使用原目录。此实现采用本地进程和文件队列，官方工作流见 [LeRobot HIL-SERL](https://huggingface.co/docs/lerobot/main/en/hilserl)。
