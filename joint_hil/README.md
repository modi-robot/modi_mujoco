# CoArm7 关节级 MuJoCo 训练

在本仓库根目录激活单独的 Python 3.12 训练环境。需要可用的 CUDA 版 PyTorch。仿真动力学和策略采样在 CPU 上运行，SAC 梯度更新使用第一张可见 GPU。进程通过单机文件队列通信。

## 安装和短测

建议新建独立环境，避免更改正在运行的实验。使用公开发行的 LeRobot 0.7.1 时，直接复用流水线 PPO 的 PyTorch 2.7.1 会在导入 Praxis 时遇到不支持的编译选项。这里单独固定 PyTorch 2.11.0 和 TorchVision 0.26.0，无需手工修改第三方库。

~~~bash
conda create -n coarm7_hil python=3.12 pip -y
conda activate coarm7_hil
python -m pip install -r requirements-hil.txt
python -m pip check
python examples/check_hil.py
python -c 'import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())'
~~~

短测在 CPU 上对三个任务各采一小批专家和策略数据，混合后各做一次 SAC 更新，检查损失有限且策略参数确实发生变化。不会写入正式训练目录。仅在 CPU 上做短测时，可在安装依赖前先执行 `python -m pip install --index-url https://download.pytorch.org/whl/cpu torch==2.11.0 torchvision==0.26.0`。正式采集和训练请在独立 GPU 环境确认上方最后一行显示 CUDA 可用，按驱动选择对应的 PyTorch 构建。不要用 CPU 短测成绩推断训练效果。

## 训练链路

| 步骤 | 文件 | 执行内容 |
|---|---|---|
| 搭建场景 | j_sorter.py、j_drawer.py、j_balance.py | 加载 CoArm7 的模型和接触几何。step 只接受网络或操作者的电机目标，不运行逆运动学或专家轨迹 |
| 录制与读回 | prepare.py、上级 showcase/collect.py | 用每个环境内独立的 expert 函数采集连续 20 局。导出 LeRobot 数据，逐条回读动作、奖励、下一帧、终止标记。未完成的批次不用于预训练 |
| 模仿初始化 | prepare.py、warmstart_drawer.py | 每项从随机参数启动。分拣与平衡学习示范动作 6000 步。抽屉执行 4400 步预训练，监督标签取各自回合内未来 10 步电机命令的平均变化量，对命令扰动学习纠偏。回合末不足十步的窗口保持末端目标，绝不跨回合 |
| 采样 | sampler.py、joint.py | 每回合读取 latest.pt，动作来自网络均值与探索噪声。一局一个包，保留网络提议与执行值。未联网调用任何外部策略。自动禁用 expert |
| 强化学习 | learner.py、上级 line/hil_sac.py | 每个任务分别运行 LeRobot SAC，混合 128 条在线和 128 条离线转移。每个新转移最多允许一次完整更新。双 Q 用真实奖励、下一帧及目标 Q 更新。策略兼顾 SAC 目标和逐渐减弱的示范约束。抽屉的行为约束参照平滑模仿网络，双 Q 始终读取每一帧实际执行的动作 |
| 人工干预 | manual.py、上级 showcase/panel.py | 实时运行当前权重的独立可接管回合。仅操作员按键产生的纠偏会写入 inbox，学习器把它同时存入在线、离线和专用纠偏缓冲。窗口关闭不影响其余进程 |
| 评测 | test_policy.py | 对模仿初始化和此后每 2500 次更新的策略评测 32 局。满 20 万次后锁定 80 个快照中验证成功次数最高者，同分按平均回报、较早轮次选择。独立测试同一批 100 局，对照模仿、最佳 SAC、末次 SAC，不用测试结果选模 |
| 验证 | verify_run.py | 从初始状态重新仿真，检查优化器、权重变化及动作记录 |

## 任务和观测

- 动态分拣每 40 ms 给出 16 维关节和双爪增量。带速 27 至 49 mm/s，工件 X 初始位置 322 至 364 mm，Y 在对应输送线中心左右 14 mm 内随机。网络读关节、电机误差、双腕理想像素、颜色、像素变化、上一动作。必须两件均夹稳、抬高、释放到正确颜色的筐中，并稳定 0.68 秒。
- 抽屉每 20 ms 输出左臂七关节与单爪的 8 维增量。右臂停放。随机改变初始手位、柜体位置、抽屉开度、阻尼和摩擦。网络读关节、伺服误差、两个把手标记的腕部投影及上一动作。每 1 ms 检查接触。必须双指带载拖动超过 130 mm，最终开度超过 150 mm，松爪抬手后稳定 0.30 秒。出现非预期碰撞、过大压入或过大指力会终止失败。
- 平衡每 25 ms 给出 16 个相对复位姿态的关节和夹爪目标，经统一低通和限速执行。两爪开始在把手两侧张开，托盘置于支架上，无焊接、无抓附约束。网络读球相对于盘面的理想二维像素及差分速度、关节正解算出的平均腕高、平均夹爪开度及上一动作。需四指持盘，离架抬高超过 40 mm，盘面倾角小于 0.1 rad，球贴盘、离中心小于 42 mm 且速度低于 35 mm/s，按控制周期连续达标 1.2 秒。每局只奖励最长连续稳定时间的增长。

三项物理积分步长均为 1 ms。各策略仅取能由相机、编码器或自身命令获得的特征。当前二维测量由仿真投影合成，没有训练 RGB 检测网络，也未模拟所有遮挡和光照误差。奖励和验收可读仿真真值。分拣与平衡的正式验证指标在控制时刻读取，无法代表每个物理子步的最大接触力。

## 人在环与可复查文件

Joint HIL-SERL 窗口按 1、2、3 选择任务，Tab 接管或交还，空格暂停，Z、X 选臂，Shift 精细控制，退格重开。Q/A、W/S、E/D、R/F、U/J、I/K、O/L 依次增减 J1 至 J7，P 和分号键控制夹爪合拢和张开。已完成训练时窗口为预览，未按键不计作人工干预。

每个任务的 demonstrations 和 lerobot 保存同一组 20 条专家数据，demo.json 记载 81140 至 81159 的各回合。在线种子从 300001 递增，验证种子为 910000 至 910031，最终测试为 950000 至 950099。示范数据来自仿真专家，不代表人工录制。

random.pt 和 bc.pt 是随机初始化和模仿初始化。train.pt 保存优化器、策略、价值网络、目标网络和随机数状态。online 和 human 分开归档，episodes.jsonl 记录自主回合。metrics.jsonl 每百次更新记录优化指标。eval/results.jsonl 是固定验证序列。final/selection.json 在测试前记录选模决定。停止实验写入该任务的 STOP 文件。

## 重现实验

从仓库根目录设置 JH 和 RUNS，首次运行应使用新的绝对输出目录。下列命令以分拣任务为例，替换为 drawer 或 balance 可复现其他任务。分开进程运行时，先等 prepare 结束，learner 发布 status.json 后再启动 actor。每个任务一个 learner 和一个 actor，使用不同输出目录隔离任务。

~~~bash
python -m pip install -r requirements-hil.txt
JH="$PWD/joint_hil"
RUNS="$PWD/var/joint_hil/replica"
task=sorter
bash "$JH/launch.sh" "$RUNS" prepare "$task"
bash "$JH/launch.sh" "$RUNS" learner "$task" &
learner_pid=$!
until test -s "$RUNS/$task/status.json"; do
  kill -0 "$learner_pid" || break
  sleep 1
done
test -s "$RUNS/$task/status.json" || exit 1
bash "$JH/launch.sh" "$RUNS" actor "$task" &
bash "$JH/launch.sh" "$RUNS" evaluate "$task" &
~~~

在图形桌面上用 bash "$JH/launch.sh" "$RUNS" panel joint 打开纠偏面板。断点恢复沿用原目录及相同版本的环境源码，确认上一组进程已退出并移走主动停止标志，再依次启动 learner、actor、evaluate。异步采样和人工接管可能使重复实验的结果不同。

## 检查结果

各进程日志在 RUNS/logs。以下命令沿用上面的变量，单任务接触复核需已有验证快照，完整复核需各任务均完成验证。最终对比在每个任务的 final/comparison.json。

~~~bash
export PYTHONPATH="$JH:$JH/../showcase:$JH/../line"
python "$JH/progress.py" "$RUNS"
python "$JH/contact_audit.py" "$RUNS/$task" --smoke
python "$JH/verify_run.py" "$RUNS"
# 最终独立测试结束后
python "$JH/verify_run.py" "$RUNS" --final best
python "$JH/verify_run.py" "$RUNS" --final last
python "$JH/contact_audit.py" "$RUNS/$task"
~~~
