# CoArm7 流水线训练

从仓库根目录使用独立的 Python 3.12 环境。MuJoCo 3.8.1 在 CPU 上积分，PyTorch 可在 CPU 或 GPU 上更新 PPO。机器人初值由 [data/starts.json](data/starts.json) 提供。PPO 实现在 [ball_ppo.py](ball_ppo.py)，无需其他仓库。

~~~bash
python -m pip install -r line/requirements.txt
python line/probe.py
python line/train.py --device cpu --count 16 --threads 2 --horizon 16 --iterations 1 --out var/mjline/smoke
~~~

`probe.py` 使用预先计算的 [机械动作](data/demo.json) 检查接触和装配条件。该文件只供物理验证使用。上面最后一条命令进行一次小批量更新，仅用于检查训练链路。

## PPO 与独立评估

以下参数是可调整的示例。开始训练前确认 CUDA 版 PyTorch 能访问所选设备。每次训练或评估都使用新的输出目录。

~~~bash
python line/train.py --device cuda:0 --count 256 --threads 8 --iterations 1500 --out var/mjline/ppo
python line/eval.py --device cuda:0 --threads 4 --count 128 --seed 80321 \
  --weights var/mjline/ppo/latest.pt --out var/mjline/eval
~~~

- [model.py](model.py) 建立自由工件、可移动带面和五个独立碰撞体围成的空槽。积分步长 1 ms，每 18 步决策。手指依靠摩擦和接触夹持。模拟工件不含卡扣与电连接。
- [env.py](env.py) 构造 88 维观测，含 16 个位置、16 个速度、16 个目标误差、16 个上一步动作和 24 个理想双腕投影特征。网络输出 14 路关节和 2 路夹爪增量。投影由仿真真值合成，未考虑遮挡和误检。
- [train.py](train.py) 在上述 256 个环境中使用 224 个训练环境与 32 个在线试跑环境。部分训练开局从取件、交接、装配等中间状态开始。抓取、离带、双手接触、右手独持、对准、落底、松爪后稳定分别设阶段奖励，另计进度及动作、压力惩罚。
- `config.json` 记录训练参数，`metrics.jsonl` 记录每轮统计。`initial.pt`、`latest.pt`、`iter_*.pt` 分别保存初始、最近、定期快照。在训练目录创建 `STOP` 可结束当前轮并保存。恢复用 `--checkpoint` 指定权重和新的 `--out`。
- [eval.py](eval.py) 对固定权重关闭探索，从来料开局统计首回合。`summary.json` 的 `reached` 是各阶段到达次数，最后一项为全流程完成次数。`sample.json` 仅代表一次试验。训练期间可另开进程执行 `python line/watch_eval.py var/mjline/ppo --out var/mjline/watch --threads 4`。

[交接实验](TRANSFER.md) 说明纯 PPO 与辅助伺服的区别。[人在环流程](HIL_SERL.md) 说明如何录制专家示范和运行 LeRobot SAC。
