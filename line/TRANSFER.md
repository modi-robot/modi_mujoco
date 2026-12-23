# 传送带双臂交接

从来料开局到右手稳定独持、左手退开。本测试没有考核插槽装配。使用 [流水线环境](README.md) 训练得到的检查点。可从已有 PPO 继续训练交接课程。

~~~bash
python line/train.py --bridge --checkpoint var/mjline/ppo/latest.pt \
  --iterations 500 --count 128 --out var/mjline/bridge
python line/verify_transfer.py --device cpu --threads 6 --seed 40887 --count 128 \
  --weights var/mjline/bridge/latest.pt --out var/mjline/transfer
python line/audit_transfer.py var/mjline/transfer
~~~

- [重置逻辑](bridge_reset.py) 用逆运动学构造不同交接开局。[课程训练](bridge_env.py) 增加接近、对准、独持和卸力阶段的引导。训练摘要中的中间开局进度不能计作完整的来料成功率。
- [独立评估](verify_transfer.py) 默认纯策略。加入 `--assist` 并改用新输出目录，可以比较 [腕部伺服](wrist_servo.py) 辅助的混合控制。辅助模式在最后对齐与松爪阶段使用视觉几何和雅可比逆解，需分开报告。腕部测量使用理想二维投影。
- 交接检查双爪夹稳、左爪脱离和右爪独持 6 个决策周期。严格验证另检查抬起时初距超过 180 mm、随后连续 84 个周期右手持稳且工件底边高于带面 21 mm、末尾左爪退出超过 40 mm。`audit_transfer.py` 根据保存的动作重算接触。
- [采样程序](collect_lifts.py) 可建立抬起后的初始状态库，供 [强化稳定性分支](steady_env.py) 使用。额外的 `--lifts` 参数配合 `--bridge` 开启该分支。
