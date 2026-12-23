# 参与开发

默认从本仓库根目录运行。仅修改本地代码、验证变更无需外部服务。请在提交前检查差异，排除个人配置、凭据、训练输出、模型权重和视频。

## 验证安装包

~~~bash
python -m pip install -r requirements.txt
python -m pip wheel --no-deps . -w dist
python -m pip install --no-deps --force-reinstall dist/modi_coarm7_mujoco-*.whl
coarm7-mujoco-launch --headless --steps 100
python examples/grippers.py
python -m unittest discover -s tests -v
~~~

`tests/test_standalone.py` 验证静止、关节指令、双爪反馈和命令行。`tests/test_scenes.py` 只做传送带建模、交接初态及六个短任务的重置与单步检查。完整策略训练需要独立环境。CI 仅构建和测试，不上传制品。

## 模型变更

机器人尺寸、安装关系、关节轴和限位以 ROS 侧描述为准。将对应版本的 `modi_coarm7_ros2` 与本仓库并排放置，保留 `coarm7_description` 和 `coarm7_moveit_config`。运行生成器会覆盖本仓库的 MJCF、组件和部分网格，建议使用干净的工作树。

~~~bash
python tools/build_mjcf.py --ros ../modi_coarm7_ros2
python tests/test_model.py -v
~~~

模型一致性测试检查初态、全部连杆的正运动学、双臂轨迹和单侧夹爪受阻。确认四项都执行。自定义展开的 URDF 可通过 `--urdf` 指定。检查 `assets/meshes/manifest.json`、网格来源与许可，并重新构建 wheel 后复测。电机盖材质的生成参数位于 `tools/motor_caps.json`。

## 修改任务

说明动作空间、输入来源、奖励、终止条件和示范生成方式。分开统计人工接管、独立策略和混合控制。报告固定权重、随机种子、回合总数及失败情况。记录版本差异时保留原始校验，避免把使用不同环境源码的模型当作同一次实验。
