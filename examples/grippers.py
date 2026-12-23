"""Move both grippers in the standalone model, without ROS or a GUI."""
from coarm7_mujoco import CoArm7, scene_path


sim = CoArm7(scene_path())
home = sim.data.ctrl.copy()
names = [f"{side}_4C2_r_1_joint" for side in "LR"]
for target in (0.4, 0.0):
    positions = home.copy()
    for name in names:
        positions[sim.drives.index(name)] = target
    if not sim.command(sim.drives, positions):
        raise RuntimeError("Invalid position command")
    sim.step(1000)
    print(f"target={target:.3f} rad", {name: round(float(sim.data.joint(name).qpos[0]), 4)
                                       for name in names})
