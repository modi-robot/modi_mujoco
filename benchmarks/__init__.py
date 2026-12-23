"""Import this module once before gymnasium.make(). No PyTorch needed for physics."""
import gymnasium as gym

REACH = "MuJoCo-Reach-CoArm7-Bi-v0"
LIFT = "MuJoCo-Lift-Cube-CoArm7-Bi-v0"
DRAWER = "MuJoCo-Open-Drawer-CoArm7-Bi-v0"
TASKS = {"reach": REACH, "lift": LIFT, "drawer": DRAWER}


def register():
    for task, entry in ((REACH, "reach:ReachEnv"), (LIFT, "lift:LiftEnv"),
                        (DRAWER, "drawer:DrawerEnv")):
        target = f"{__name__}.{entry}"
        if task not in gym.registry:
            gym.register(task, entry_point=target)
        elif gym.spec(task).entry_point != target:
            raise ValueError(f"{task} is already registered by another package")


register()
