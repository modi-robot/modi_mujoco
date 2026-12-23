"""CoArm7 Gymnasium task runner."""
import argparse

from . import TASKS, LIFT, REACH, DRAWER


def positive(s):
    n = int(s)
    if n <= 0:
        raise argparse.ArgumentTypeError("must be positive")
    return n


def main(argv=None):
    parser = argparse.ArgumentParser(prog="coarm7-mujoco")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list")
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--task", required=True, choices=[*TASKS, *TASKS.values()])
    common.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    t = commands.add_parser("train", parents=[common])
    t.add_argument("--out", required=True)
    t.add_argument("--seed", type=int)
    t.add_argument("--num_envs", "--num-envs", type=positive, default=4)
    t.add_argument("--horizon", type=positive, default=64)
    t.add_argument("--iterations", type=positive, default=32)
    t.add_argument("--save-every", type=positive, default=8)
    t.add_argument("--lr", type=float)
    group = t.add_mutually_exclusive_group()
    group.add_argument("--demos", type=int, default=20, help="0 for pure PPO")
    group.add_argument("--dataset", help="local demonstrations in demos.npz format")
    t.add_argument("--demo-seed", type=int)
    t.add_argument("--noise", type=float)
    t.add_argument("--bc-steps", type=positive)
    for name in ("eval", "play"):
        q = commands.add_parser(name, parents=[common])
        q.add_argument("--checkpoint", required=True)
        q.add_argument("--episodes", type=positive, default=1 if name == "play" else 32)
        q.add_argument("--seed", type=int, default=84000 if name == "play" else 96000)
        q.add_argument("--targets", type=positive, help="Reach consecutive target pairs")
        q.add_argument("--arm", choices=("left", "right", "random"), help="Lift cube side")
        q.add_argument("--report", help="write per-episode JSON")
        if name == "play":
            q.add_argument("--video", help="encode MP4 from the physical rollout instead of opening a viewer")
            q.add_argument("--width", type=positive, default=960)
            q.add_argument("--height", type=positive, default=640)
    args = parser.parse_args(argv)
    if args.command == "list":
        for name, key in TASKS.items():
            print(f"{name:8s} {key}")
        return
    args.task = TASKS.get(args.task, args.task)
    if args.command == "train":
        if (args.demos < 0 or args.noise is not None and not 0 <= args.noise <= 1
                or args.lr is not None and not 0 < args.lr < 1):
            parser.error("Invalid demo count, noise or learning rate")
        if args.seed is None:
            args.seed = 1 if args.task == DRAWER else 23
        if args.demo_seed is None:
            args.demo_seed = 81140 if args.task == DRAWER else 1200
        if args.bc_steps is None:
            args.bc_steps = 4400 if args.task == DRAWER else 2600
        from .train import train
        train(args)
    else:
        if (args.task != REACH and args.targets) or (args.task != LIFT and args.arm):
            parser.error("--targets is for Reach and --arm is for Lift")
        from .play import play
        play(args)


if __name__ == "__main__":
    main()
