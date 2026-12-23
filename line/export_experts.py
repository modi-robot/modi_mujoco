"""Export 20 newly recorded MuJoCo episodes to a local LeRobotDataset.

Run from the repository root in the training environment. No network or Hub writes.
Each frame represents an RL transition, not a still frame of the simulator.
"""
import argparse
from importlib.metadata import version
import json
import os
from pathlib import Path

import numpy as np


PERIOD = 0.018
REPO = "local/coarm7_dimm_experts20"
TASK = "Pick a DIMM from the conveyor, hand it over and seat it in the socket."
MOTORS = [f"{s}_{j}" for s in ("left", "right")
          for j in ("j1", "j2", "j3", "j4", "j5", "j6", "j7", "gripper")]
STATE = [f"{k}_{motor}" for k in ("q_norm", "v_norm", "lag_norm", "prev") for motor in MOTORS]
STATE += [f"{wrist}_{point}_{axis}" for wrist in ("left", "right")
          for point in ("left_grasp", "right_grasp", "slot_pos_y", "slot_neg_y")
          for axis in ("u", "v", "visible")]


def vector(names):
    return {"dtype": "float32", "shape": (len(names),), "names": names}


FEATURES = {
    "observation.state": vector(STATE),
    "action": vector(MOTORS),
    "next.observation.state": vector(STATE),
    "next.reward": {"dtype": "float32", "shape": (1,), "names": None},
    "next.done": {"dtype": "bool", "shape": (1,), "names": None},
    "next.success": {"dtype": "bool", "shape": (1,), "names": None},
    "next.stage": {"dtype": "int64", "shape": (1,), "names": None},
    "next.pad_forces": vector(["left_l_N", "left_r_N", "right_l_N", "right_r_N"]),
}


def episode(path):
    with np.load(path, allow_pickle=False) as data:
        stage = data["stage"].reshape(-1, 1)
        done = data["done"].reshape(-1, 1)
        fields = {
            "observation.state": data["obs"],
            "action": data["action"],
            "next.observation.state": data["next_obs"],
            "next.reward": data["reward"].reshape(-1, 1),
            "next.done": done,
            "next.success": (stage == 7) & done.astype(bool),
            "next.stage": stage,
            "next.pad_forces": data["forces"],
        }
    n = len(done)
    if n < 7 or not done[-1, 0] or done[:-1].any() or stage[-1, 0] != 7:
        raise ValueError(f"{path}: expected one successful terminal transition")
    if not np.isin(np.diff(stage[:, 0]), (0, 1)).all() or stage[0, 0] != 0:
        raise ValueError(f"{path}: unexpected phase transitions")
    for key, spec in FEATURES.items():
        value = np.asarray(fields[key], dtype=spec["dtype"])
        if value.shape != (n, *spec["shape"]) or not np.isfinite(value).all():
            raise ValueError(f"{path}: inconsistent {key} data")
        fields[key] = value
    if np.abs(fields["action"]).max() > 1.000001:
        raise ValueError(f"{path}: out-of-range motor action")
    np.testing.assert_array_equal(fields["observation.state"][1:],
                                  fields["next.observation.state"][:-1])
    # The previous action is a measured part of the next policy observation.
    np.testing.assert_allclose(fields["next.observation.state"][:, 48:64],
                               fields["action"], rtol=0, atol=1e-6)
    return fields


def export(dataset, episodes):
    try:
        for i, fields in enumerate(episodes):
            count = len(fields["action"])
            for k in range(count):
                dataset.add_frame({"task": TASK, **{key: val[k] for key, val in fields.items()}})
            dataset.save_episode()
            print(f"Saved episode {i+1}/{len(episodes)} ({count} transitions)", flush=True)
    finally:
        dataset.finalize()


def verify(dataset, episodes):
    lengths = [len(ep["action"]) for ep in episodes]
    if dataset.num_episodes != len(episodes) or len(dataset) != sum(lengths):
        raise ValueError("Dataset episode or frame count changed")
    offset = 0
    for i, (fields, n) in enumerate(zip(episodes, lengths, strict=True)):
        # Exercise the same dataset reader used by LeRobot's RL replay buffer.
        decoded = dataset[offset:offset+n]
        for key, expected in fields.items():
            observed = np.stack([row[key].numpy().reshape(-1) for row in decoded])
            np.testing.assert_array_equal(observed, expected, err_msg=f"episode {i}: {key}")
        np.testing.assert_array_equal([int(row["episode_index"]) for row in decoded],
                                      np.full(n, i))
        np.testing.assert_array_equal([int(row["frame_index"]) for row in decoded], np.arange(n))
        np.testing.assert_allclose([float(row["timestamp"]) for row in decoded],
                                   np.arange(n) * PERIOD, rtol=0, atol=1e-6)
        offset += n
    return dict(lerobot=version("lerobot"), repo_id=REPO, frames=len(dataset),
                episodes=len(episodes), lengths=lengths, period_s=PERIOD, fps=dataset.fps,
                source="independent_simulation_expert", includes_human_actions=False,
                checked_columns=list(FEATURES), exact_readback=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=Path("var/mjline/experts20"))
    p.add_argument("--out", type=Path, default=Path("var/mjline/expert_lerobot20"))
    p.add_argument("--verify-only", action="store_true")
    args = p.parse_args()
    os.environ.update(HF_HUB_OFFLINE="1", HF_DATASETS_OFFLINE="1",
                      HF_HOME=str(args.out.resolve().with_name("expert_lerobot_cache")))
    from lerobot.datasets import LeRobotDataset

    episodes = [episode(args.source/f"episode_{i:03d}.npz") for i in range(20)]
    root = args.out.resolve()
    if not args.verify_only:
        # Values are state vectors only. Preserve the true 18 ms physics period
        # rather than rounding the frame rate to 55 or 56.
        writer = LeRobotDataset.create(repo_id=REPO, root=root, robot_type="coarm7_dual_mujoco",
                                       fps=1.0/PERIOD, features=FEATURES, use_videos=False,
                                       video_backend="pyav")
        export(writer, episodes)
    reader = LeRobotDataset(repo_id=REPO, root=root, download_videos=False, video_backend="pyav")
    summary = verify(reader, episodes)
    report = json.dumps(summary, indent=2)
    args.out.with_suffix(".verification.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
