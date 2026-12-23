"""Evaluate or replay a frozen policy. No teacher, optimizer or demonstration file."""
from contextlib import ExitStack, contextmanager
from hashlib import sha256
import json
from pathlib import Path
import time

import gymnasium as gym
import numpy as np
import torch

from .learning import load


@contextmanager
def recorder(path, width, height, fps):
    import av

    if width % 2 or height % 2:
        raise ValueError("H.264 video needs even dimensions")
    with av.open(str(path), "w", format="mp4", options={"movflags": "+faststart"}) as file:
        stream = file.add_stream("libx264", rate=fps)
        stream.width, stream.height, stream.pix_fmt = width, height, "yuv420p"
        stream.options = {"crf": "16", "preset": "veryfast"}
        stream.thread_count = 2

        def write(rgb):
            for packet in stream.encode(av.VideoFrame.from_ndarray(rgb, format="rgb24")):
                file.mux(packet)

        yield write
        for packet in stream.encode():
            file.mux(packet)


def play(args):
    torch.set_num_threads(1)
    video = getattr(args, "video", None)
    for path in (video, args.report):
        if path:
            if Path(path).exists():
                raise FileExistsError(path)
            Path(path).parent.mkdir(exist_ok=True, parents=True)
    options = {k: v for k in ("arm", "targets") if (v := getattr(args, k)) is not None}
    kwargs = dict(render_mode="rgb_array", width=args.width, height=args.height) if video else {}
    with ExitStack() as stack:
        env = gym.make(args.task, **kwargs).unwrapped
        stack.callback(env.close)
        dims = (env.observation_space.shape[0], env.action_space.shape[0])
        agent, meta = load(args.checkpoint, args.task, dims, args.device)
        digest = sha256(Path(args.checkpoint).read_bytes()).hexdigest()
        fps = env.metadata["render_fps"]
        viewer = write = None
        if video:
            write = stack.enter_context(recorder(video, args.width, args.height, fps))
        if args.command == "play" and not video:
            from .window import Window
            viewer = stack.enter_context(Window(env))

        rows = []
        for i in range(args.episodes):
            seed = args.seed + i
            x, initial = env.reset(seed=seed, options=options)
            count, total = 0, 0.
            if viewer:
                viewer.sync()
            if write:
                write(env.render())
            while True:
                start = time.monotonic()
                a = agent.predict(x)
                if not np.isfinite(a).all():
                    raise FloatingPointError("Nonfinite network output")
                x, reward, term, timeout, info = env.step(a)
                count += 1
                total += reward
                if write:
                    write(env.render())
                if viewer:
                    if not viewer.is_running():
                        return
                    viewer.sync()
                    time.sleep(max(0., start + 1/fps - time.monotonic()))
                if term or timeout:
                    break
            rows.append(dict(seed=seed, length=count, reward=total, timeout=timeout,
                             initial_position_error=initial.get("position_error"), **info))
            if args.command == "play":
                print(json.dumps(rows[-1], default=_plain))
    successes = sum(bool(row["is_success"]) for row in rows)
    summary = dict(**meta, checkpoint_sha256=digest, episodes=len(rows), options=options,
                   successes=successes, success_rate=successes/len(rows),
                   mean_return=float(np.mean([row["reward"] for row in rows])),
                   mean_length=float(np.mean([row["length"] for row in rows])))
    print(json.dumps(summary, allow_nan=False))
    if args.report:
        Path(args.report).write_text(json.dumps(dict(**summary, results=rows), default=_plain,
                                               indent=2, allow_nan=False) + "\n")
    return summary


def _plain(x):
    if isinstance(x, np.generic):
        return x.item()
    raise TypeError(f"Unexpected report field {type(x)}")
