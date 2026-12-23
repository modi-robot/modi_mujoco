"""For a single MuJoCo run, test saved checkpoints without touching training."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time


def watch(run, out, threads):
    cfg = json.loads((run / "config.json").read_text())
    if cfg["engine"] != "mujoco" or cfg.get("evaluate", False):
        raise ValueError("Expected a MuJoCo training directory")
    pid = int((run / "pid").read_text())
    handoff = cfg.get("curriculum") == "steady-v1"
    evaluator = "verify_transfer.py" if handoff else "eval.py"
    out.mkdir(exist_ok=True, parents=True)
    with (out / "watch.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        origin = out / "source.txt"
        if origin.exists() and origin.read_text() != str(run.resolve()):
            raise ValueError("Output belongs to another training run")
        origin.write_text(str(run.resolve()))
        (out / "watch.pid").write_text(str(os.getpid()) + "\n")
        while not (out / "STOP").exists():
            # Check completion before listing so that the final snapshot is not missed.
            done = (run / "finished.json").is_file() or not Path(f"/proc/{pid}").exists()
            rows = []
            for ckpt in sorted(run.glob("iter_*.pt")):
                folder = out / ckpt.stem
                if not (folder / "summary.json").is_file():
                    if (out / "STOP").exists():
                        return
                    print("Evaluating", ckpt, flush=True)
                    with (out / (ckpt.stem + ".log")).open("a") as log:
                        subprocess.run([sys.executable, str(Path(__file__).with_name(evaluator)),
                                        "--out", str(folder), "--weights", str(ckpt),
                                        "--seed", "80321", "--count", "128",
                                        "--threads", str(threads), "--device", cfg["device"]],
                                       stdout=log, stderr=subprocess.STDOUT, check=True)
                row = json.loads((folder / "summary.json").read_text())
                if (row["iteration"] != int(ckpt.stem.split("_")[1]) or
                        row.get("episodes", row.get("count")) != 128 or row["seed"] != 80321):
                    raise ValueError(f"Mismatched evaluation at {folder}")
                for key in ("by_episode", "motion", "successful_ids", "handoff_step"):
                    row.pop(key, None)
                rows.append(json.dumps(row) + "\n")
            if rows:
                tmp = out / "results.tmp"
                tmp.write_text("".join(rows))
                tmp.replace(out / "results.jsonl")
            if done:
                print("Training ended, evaluated", len(rows), "snapshots", flush=True)
                return
            time.sleep(10)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    if args.threads < 1:
        p.error("threads must be positive")
    watch(args.run, args.out, args.threads)
