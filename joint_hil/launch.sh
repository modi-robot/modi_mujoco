#!/usr/bin/env bash
# 使用已激活的训练环境，或用 PYTHON 指定解释器。
set -euo pipefail
if [[ "$#" != 3 ]]; then
  echo "Usage: bash launch.sh RUNS {prepare|learner|actor|evaluate|panel} {sorter|drawer|balance|joint}" >&2
  exit 2
fi
ROOT="$(realpath -m -- "$1")"
cd "$(dirname "$0")"
JH="$PWD"
export PYTHONPATH="$JH:$JH/../showcase:$JH/../line"
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL="${MUJOCO_GL:-egl}"
export SDL_RENDER_DRIVER=software SDL_FRAMEBUFFER_ACCELERATION=0
PY="${PYTHON:-python}"
role="$2"
task="$3"
if [[ "$role" != panel && "$task" != sorter && "$task" != drawer && "$task" != balance ]]; then
  echo "Expected sorter, drawer or balance" >&2
  exit 2
fi
if [[ "$role" == panel && "$task" != joint ]]; then
  echo "Use panel joint to open the task selector" >&2
  exit 2
fi
out="$ROOT/$task"
mkdir -p "$ROOT/logs"
exec >>"$ROOT/logs/$task-$role.log" 2>&1
date -Is
case "$role" in
  prepare) exec "$PY" -u prepare.py "$task" "$out" ;;
  learner) exec "$PY" -u learner.py "$out" ;;
  actor)
    noise=.009
    if [[ "$task" == balance ]]; then noise=.002; fi
    exec "$PY" -u sampler.py "$out" --explore "$noise" ;;
  evaluate) exec "$PY" -u test_policy.py "$out" ;;
  panel) exec "$PY" -u manual.py "$ROOT" ;;
  *) exit 2 ;;
esac
