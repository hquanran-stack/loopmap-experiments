#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
unset PYTHONHOME
export PYTHONPATH="$PWD/.deps" OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONUNBUFFERED=1
export PYTORCH_ALLOC_CONF=expandable_segments:True
mkdir -p results
case "${1:-}" in
 probe) args=(--probe --steps 3 --views 4 --accum 1 --out "results/probe-$(date +%s)") ;;
 train) args=(--until 20) ;;
 resume) args=(--resume) ;;
 test) args=(--test) ;;
 tb) exec python -m tensorboard.main --logdir results/full/tb --host 127.0.0.1 --port 6006 ;;
 *) echo 'bash run.sh probe|train|resume|test|tb';exit 2 ;;
esac
shift
python -u train.py "${args[@]}" "$@" 2>&1 | tee -a results/terminal.log
