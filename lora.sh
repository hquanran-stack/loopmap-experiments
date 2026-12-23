#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH="$PWD/.deps"
case "${1:-}" in
 tb) exec python -m tensorboard.main --logdir results/lora/tb --host 127.0.0.1 --port 6006 ;;
 probe) shift;exec bash run.sh probe --mode lora --views 8 "$@" ;;
 train|resume|test) cmd=$1;shift;exec bash run.sh "$cmd" --mode lora --views 8 --out results/lora "$@" ;;
 *) echo 'bash lora.sh probe|train|resume|test|tb';exit 2 ;;
esac
