#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
case "${1:-}" in
 probe) bash lora.sh probe --views 16 ;;
 train|resume|test) bash lora.sh "$1" --views 16 --out results/lora16 ;;
 tb) PYTHONPATH="$PWD/.deps" python -m tensorboard.main --logdir results/lora16/tb --host 127.0.0.1 --port 6006 ;;
 *) echo 'bash cloud16.sh probe|train|resume|test|tb';exit 2 ;;
esac
