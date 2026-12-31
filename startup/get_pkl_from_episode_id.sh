#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

EPISODE_ID=""
CKPT="/data/FlowBody/runs/pi0_noanchor_remake/20260205_171456/pi0_epoch_850.pt"
ZVL_H5="/dataset/leverb_full/z_vl_merged5_epoch270.h5"
OUTPUT="/data/FlowBody/visualize/pi0_episode_pred"
FPS="50"
DEVICE=""
EXTRA_EVAL_ARGS=()
EXTRA_CONVERT_ARGS=()

usage() {
  cat <<'USAGE'
Usage:
  startup/get_pkl_from_episode_id.sh <episode_id> [options]

Options:
  --episode-id <id>     Episode id (can be positional).
  --ckpt <path>         PI0 checkpoint path.
  --zvl-h5 <path>       ZVL H5 path.
  --output <dir>        Output directory for .npy and metrics.
  --fps <num>           FPS for .pkl conversion (default: 50).
  --device <dev>        Device for eval (e.g. cpu, cuda:0).
  --eval-arg <arg>      Extra arg passed to eval_pi0_episode_save_pred.py.
  --convert-arg <arg>   Extra arg passed to convert_pred_npy_to_motion_pkl.py.
  -h, --help            Show this help.
USAGE
}

if [[ $# -eq 0 ]]; then
  usage
  exit 1
fi

while [[ $# -gt 0 ]]; do
  case "$1" in
    -h|--help)
      usage
      exit 0
      ;;
    --episode-id)
      EPISODE_ID="$2"
      shift 2
      ;;
    --ckpt)
      CKPT="$2"
      shift 2
      ;;
    --zvl-h5)
      ZVL_H5="$2"
      shift 2
      ;;
    --output)
      OUTPUT="$2"
      shift 2
      ;;
    --fps)
      FPS="$2"
      shift 2
      ;;
    --device)
      DEVICE="$2"
      shift 2
      ;;
    --eval-arg)
      EXTRA_EVAL_ARGS+=("$2")
      shift 2
      ;;
    --convert-arg)
      EXTRA_CONVERT_ARGS+=("$2")
      shift 2
      ;;
    *)
      if [[ -z "$EPISODE_ID" && "$1" =~ ^[0-9]+$ ]]; then
        EPISODE_ID="$1"
        shift
      else
        echo "Unknown argument: $1" >&2
        usage
        exit 1
      fi
      ;;
  esac
done

if [[ -z "$EPISODE_ID" ]]; then
  echo "Missing episode id." >&2
  usage
  exit 1
fi

EVAL_CMD=(
  python3 "$ROOT/eval/eval_pi0_episode_save_pred.py"
  --episode-id "$EPISODE_ID"
  --ckpt "$CKPT"
  --zvl-h5 "$ZVL_H5"
  --output "$OUTPUT"
)
if [[ -n "$DEVICE" ]]; then
  EVAL_CMD+=(--device "$DEVICE")
fi
EVAL_CMD+=("${EXTRA_EVAL_ARGS[@]}")

echo "+ ${EVAL_CMD[*]}"
"${EVAL_CMD[@]}"

PRED_NPY="$OUTPUT/episode_${EPISODE_ID}_pred.npy"
if [[ ! -f "$PRED_NPY" ]]; then
  echo "Missing prediction file: $PRED_NPY" >&2
  exit 1
fi

CONVERT_CMD=(
  python3 "$ROOT/eval/convert_pred_npy_to_motion_pkl.py"
  --pred-npy "$PRED_NPY"
  --fps "$FPS"
)
CONVERT_CMD+=("${EXTRA_CONVERT_ARGS[@]}")

echo "+ ${CONVERT_CMD[*]}"
"${CONVERT_CMD[@]}"

echo "Done: ${PRED_NPY%.npy}.pkl"
