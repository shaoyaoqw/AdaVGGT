#!/usr/bin/env bash
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/.." && pwd)"
PYTHON="${PYTHON:-python3}"
KITTI_ROOT="${KITTI_ROOT:?Set KITTI_ROOT to the KITTI Odometry directory}"
DATA_ROOT="${DATA_ROOT:-$HERE/cache/kitti_windows}"
OUTPUT_ROOT="${OUTPUT_ROOT:-$HERE/outputs/kitti}"
CHECKPOINT="${CHECKPOINT:-$HERE/ckpt/model.pt}"
SKY_CACHE="${SKY_CACHE:-$HERE/cache/sky}"
LOOP_ROOT="${LOOP_ROOT:-$HERE/cache/loops}"
LOOP_PRED_ROOT="${LOOP_PRED_ROOT:-$HERE/cache/loop_predictions}"
LOCAL_GPUS="${LOCAL_GPUS:-0,1,2,3,4,5,6,7}"
DEVICE="${DEVICE:-cuda}"
STEPS="${STEPS:-70}"
ADAPT_RANK="${ADAPT_RANK:-8}"
RESUME="${RESUME:-1}"
NUMBA_CACHE_ROOT="${NUMBA_CACHE_ROOT:-$OUTPUT_ROOT/numba_cache}"

export PYTHONPATH="$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONUNBUFFERED=1
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_MODULE_LOADING=LAZY
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMBA_CACHE_DIR="$NUMBA_CACHE_ROOT"

command -v "$PYTHON" >/dev/null || { echo "missing Python: $PYTHON" >&2; exit 2; }
[[ -f "$CHECKPOINT" ]] || { echo "missing checkpoint: $CHECKPOINT" >&2; exit 2; }
[[ -d "$DATA_ROOT" ]] || { echo "missing w60/o30 manifests: $DATA_ROOT" >&2; exit 2; }
[[ -d "$SKY_CACHE" ]] || { echo "missing SAM3 sky cache: $SKY_CACHE" >&2; exit 2; }
[[ -d "$KITTI_ROOT/dataset/poses" ]] || { echo "invalid KITTI root: $KITTI_ROOT" >&2; exit 2; }
[[ "$STEPS" == 70 && "$ADAPT_RANK" == 8 ]] || {
  echo "the published KITTI recipe requires STEPS=70 and ADAPT_RANK=8" >&2
  exit 2
}

IFS=',' read -r -a GPUS <<< "$LOCAL_GPUS"
[[ "${#GPUS[@]}" -eq 8 ]] || { echo "LOCAL_GPUS must list exactly 8 GPU ids" >&2; exit 2; }
declare -A SEEN=()
for gpu in "${GPUS[@]}"; do
  [[ "$gpu" =~ ^[0-9]+$ && -z "${SEEN[$gpu]:-}" ]] || {
    echo "LOCAL_GPUS contains an invalid or duplicate id: $gpu" >&2; exit 2; }
  SEEN[$gpu]=1
done

# State is carried within a sequence, so sequences cannot be split across GPUs.
# This assignment balances the measured w60/o30 chunk counts:
# 155,151,135,92,53,49,72,62 chunks per worker respectively.
ASSIGNMENTS=("02" "00" "08" "05" "09" "10 04" "01 07" "06 03")
mkdir -p "$OUTPUT_ROOT/logs" "$NUMBA_CACHE_ROOT"

resume_arg="--no-resume"
[[ "$RESUME" != 0 ]] && resume_arg="--resume"

# Keep the exact argument contract in one place. Preflight and workers must
# validate and execute the same data/cache/checkpoint paths.
COMMON_ARGS=(
  --data-root "$DATA_ROOT"
  --kitti-root "$KITTI_ROOT"
  --sky-cache "$SKY_CACHE"
  --checkpoint "$CHECKPOINT"
  --output-root "$OUTPUT_ROOT"
  --loop-root "$LOOP_ROOT"
  --loop-pred-root "$LOOP_PRED_ROOT"
  --device "$DEVICE"
  --steps "$STEPS"
  --rank "$ADAPT_RANK"
  "$resume_arg"
)

if [[ "${DRY_RUN:-0}" == 1 ]]; then
  for rank in "${!GPUS[@]}"; do
    echo "worker=$rank gpu=${GPUS[$rank]} sequences=${ASSIGNMENTS[$rank]}"
  done
  exit 0
fi

if [[ "$DEVICE" == cuda* ]]; then
  command -v nvidia-smi >/dev/null || {
    echo "DEVICE=$DEVICE requires nvidia-smi" >&2
    exit 2
  }
  mapfile -t available_gpus < <(nvidia-smi --query-gpu=index --format=csv,noheader)
  for gpu in "${GPUS[@]}"; do
    found=0
    for available in "${available_gpus[@]}"; do
      [[ "$gpu" == "${available//[[:space:]]/}" ]] && found=1
    done
    [[ "$found" == 1 ]] || {
      echo "GPU $gpu is not visible; available indices: ${available_gpus[*]:-none}" >&2
      exit 2
    }
  done
fi

# Validate every assigned sequence before any GPU worker starts. A failed
# cache check aborts the launch without leaving partial GPU output.
preflight_log="$OUTPUT_ROOT/logs/preflight.log"
: > "$preflight_log"
mkdir -p "$NUMBA_CACHE_ROOT/preflight"
for rank in "${!GPUS[@]}"; do
  gpu="${GPUS[$rank]}"
  sequences="${ASSIGNMENTS[$rank]}"
  for sequence in $sequences; do
    echo "[preflight] gpu=$gpu seq=$sequence" | tee -a "$preflight_log"
    if ! CUDA_VISIBLE_DEVICES="$gpu" \
      NUMBA_CACHE_DIR="$NUMBA_CACHE_ROOT/preflight" \
      "$PYTHON" -m AdaVGGT.cli.run_kitti \
      --sequence "$sequence" "${COMMON_ARGS[@]}" --preflight-only \
      >>"$preflight_log" 2>&1; then
      echo "preflight failed for seq$sequence; see $preflight_log" >&2
      tail -n 80 "$preflight_log" >&2 || true
      exit 1
    fi
  done
done

pids=()
cleanup() {
  local pid
  for pid in "${pids[@]:-}"; do
    kill "$pid" 2>/dev/null || true
  done
}
trap 'cleanup; exit 130' INT TERM

for rank in "${!GPUS[@]}"; do
  gpu="${GPUS[$rank]}"
  sequences="${ASSIGNMENTS[$rank]}"
  (
    export NUMBA_CACHE_DIR="$NUMBA_CACHE_ROOT/worker${rank}"
    mkdir -p "$NUMBA_CACHE_DIR"
    for sequence in $sequences; do
      echo "[worker $rank] gpu=$gpu seq=$sequence"
      CUDA_VISIBLE_DEVICES="$gpu" "$PYTHON" -m AdaVGGT.cli.run_kitti \
        --sequence "$sequence" "${COMMON_ARGS[@]}"
    done
  ) >"$OUTPUT_ROOT/logs/gpu${gpu}.log" 2>&1 &
  pids+=("$!")
done

remaining=${#pids[@]}
while (( remaining > 0 )); do
  set +e
  wait -n
  status=$?
  set -e
  if (( status != 0 )); then
    echo "an AdaVGGT worker failed; see $OUTPUT_ROOT/logs" >&2
    cleanup
    wait 2>/dev/null || true
    exit "$status"
  fi
  ((remaining--)) || true
done
trap - INT TERM

NUMBA_CACHE_DIR="$NUMBA_CACHE_ROOT/aggregate" \
  "$PYTHON" -m AdaVGGT.cli.run_kitti --aggregate --output-root "$OUTPUT_ROOT"
echo "complete: $OUTPUT_ROOT/aggregate.json"
