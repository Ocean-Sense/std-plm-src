#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 7 ]]; then
    echo "Usage: $0 PYTHON TRAINING PARTITIONS PNP_SOURCE OUTPUT GPU_RESPONSE GPU_PNP [trainer options]" >&2
    exit 2
fi
python=$1
training=$2
partitions=$3
pnp_source=$4
output=$5
response_gpu=$6
pnp_gpu=$7
shift 7
mkdir -p "$output"
output=$(cd "$output" && pwd)
exec 9>"$output/pipeline.lock"
flock -n 9 || { echo "A pipeline is already using $output." >&2; exit 1; }
if [[ -f "$output/status" ]]; then
    mv "$output/status" "$output/status.previous"
fi
cd "$(dirname "$0")/.."
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg MPLCONFIGDIR="$output/matplotlib"
options=("$@")

run_stage() {
    local stage=$1 gpu=$2 occupied
    local -a stage_options=("${options[@]}")
    if [[ "$stage" == cache && -f "$output/cache/source.json" ||
          "$stage" != cache && -f "$output/$stage/test_metrics.json" ]]; then
        echo "$(date -Is) checking completed $stage on CPU"
        gpu=
        stage_options+=(--device cpu)
    else
        while true; do
            occupied=$(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader)
            if [[ -z "$occupied" ]]; then break; fi
            echo "$(date -Is) $stage waiting for assigned GPU $gpu"
            sleep 300
        done
        echo "$(date -Is) $stage on GPU $gpu"
    fi
    CUDA_VISIBLE_DEVICES="$gpu" "$python" -Bu -m scripts.train_ocean_correctors "$stage" \
        "$training" "$partitions" "$output" --pnp-source "$pnp_source" "${stage_options[@]}" >>"$output/$stage.log" 2>&1
}
trap 'rc=$?; printf "%s %s\n" "$rc" "$(date -Is)" >"$output/status.tmp"; mv "$output/status.tmp" "$output/status"' EXIT
run_stage attention "$response_gpu"
run_stage cache "$response_gpu"
if [[ "$response_gpu" == "$pnp_gpu" ]]; then
    run_stage response "$response_gpu"
    run_stage pnp "$pnp_gpu"
    exit 0
fi
run_stage response "$response_gpu" &
response_pid=$!
run_stage pnp "$pnp_gpu" &
pnp_pid=$!
rc=0
wait "$response_pid" || rc=$?
wait "$pnp_pid" || rc=$?
exit "$rc"
