#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")"
conda_env="${CONDA_ENV:-pinn}"
out_root="$PWD/Experiment/runs"

resolutions=(32 64 128 256 512)
data_args=(
    --num-workers 32
    --geometry-seed 42
    --grid-convention cell_count_cell_centres
    --scale-h
    --feature-mode phi9_full_normal
)
train_args=(
    --model-type mlp
    --seed 42
    --num-workers 12
)

echo "Activating Conda environment $conda_env"
conda_base=$(conda info --base)
source "$conda_base/etc/profile.d/conda.sh"
conda activate "$conda_env"

mkdir -p "$out_root"
run_dir=$(mktemp -d "$out_root/$(date +%Y%m%d-%H%M%S).XXXXXX")
mkdir -p "$run_dir/dataset" "$run_dir/models" "$run_dir/logs"
printf 'timestamp_utc\tstage\tresolution\tstatus\telapsed_seconds\n' > "$run_dir/timing.tsv"
echo "Experiment results: $run_dir"

env_log="$run_dir/logs/environment.log"
if ! python -c 'import h5py, mpmath, numpy, sys, torch, tqdm; print(sys.executable); print(sys.version)' > "$env_log" 2>&1; then
    echo "Check the environment setup in readme.md and the import error in $env_log" >&2
    exit 1
fi

write_summary() {
    local run_status=$?
    python -m evaluate.experiment_summary "$run_dir" "${resolutions[@]}" || {
        (( run_status != 0 )) || run_status=1
    }
    exit "$run_status"
}
trap write_summary EXIT

record_timing() {
    printf '%s\t%s\t%s\t%s\t%s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$@" \
        | tee -a "$run_dir/timing.tsv"
}

run_stage() {
    local stage="$1" resolution="$2" output="$3"
    shift 3
    local log="$run_dir/logs/${stage}_N${resolution}.log"
    record_timing "$stage" "$resolution" started -
    local started=$SECONDS
    if "$@" 2>&1 | tee "$log" && [[ -s "$output" ]]; then
        record_timing "$stage" "$resolution" completed "$((SECONDS - started))"
    else
        record_timing "$stage" "$resolution" failed "$((SECONDS - started))"
        echo "$stage failed or did not produce $output. See $log" >&2
        return 1
    fi
}

for n in "${resolutions[@]}"; do
    dataset="$run_dir/dataset/N${n}.h5"
    # Each generation worker uses one thread for numerical libraries.
    run_stage generate "$n" "$dataset" \
        env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 \
        python -u -m train_generate "${data_args[@]}" --resolutions "$n" \
        --output-dir "$run_dir/dataset" --dataset-name "N${n}.h5"
done

for n in "${resolutions[@]}"; do
    checkpoint="$run_dir/models/N${n}.pt"
    run_stage train "$n" "$checkpoint" \
        python -u -m model.train "${train_args[@]}" \
        --dataset-output "$run_dir/dataset/N${n}.h5" --output-model "$checkpoint" \
        --phase-log-path "$run_dir/logs/train_N${n}_phases.jsonl"
done

echo "Experiment completed. Results: $run_dir"
