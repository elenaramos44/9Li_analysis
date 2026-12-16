#!/bin/bash

#SBATCH --qos=regular
#SBATCH --job-name=Li9_stage6_Gd
#SBATCH --output=/scratch/elena/9Li/results/log/stage6_Gd_%A_%a.out
#SBATCH --error=/scratch/elena/9Li/results/log/stage6_Gd_%A_%a.err
#SBATCH --partition=general
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=8G
#SBATCH --time=6:00:00

source /scratch/elena/setup_wcsim.sh

# Stage-6 script
SCRIPT=/scratch/elena/9Li/scripts/delayed_neutron_search_v2.py

TASK_ID=${SLURM_ARRAY_TASK_ID}

# Select the appropriate chunk map
if [[ -z "$CHUNK_MAP" || ! -f "$CHUNK_MAP" ]]; then
    echo "ERROR: Invalid or missing CHUNK_MAP: ${CHUNK_MAP}"
    exit 1
fi

python3 "$SCRIPT" \
    --chunk-map "$CHUNK_MAP" \
    --chunk-id "$TASK_ID" \
    --fvtag FV_1 \
    --time-ref li9 \
    --li9-window-ms 500 \
    --prompt-min-ms 100 \
    --prompt-max-ms 500 \
    --prompt-window-ns 20 \
    --prompt-chi2-max 3 \
    --iso-margin-us 0.2 \
    --gap-us 5 \
    --search-us 500 \
    --window-ns 5 \
    --nhits-min 10 \
    --nhits-max 50 \
    --rms-cut-ns 2.5 \
    --dr-max-cm 100 \
    $EXTRA_ARGS \
    --verbose