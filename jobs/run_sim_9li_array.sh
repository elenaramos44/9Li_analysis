#!/bin/bash
#SBATCH --qos=regular
#SBATCH --partition=general
#SBATCH --job-name=sim_9li_
#SBATCH --output=/scratch/elena/9Li/sim_9li_fv1/slurm_%A_%a.out
#SBATCH --error=/scratch/elena/9Li/sim_9li_fv1/slurm_%A_%a.err
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=02:00:00

source /scratch/elena/setup_wcsim.sh

MAC_LIST="/scratch/elena/9Li/jobs/mac_list.txt"
TUNING_MAC="/scratch/elena/9Li/sim_9li_fv1/tuning_parameters.mac"

MAC_FILE=$(sed -n "${SLURM_ARRAY_TASK_ID}p" "$MAC_LIST")

if [[ -z "${MAC_FILE:-}" ]]; then
echo "No hay macro para el índice ${SLURM_ARRAY_TASK_ID}"
exit 1
fi

BASE_NAME=$(basename "$MAC_FILE" .mac)
LOG_FILE="/scratch/elena/9Li/sim_9li_fv1/${BASE_NAME}.log"

echo "[$(date)] Tarea ${SLURM_ARRAY_TASK_ID} -> $MAC_FILE"
/scratch/elena/wcsim-install/bin/WCSim "$MAC_FILE" "$TUNING_MAC" > "$LOG_FILE" 2>&1
