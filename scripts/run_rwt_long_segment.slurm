#!/bin/bash
#SBATCH --job-name=rwt-long
#SBATCH --partition=soc-gpu-n
#SBATCH --nodelist=notch367
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=80G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@1800
#SBATCH --mail-type=BEGIN,END,FAIL
#SBATCH --mail-user=u1472438@umail.utah.edu
#SBATCH --output=rwt-long-%j.log
set -euo pipefail
: "${ORAN_RWT_SOURCE:?}"
: "${ORAN_RWT_CAMPAIGN_ROOT:?}"
: "${ORAN_RWT_ARCH:?}"
: "${ORAN_RWT_INDEX:?}"
: "${ORAN_RWT_CELLS:?}"
[[ "$ORAN_RWT_ARCH" =~ ^(r|w|t)$ ]] || { echo "Bad architecture" >&2; exit 2; }
[[ "$ORAN_RWT_CELLS" =~ ^(15|18)$ ]] || { echo "Bad cell count" >&2; exit 2; }
[[ "$ORAN_RWT_INDEX" =~ ^[0-9]+$ ]] || { echo "Bad segment" >&2; exit 2; }
cd "$ORAN_RWT_SOURCE"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate oran_scheduler
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$ORAN_RWT_SOURCE/src:$ORAN_RWT_SOURCE/tests/rl:$ORAN_RWT_SOURCE/tests/portfolio:$ORAN_RWT_SOURCE/tests/simulator:$ORAN_RWT_SOURCE/scripts"
config="configs/rwt/fullscale/${ORAN_RWT_ARCH}_${ORAN_RWT_CELLS}cells_40ue_18prb_512cohorts.json"
archdir="$ORAN_RWT_CAMPAIGN_ROOT/$ORAN_RWT_ARCH"
mkdir -p "$archdir"
resume=()
if (( ORAN_RWT_INDEX > 0 )); then
  prior="$archdir/segment-$((ORAN_RWT_INDEX-1))/latest.json"
  [[ -s "$prior" ]] || { echo "PREVIOUS SEGMENT HAS NO COMMITTED latest.json: $prior" >&2; exit 4; }
  IFS=$'\t' read -r completed checkpoint < <(python - "$prior" <<'PYREAD'
import json,sys
from pathlib import Path
p=json.loads(Path(sys.argv[1]).read_text())
cp=Path(p['checkpoint'])
if not cp.is_file():raise SystemExit('Missing predecessor checkpoint: '+str(cp))
print(str(p['completed'])+'\t'+str(cp))
PYREAD
  )
  [[ -n "${completed:-}" && -f "${checkpoint:-}" ]] || { echo 'Missing valid prior checkpoint' >&2; exit 5; }
  if (( completed >= 512 )); then
    echo "${ORAN_RWT_ARCH^^}: FINISHED ALL 512 COHORTS, no new training needed"
    exit 0
  fi
  resume=(--resume "$checkpoint")
fi
output="$archdir/segment-$ORAN_RWT_INDEX"
[[ ! -e "$output" ]] || { echo "Existing output; refusing overwrite: $output" >&2; exit 6; }
echo "Architecture=$ORAN_RWT_ARCH cells=$ORAN_RWT_CELLS segment=$ORAN_RWT_INDEX node=$(hostname) source=$ORAN_RWT_SOURCE"
echo "Job=$SLURM_JOB_ID, campaign=$ORAN_RWT_CAMPAIGN_ROOT, email=u1472438@umail.utah.edu"
# exec delivers Slurm's USR1/TERM to Python's checkpoint-aware handler.
exec python -u scripts/run_rwt_pilot.py \
  --config "$config" --output "$output" --device cuda:0 \
  --seconds 27600 --safety-seconds 900 "${resume[@]}"
