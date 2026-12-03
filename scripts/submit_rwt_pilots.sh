#!/bin/bash
set -euo pipefail
: "${ORAN_RWT_SOURCE:?Set isolated source directory}"
cd "$ORAN_RWT_SOURCE"
if [[ "${1:-}" != --submit ]]; then
  echo 'Dry run only. Set your current account/partition via SBATCH_ACCOUNT/SBATCH_PARTITION if required.'
  for a in r w t; do echo "sbatch scripts/run_${a}_pf_temporal_pilot.slurm"; done
  exit 0
fi
: "${ORAN_RWT_RUN_ROOT:?Set a new experiment root}"
for a in r w t; do sbatch "scripts/run_${a}_pf_temporal_pilot.slurm"; done
