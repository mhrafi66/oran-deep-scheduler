#!/usr/bin/env bash
# Run on CHPC login node, not inside an existing Slurm GPU allocation.
set -euo pipefail
: "${ORAN_RWT_SOURCE:?Set the fullscale release source directory}"
cd "$ORAN_RWT_SOURCE"
CELLS="${RWT_CELLS:-15}"
SEGMENTS="${RWT_SEGMENTS:-32}"
[[ "$CELLS" =~ ^(15|18)$ ]] || { echo 'RWT_CELLS must be 15 or 18'; exit 2; }
[[ "$SEGMENTS" =~ ^[0-9]+$ ]] && (( SEGMENTS>=1 && SEGMENTS<=128 )) || { echo 'RWT_SEGMENTS must be 1..128'; exit 2; }
: "${ORAN_RWT_CAMPAIGN_ROOT:=$HOME/oran-rwt-long-${CELLS}cells-$(date -u +%Y%m%dT%H%M%SZ)}"
[[ ! -e "$ORAN_RWT_CAMPAIGN_ROOT" ]] || { echo "Run root exists; refusing duplicate chain: $ORAN_RWT_CAMPAIGN_ROOT"; exit 3; }
mkdir -p "$ORAN_RWT_CAMPAIGN_ROOT/slurm"
python scripts/verify_rwt_release.py | tee "$ORAN_RWT_CAMPAIGN_ROOT/release_verification.json"
cp RWT_SOURCE_SHA256 "$ORAN_RWT_CAMPAIGN_ROOT/source_sha256.txt"
for arch in r w t; do
  previous=''
  mkdir -p "$ORAN_RWT_CAMPAIGN_ROOT/$arch"
  for ((idx=0;idx<SEGMENTS;idx++)); do
    dep=()
    if [[ -n "$previous" ]]; then dep=("--dependency=afterok:$previous"); fi
    id=$(sbatch --parsable "${dep[@]}" \
       --job-name="rwt-${arch}-${CELLS}cells" \
       --output="$ORAN_RWT_CAMPAIGN_ROOT/slurm/${arch}-%j.log" \
       --export="ALL,ORAN_RWT_SOURCE=$ORAN_RWT_SOURCE,ORAN_RWT_CAMPAIGN_ROOT=$ORAN_RWT_CAMPAIGN_ROOT,ORAN_RWT_ARCH=$arch,ORAN_RWT_INDEX=$idx,ORAN_RWT_CELLS=$CELLS" \
       scripts/run_rwt_long_segment.slurm)
    id="${id%%;*}"
    printf '%s\t%d\t%s\n' "$arch" "$idx" "$id" | tee -a "$ORAN_RWT_CAMPAIGN_ROOT/submitted_jobs.tsv"
    previous="$id"
  done
done
printf '\nSubmitted training chains. Campaign root: %s\n' "$ORAN_RWT_CAMPAIGN_ROOT"
printf 'Slurm BEGIN/END/FAIL emails: u1472438@umail.utah.edu\n'
printf 'Inspect: squeue -u "$USER" and %s/submitted_jobs.tsv\n' "$ORAN_RWT_CAMPAIGN_ROOT"
