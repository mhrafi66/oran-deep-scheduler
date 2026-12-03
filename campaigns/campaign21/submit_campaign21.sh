#!/bin/bash
# Initial submission of the pooled 21-cell campaign (1,024-TTI milestone = 64 cohorts per arm). Refuses duplicates.
# Usage: submit_campaign21.sh continuity|xc|xa|w|r|t   (r/t: single exact-mode handoff segment, CHAIN=0, until the
#        shared-critic decision; set CHAIN=1 RT_CRITIC_MODE=exact|shared to start their rolling chains)
set -euo pipefail
S=$HOME/ORAN_Campaign21_20261129/scripts; ROOT=/scratch/general/vast/u1472438/oran-campaign21-20261129; mkdir -p $ROOT/logs
dup() { squeue -u $USER -h -o "%j" | grep -qx "$1" && { echo "already queued/running: $1"; exit 1; } || true; }
case "$1" in
  continuity)
    [[ ! -e $ROOT/xc_continuity ]] || { echo "continuity outputs exist"; exit 1; }
    a=$(sbatch --parsable --job-name=c21-xccont-A --export=ALL,MODE=A $S/xc_continuity.slurm)
    b1=$(sbatch --parsable --job-name=c21-xccont-B1 --export=ALL,MODE=B1 $S/xc_continuity.slurm)
    b2=$(sbatch --parsable --job-name=c21-xccont-B2 --dependency=afterok:$b1 --export=ALL,MODE=B2 $S/xc_continuity.slurm)
    echo -e "A\t$a\nB1\t$b1\nB2\t$b2" | tee $ROOT/continuity_jobs.tsv ;;
  xc)
    dup c21-xc-s0; read -r a b2 < <(awk '$1=="A"{a=$2} $1=="B2"{b=$2} END{print a, b}' $ROOT/continuity_jobs.tsv)
    j=$(sbatch --parsable --job-name=c21-xc-s0 --dependency=afterok:$a:$b2 --export=ALL,ARM=xc,SEG=0,CHAIN=1,FIRST_COHORT_EST=${FIRST_COHORT_EST:-1800} $S/campaign21_segment.slurm)
    echo "xc seg0 $j (afterok continuity A=$a B2=$b2)" ;;
  xa|w)
    dup c21-$1-s0; j=$(sbatch --parsable --job-name=c21-$1-s0 --export=ALL,ARM=$1,SEG=0,CHAIN=1,FIRST_COHORT_EST=${FIRST_COHORT_EST:-1800} $S/campaign21_segment.slurm); echo "$1 seg0 $j" ;;
  r|t)
    dup c21-$1-s0; j=$(sbatch --parsable --job-name=c21-$1-s0 --export=ALL,ARM=$1,SEG=0,CHAIN=${CHAIN:-0},RT_CRITIC_MODE=${RT_CRITIC_MODE:-exact} $S/campaign21_segment.slurm); echo "$1 seg0 $j" ;;
  *) echo "usage"; exit 2 ;;
esac
