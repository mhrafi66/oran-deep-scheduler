#!/bin/bash
# C1 batch: X-C 256/1024, then latest verified R/T/W (a6000 runs) and X-A (RTX run). Sequential: one timer on the GPU at a time.
cd $HOME/ORAN_Site3_Deployment_Benchmark/site_bench/c1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
PY=$HOME/miniconda3/envs/oran_scheduler/bin/python; F=/scratch/general/vast/u1472438/c1_fixtures/cell0_fixture.pt; O=../runs/c1
M=/scratch/general/vast/u1472438/oran-campaign21-a800-20261129/xc/milestones; R6=/scratch/general/vast/u1472438/oran-campaign21-a6000-20261129
XA=/scratch/general/vast/u1472438/oran-campaign21-20261129/xa/history; C=$HOME/ORAN_Campaign21_20261129
run() { echo "$(date -Is) START $1" >> $O/batch1.log; $PY -u one_cell_timer.py --arch $2 --tree $3 --ckpt $4 --label "$5" --fixture $F --out $O/$1.json >> $O/batch1.log 2>&1; echo "$(date -Is) END $1 rc=$?" >> $O/batch1.log; }
run XC_0256 X $C/src_x $M/tti_0256.pt "X-C @256 TTI (A800 run)"
run XC_1024 X $C/src_x $M/tti_1024.pt "X-C @1024 TTI (A800 run)"
run R_0096 R $C/src_rt $R6/r/segment-3/cohort_006.pt "R @96 TTI (a6000 run, exact critic)"
run T_0080 T $C/src_rt $R6/t/segment-2/cohort_005.pt "T @80 TTI (a6000 run, exact critic)"
run W_0208 W $C/src_w $R6/w/segment-2/cohort_013.pt "W @208 TTI (a6000 run)"
cp $XA/cohort_041.pt /scratch/general/vast/u1472438/c1_fixtures/xa_cohort_041.pt
run XA_0656 X $C/src_x /scratch/general/vast/u1472438/c1_fixtures/xa_cohort_041.pt "X-A @656 TTI (RTX run)"
echo "$(date -Is) BATCH DONE" >> $O/batch1.log
