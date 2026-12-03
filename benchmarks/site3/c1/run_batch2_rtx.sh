#!/bin/bash
# C1 rerun on notch447 (RTX 6000 Ada) with the latest checkpoints. Sequential: one timer on the GPU at a time.
cd $HOME/ORAN_Site3_Deployment_Benchmark/site_bench/c1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
PY=$HOME/miniconda3/envs/oran_scheduler/bin/python; FX=/scratch/general/vast/u1472438/c1_fixtures; F=$FX/cell0_fixture.pt
O=../runs/c1_rtx; mkdir -p $O; M=/scratch/general/vast/u1472438/oran-campaign21-a800-20261129/xc/milestones; C=$HOME/ORAN_Campaign21_20261129
run() { echo "$(date -Is) START $1" >> $O/batch.log; $PY -u one_cell_timer.py --arch $2 --tree $3 --ckpt $4 --label "$5" --fixture $F --out $O/$1.json >> $O/batch.log 2>&1; echo "$(date -Is) END $1 rc=$?" >> $O/batch.log; }
run XC_0000 X $C/src_x $M/tti_0000.pt "X-C @0 TTI (A800 run initial actor)"
run XC_0256 X $C/src_x $M/tti_0256.pt "X-C @256 TTI (A800 run)"
run XC_1024 X $C/src_x $M/tti_1024.pt "X-C @1024 TTI (A800 run)"
run XA_1024 X $C/src_x $FX/xa_tti_1024.pt "X-A @1024 TTI (RTX run)"
run R_0304 R $C/src_rt $FX/r_cohort_019.pt "R @304 TTI (a6000 run, exact critic)"
run T_0224 T $C/src_rt $FX/t_cohort_014.pt "T @224 TTI (a6000 run, exact critic)"
run W_0512 W $C/src_w $FX/w_cohort_032.pt "W @512 TTI (a6000 run)"
run S_pilot S $HOME/ORAN_S_Training_Optimization $HOME/oran-s-d3b-r1/d3b-r1-20261120T192116Z/checkpoint.pt "S pilot D3b-R1 (2-cell x 12-UE trained; categorical argmax)"
echo "$(date -Is) ALL DONE" >> $O/batch.log
