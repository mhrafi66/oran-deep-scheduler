#!/bin/bash
# B with host-resident cell state (native act_portfolio_world moves only what it needs). Graph impl only; parity vs reference.
cd $HOME/ORAN_Pass1_Inference_20261201/bench; export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
PY=$HOME/miniconda3/envs/oran_scheduler/bin/python; F=/scratch/general/vast/u1472438/c1_fixtures/cell0_fixture.pt; L=../results/runs.log
h() { echo "$(date -Is) START $2 graph-hoststate" >> $L; $PY -u pass1_timer.py --arch $1 --impl graph --b-state host --tree $4 --ckpt $3 --label "$5 [graph, B host-state]" --fixture $F --out ../results/${2}_graph_host.json >> $L 2>&1; echo "$(date -Is) END $2 graph-hoststate rc=$?" >> $L; }
h R R_0304 /scratch/general/vast/u1472438/c1_fixtures/r_cohort_019.pt $HOME/ORAN_R_Inference_Optimization "R @304 TTI"
h W W_0512 /scratch/general/vast/u1472438/c1_fixtures/w_cohort_032.pt $HOME/ORAN_W_Inference_Optimization "W @512 TTI"
h T T_0224 /scratch/general/vast/u1472438/c1_fixtures/t_cohort_014.pt $HOME/ORAN_T_Inference_Optimization "T @224 TTI"
h X XC_0256 /scratch/general/vast/u1472438/oran-campaign21-a800-20261129/xc/milestones/tti_0256.pt $HOME/ORAN_X_Inference_Optimization "X-C @256 TTI"
h X XC_1024 /scratch/general/vast/u1472438/oran-campaign21-a800-20261129/xc/milestones/tti_1024.pt $HOME/ORAN_X_Inference_Optimization "X-C @1024 TTI"
h X XA_1024 /scratch/general/vast/u1472438/c1_fixtures/xa_tti_1024.pt $HOME/ORAN_X_Inference_Optimization "X-A @1024 TTI"
h S S_pilot $HOME/oran-s-d3b-r1/d3b-r1-20261120T192116Z/checkpoint.pt $HOME/ORAN_S_Inference_Optimization "S pilot D3b-R1"
echo "$(date -Is) HOSTSTATE DONE" >> $L
