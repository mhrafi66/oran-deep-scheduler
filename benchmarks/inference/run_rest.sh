#!/bin/bash
cd $HOME/ORAN_Pass1_Inference_20261201/bench
./run_arm.sh W W_0512 /scratch/general/vast/u1472438/c1_fixtures/w_cohort_032.pt /uufs/chpc.utah.edu/common/home/u1472438/ORAN_Campaign21_20261129/src_w $HOME/ORAN_W_Inference_Optimization "W @512 TTI"
./run_arm.sh T T_0224 /scratch/general/vast/u1472438/c1_fixtures/t_cohort_014.pt /uufs/chpc.utah.edu/common/home/u1472438/ORAN_Campaign21_20261129/src_rt $HOME/ORAN_T_Inference_Optimization "T @224 TTI"
./run_arm.sh X XC_0256 /scratch/general/vast/u1472438/oran-campaign21-a800-20261129/xc/milestones/tti_0256.pt /uufs/chpc.utah.edu/common/home/u1472438/ORAN_Campaign21_20261129/src_x $HOME/ORAN_X_Inference_Optimization "X-C @256 TTI"
./run_arm.sh X XC_1024 /scratch/general/vast/u1472438/oran-campaign21-a800-20261129/xc/milestones/tti_1024.pt /uufs/chpc.utah.edu/common/home/u1472438/ORAN_Campaign21_20261129/src_x $HOME/ORAN_X_Inference_Optimization "X-C @1024 TTI"
./run_arm.sh X XA_1024 /scratch/general/vast/u1472438/c1_fixtures/xa_tti_1024.pt /uufs/chpc.utah.edu/common/home/u1472438/ORAN_Campaign21_20261129/src_x $HOME/ORAN_X_Inference_Optimization "X-A @1024 TTI"
./run_arm.sh S S_pilot $HOME/oran-s-d3b-r1/d3b-r1-20261120T192116Z/checkpoint.pt $HOME/ORAN_S_Training_Optimization $HOME/ORAN_S_Inference_Optimization "S pilot D3b-R1"
echo "$(date -Is) REST DONE" >> ../results/runs.log
