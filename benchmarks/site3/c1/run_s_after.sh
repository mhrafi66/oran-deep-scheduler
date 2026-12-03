#!/bin/bash
O=$HOME/ORAN_Site3_Deployment_Benchmark/site_bench/runs/c1
until grep -q "BATCH DONE" $O/batch1.log; do sleep 15; done
cd $HOME/ORAN_Site3_Deployment_Benchmark/site_bench/c1
export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
echo "$(date -Is) START S_pilot" >> $O/batch1.log
$HOME/miniconda3/envs/oran_scheduler/bin/python -u one_cell_timer.py --arch S --tree $HOME/ORAN_S_Training_Optimization \
  --ckpt $HOME/oran-s-d3b-r1/d3b-r1-20261120T192116Z/checkpoint.pt --label "S pilot D3b-R1 (2-cell x 12-UE trained; categorical argmax)" \
  --fixture /scratch/general/vast/u1472438/c1_fixtures/cell0_fixture.pt --out $O/S_pilot.json >> $O/batch1.log 2>&1
echo "$(date -Is) END S_pilot rc=$?" >> $O/batch1.log; echo "$(date -Is) ALL DONE" >> $O/batch1.log
