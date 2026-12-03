#!/bin/bash
# usage: run_arm.sh ARCH NAME CKPT REFTREE OPTTREE LABEL
cd $HOME/ORAN_Pass1_Inference_20261201/bench; export PYTHONHASHSEED=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
PY=$HOME/miniconda3/envs/oran_scheduler/bin/python; F=/scratch/general/vast/u1472438/c1_fixtures/cell0_fixture.pt; O=../results; L=$O/runs.log
for impl in reference fast graph; do T=$5; [[ $impl == reference ]] && T=$4
  echo "$(date -Is) START $2 $impl" >> $L
  $PY -u pass1_timer.py --arch $1 --impl $impl --tree $T --ckpt $3 --label "$6 [$impl]" --fixture $F --out $O/${2}_${impl}.json >> $L 2>&1
  echo "$(date -Is) END $2 $impl rc=$?" >> $L
done
