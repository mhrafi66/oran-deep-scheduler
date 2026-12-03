#!/bin/bash
# Detached remainder of the GPU work (survives the editor disconnecting). Steps run strictly one after another.
cd ~/ORAN_RT_Training_Optimization
G=e2e_opt/run_guarded.sh; P=~/miniconda3/envs/oran_scheduler/bin/python; R=e2e_opt/results; S=$R/pipeline_status.log
echo "START $(date +%T)" >> $S
# 0. wait for the running T replay to finish (GPU exclusivity)
# (replay already finished; the earlier pgrep wait matched a stale shell command line)
echo "T replay done $(date +%T)" >> $S
# 1. PHY breakdown + CIR cache: original capacity, then enlarged (exactness via digests + RNG)
$G $R/phy_profile.log $P -u e2e_opt/phy_profile.py --ttis 6 --capacity 12
$G $R/phy_profile.log $P -u e2e_opt/phy_profile.py --ttis 6 --capacity 2400
echo "PHY done $(date +%T)" >> $S
# 2. integrated optimized R warm cohort (same entry point/seed as the baseline): shared critic + enlarged CIR cache
ORAN_RT_CRITIC_IMPL=shared ORAN_RT_CIR_CACHE=2400 $G $R/optimized_R.log $P -u e2e_opt/baseline_cohort.py --arch R --tag optimized --capture 0
echo "optimized cohort done $(date +%T)" >> $S
# 3. tests: new critic tests + existing suites on the working tree
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 OMP_NUM_THREADS=1
PYTHONPATH=src:scripts:$(find tests -type d -not -path '*__pycache__*' | tr '\n' ':') timeout 2400 $P -m pytest -p no:cacheprovider -q -rfEs -W ignore tests/rl/test_rt_critic_fast.py > $R/pytest_critic_fast.txt 2>&1
echo "critic tests: $(tail -n 1 $R/pytest_critic_fast.txt) $(date +%T)" >> $S
SUITES=$(sed -n '/^SUITES=/,/x_t_world.py"/p' ~/ORAN_RWT_Teacher_Optimization/teacher_opt/run_existing_suites.sh | tr -d '\\"' | sed 's/SUITES=//')
FILES="tests/rl/test_rwt_teacher_fast.py $(ls $SUITES 2>/dev/null | sort -u | tr '\n' ' ')"
PYTHONPATH=src:scripts:$(find tests -type d -not -path '*__pycache__*' | tr '\n' ':') timeout 3600 $P -m pytest -p no:cacheprovider -q -rfEs -W ignore --basetemp=/tmp/claude-1638699/-uufs-chpc-utah-edu-common-home-u1472438/7448af96-0a1a-4ced-8cba-cc78f69c9948/scratchpad/pt_e2e $FILES > $R/pytest_existing_working.txt 2>&1
echo "existing+teacher tests: $(tail -n 1 $R/pytest_existing_working.txt) $(date +%T)" >> $S
echo "ALL DONE $(date +%T)" >> $S
