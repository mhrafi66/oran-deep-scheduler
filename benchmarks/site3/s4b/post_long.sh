#!/bin/bash
# Waits for the Stage 4b long run to finish, then analyses it and runs the tests (no GPU needed for these).
cd ~/ORAN_Site3_Deployment_Benchmark
while pgrep -f "python.*closed_loop[.]py" >/dev/null; do sleep 20; done
echo "run finished/stopped at $(date +%T)"
python3 site_bench/s4b/analyze_long.py site_bench/runs/s4b/long_seed60 > site_bench/runs/s4b/long_seed60/long_analysis_stdout.txt 2>&1
echo "analysis rc=$?"
~/miniconda3/envs/oran_scheduler/bin/python -m pytest -q -p no:cacheprovider tests/ > site_bench/runs/s4b/long_seed60/pytest.txt 2>&1
echo "pytest: $(tail -1 site_bench/runs/s4b/long_seed60/pytest.txt)"
echo "POST DONE $(date +%T)"
