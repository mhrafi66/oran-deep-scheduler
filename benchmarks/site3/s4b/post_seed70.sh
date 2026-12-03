#!/bin/bash
cd ~/ORAN_Site3_Deployment_Benchmark
while pgrep -f "python.*closed_loop[.]py" >/dev/null; do sleep 20; done
echo "run finished/stopped at $(date +%T)"
python3 site_bench/s4b/analyze_long.py site_bench/runs/s4b/pilotproto_seed70 > site_bench/runs/s4b/pilotproto_seed70/long_analysis_stdout.txt 2>&1; echo "analysis rc=$?"
echo "POST DONE $(date +%T)"
