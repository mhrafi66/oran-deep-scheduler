#!/bin/bash
# Bounded parity corpus (reference vs eager-exact vs graph) over R/W/T, seeds, loads, CSI and pool sizes.
cd ~/ORAN_RWT_Teacher_Optimization
export PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 PYTHONHASHSEED=0 OMP_NUM_THREADS=2 PYTHONPATH=src
PY=~/miniconda3/envs/oran_scheduler/bin/python
run() { echo "== $*"; $PY teacher_opt/parity.py "$@" 2>&1 | grep -v Warn | tail -1; }
run --arch R --cells 3 --ttis 10 --seed 73100011 --tag _train
run --arch W --cells 3 --ttis 10 --seed 73100012 --tag _train
run --arch T --cells 3 --ttis 10 --seed 73100013 --tag _train
run --arch R --cells 2 --ttis 8 --seed 73100021 --over '{"arrival_probability": 0.9, "packet_bytes": 512}' --tag _heavy
run --arch T --cells 2 --ttis 8 --seed 73100022 --over '{"arrival_probability": 0.1, "deadline": 12}' --tag _light
run --arch W --cells 2 --ttis 8 --seed 73100023 --over '{"missing": 0.25, "nmse_db": -8.0, "speed_kmh": 120.0}' --tag _noisycsi
run --arch R --cells 2 --ttis 10 --seed 73100031 --users 8 --tag _smallpool
run --arch T --cells 2 --ttis 10 --seed 73100032 --users 16 --over '{"report_age": 0, "report_period": 1, "missing": 0.0}' --tag _freshcsi
run --arch W --cells 2 --ttis 10 --seed 73100033 --over '{"ack_delay": 1, "deadline": 3, "arrival_probability": 0.95, "packet_bytes": 1500}' --tag _harqheavy
echo CORPUS_DONE
