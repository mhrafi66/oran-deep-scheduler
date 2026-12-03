#!/usr/bin/env bash
set -euo pipefail
: "${ORAN_RWT_CAMPAIGN_ROOT:?Set campaign root}"
for a in r w t; do
  echo "===== ${a^^} ====="
  latest=$(find "$ORAN_RWT_CAMPAIGN_ROOT/$a" -maxdepth 2 -name latest.json -print 2>/dev/null | sort -V | tail -1)
  if [[ -n "$latest" ]]; then
    python - "$latest" <<'PYREAD'
import json,sys
x=json.load(open(sys.argv[1]))
print(f"Committed cohorts: {x['completed']}/512 | main physical TTIs: {x['completed']*16}/8192")
print('Checkpoint:',x['checkpoint'])
PYREAD
  else echo 'No committed cohort yet'; fi
done
