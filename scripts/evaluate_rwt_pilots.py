#!/usr/bin/env python3
"""Use the strict pilot loader for matched checkpoint-only physical evaluation."""
import sys
from run_rwt_pilot import main
if __name__=='__main__':
    sys.argv.append('--evaluate-only')
    main()
