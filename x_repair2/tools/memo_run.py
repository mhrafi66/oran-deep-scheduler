"""Run a source script (x_replicate_train.py / x_eval_unit.py) with the deterministic CIR memo installed (scratch-only
performance harness; the PHY source is unchanged). Usage: memo_run.py SOURCE_ROOT SCRIPT [args...]"""
import sys, runpy
root, script = sys.argv[1], sys.argv[2]
for p in (root + '/scripts', root + '/src', root):
    sys.path.insert(0, p)
sys.path.insert(0, '/home/claude/x2/scratch')
import cirmemo
cirmemo.install()
sys.argv = [script] + sys.argv[3:]
runpy.run_path(script, run_name='__main__')
