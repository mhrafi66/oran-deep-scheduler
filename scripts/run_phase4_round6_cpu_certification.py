"""Read-only CPU contract certification: evidence only; no automatic GO claim."""
import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    out = Path(args.out).expanduser().resolve()
    if root == out or root in out.parents:
        raise ValueError('Write certification outside the repository')
    files = [
        'src/oran_scheduler/simulator/phase4_packet_world.py',
        'src/oran_scheduler/simulator/phase4_causal_phy.py',
        'src/oran_scheduler/simulator/phase4_objective.py',
        'src/oran_scheduler/simulator/phase4_observation.py',
        'src/oran_scheduler/simulator/phase4_training_world.py',
        'src/oran_scheduler/simulator/phase4_coupled_phy.py',
        'src/oran_scheduler/simulator/phase4_joint_world.py',
        'src/oran_scheduler/simulator/phase4_frequency_geometry.py',
        'src/oran_scheduler/simulator/phase4_experiment_provenance.py',
        'src/oran_scheduler/rl/phase4_trace.py',
    ]
    def git(*a):
        return subprocess.check_output(['git', *a], cwd=root, text=True).strip()
    manifest = {
        'schema':'phase5-round6-certification-v1',
        'source':'snapshot-local-source-hash',
        'branch':git('branch','--show-current'),
        'commit':git('rev-parse','HEAD'),
        'git_status':git('status','--porcelain'),
        'tracked_files_unmodified':not bool(git('status','--porcelain','--untracked-files=no')),
        'python_version':sys.version,
        'files':{p:hashlib.sha256((root/p).read_bytes()).hexdigest() for p in files},
        'limitations':[
            'No architecture R/S/W/X/P/T actor or critic is tested by this command',
            'No trained-policy learning performance or full 21-cell 273-PRB traffic claim',
            'Synthetic unit fixtures are not calibrated field PHY',
            'Legacy Nokia PPO path remains separate from Phase IV opt-in world',
            'Production full-pool radio features and true policy inference still require integration',
        ],
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(manifest, indent=2, sort_keys=True)+'\n')
    print('ROUND6_SOURCE_PROVENANCE_RECORDED')
    print('ROUND6_MANIFEST_PATH', out)
    print('ROUND6_COMMIT', manifest['commit'])
    print('ROUND6_TRACKED_BASE_UNMODIFIED', manifest['tracked_files_unmodified'])
    print('ROUND6_PATCH_UNTRACKED_BEFORE_COMMIT', bool(manifest['git_status']))


if __name__ == '__main__':
    main()
