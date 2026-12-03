"""Real device acceptance, skipped honestly when no NVIDIA CUDA is available."""
import json,os,subprocess,sys
from pathlib import Path
import pytest
import torch
ROOT=Path(__file__).resolve().parents[2]
@pytest.mark.skipif(not torch.cuda.is_available(),reason='NVIDIA CUDA unavailable; real CHPC GPU acceptance pending')
@pytest.mark.parametrize('arch',['R','W','T'])
def test_real_cuda_physical_update(tmp_path,arch):
    path=tmp_path/f'{arch}.json'
    subprocess.run([sys.executable,str(ROOT/'scripts/smoke_rwt_physical.py'),'--architecture',arch,
        '--device','cuda:0','--update','--output',str(path)],check=True,cwd=ROOT,
        env=dict(os.environ,PYTHONHASHSEED='0',CUBLAS_WORKSPACE_CONFIG=':4096:8'))
    row=json.loads(path.read_text());assert row['metrics']['physical_ttis']==7
    assert row['metrics']['offered_bytes']==row['metrics']['timely_bytes']+row['metrics']['failed_bytes']
    assert any(s['accepted'] for s in row['update']['actor'])
    if arch=='T':assert max(d.get('eligible_count',0) for d in row['metrics']['decisions'])>10
