"""Independent experiment I/O and shared-reader/per-GPU writer locking."""
import contextlib
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
PY=ROOT/'code/HUGSIM/.pixi/envs/default/bin/python'
EXTERNAL=Path(os.environ.get('HUGSIM_EXTERNAL_ROOT',ROOT/'assets/external'))
OLD=ROOT/'outputs/exp1_radar_vs_image/scene551_real_ablation/clean_rgb_start_20261124_v4'
SWAP=ROOT/'outputs/gpu_test_service/jobs/unified-open-closed-172-20261022-v4/chain_repair/phase26/novel_swap_distillation_v1/scene551_ego_native3'

def read(p):return json.loads(Path(p).read_text())
def write(p,v):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()
def asset(p):return dict(path=str(Path(p).resolve()),sha256=sha(p))
def verify(p):
    if sha(p['path'])!=p['sha256']:raise ValueError('Changed frozen input: '+p['path'])
def output(p):
    p=Path(p).resolve()
    if 'v9-cegar-e2e-v1' in p.parts or p==OLD or OLD in p.parents or p==SWAP or SWAP in p.parents:
        raise ValueError('Protected existing experiment output')
    p.mkdir(parents=True,exist_ok=True);return p
def freeze(p,v):
    if p.exists() and read(p)!=v:raise ValueError('Existing plan differs; use a fresh output: '+str(p))
    write(p,v)
def pins():return [asset(p) for p in sorted(HERE.glob('*.py'))+sorted(HERE.glob('*.sh'))]

def stop():
    if (ROOT/'outputs/gpu_test_service/STOP').exists():raise RuntimeError('GPU service STOP present')

@contextlib.contextmanager
def gpu():
    import torch
    visible=os.environ.get('CUDA_VISIBLE_DEVICES','0')
    if not visible or ',' in visible:raise ValueError('Bind exactly one GPU using CUDA_VISIBLE_DEVICES')
    if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; GPU work not started')
    stop()
    # Shared reader lock permits A/B on different GPUs; legacy exclusive users
    # are still respected. No existing lock or legacy code is rewritten.
    global_path=ROOT/'outputs/gpu_test_service/worker.lock';global_path.parent.mkdir(parents=True,exist_ok=True)
    with global_path.open('a') as shared:
        fcntl.flock(shared,fcntl.LOCK_SH|fcntl.LOCK_NB)
        def query(field,kind='gpu'):
            return subprocess.run(['nvidia-smi','-i',visible,'--query-'+kind+'='+field,'--format=csv,noheader,nounits'],capture_output=True,text=True,check=True).stdout.strip()
        uuid=query('uuid')
        if not uuid or '\n' in uuid:raise RuntimeError('Ambiguous GPU UUID')
        lock=ROOT/'outputs/paper_ablation_suite/locks'/(uuid+'.lock');lock.parent.mkdir(parents=True,exist_ok=True)
        with lock.open('a') as exclusive:
            fcntl.flock(exclusive,fcntl.LOCK_EX|fcntl.LOCK_NB)
            pids=[p.strip() for p in query('pid','compute-apps').splitlines() if p.strip() and p.strip()!=str(os.getpid())]
            if pids:raise RuntimeError('Selected GPU occupied: '+str(pids))
            yield uuid

def fid_path(value=None):
    paths=[value,os.environ.get('FID_WEIGHTS'),Path.home()/'.cache/torch/hub/checkpoints/weights-inception-2015-12-05-6726825d.pth',
        EXTERNAL/'yx-ufo/motion_trajectory_20261016/fid_assets/hub/checkpoints/pt_inception-2015-12-05-6726825d.pth']
    for p in paths:
        if p and Path(p).is_file():return Path(p).resolve()
    raise FileNotFoundError('Local torch-fidelity Inception weights missing. Set FID_WEIGHTS or --fid-weights. No download/random fallback.')
