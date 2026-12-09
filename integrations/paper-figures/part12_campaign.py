#!/usr/bin/env python3
"""Isolated scene job runner. A prepared native-data job is required before training.

Default scope is the two requested pilots. --all explicitly selects the 28-scene
queue; it is never started by protocol preparation or --dry-run.
"""
import argparse
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[2]
RUNS=ROOT/'outputs/paper_part1_2_runs'
PAPER=ROOT/'paper_assets_export/part1_2_reconstruction'

def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2)+'\n'); temp.replace(path)

def gpu_lock(request):
    """Respect external activity as well as this campaign's advisory locks."""
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu',
                                 '--format=csv,noheader,nounits'],text=True)
    directory=RUNS/'gpu_locks'; directory.mkdir(parents=True,exist_ok=True)
    visible=os.environ.get('CUDA_VISIBLE_DEVICES')
    allowed=None if visible is None else {x.strip() for x in visible.split(',') if x.strip()}
    for row in csv.reader(raw.splitlines()):
        index,uuid,memory,util=[s.strip() for s in row]
        if allowed is not None and not ({index,uuid}&allowed): continue
        if request!='auto' and request not in (index,uuid): continue
        if int(memory)>512 or int(util)>5: continue
        handle=(directory/f'{uuid}.lock').open('a+')
        try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError: handle.close(); continue
        # Recheck after lock; a non-cooperating external process can still race.
        used=subprocess.check_output(['nvidia-smi','-i',uuid,'--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'],text=True).strip()
        if used: handle.close(); continue
        return uuid,handle
    raise RuntimeError('No idle GPU satisfying memory<=512 MiB, utilization<=5%, no compute process; no jobs started')

def archived_unchanged(protocol):
    pin=protocol['archived_checkpoint']; st=Path(pin['path']).stat()
    if st.st_size!=pin['bytes'] or st.st_mtime_ns!=pin['mtime_ns']:
        raise RuntimeError('Archived ActorSim checkpoint stat changed: '+pin['path'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--module',choices=['hugsim','lidar'],required=True)
    p.add_argument('--scene',action='append'); p.add_argument('--all',action='store_true')
    p.add_argument('--gpu',default='auto'); p.add_argument('--dry-run',action='store_true')
    p.add_argument('--aggregate',action='store_true')
    a=p.parse_args()
    index=json.loads((RUNS/'protocols/index.json').read_text())
    selected=index if a.all else [r for r in index if r['scene'] in (a.scene or ['621','scene-0000'])]
    if not selected: raise ValueError('No matching locked scenes')
    overview=[]
    for r in selected:
        protocol=json.loads(Path(r['protocol']).read_text()); archived_unchanged(protocol)
        key=f"{r['dataset']}_{r['scene']}"; folder=RUNS/a.module/key
        jobpath=folder/'job.json'; done=folder/'completed.json'
        job=json.loads(jobpath.read_text()) if jobpath.is_file() else None
        status='native_data_adapter_required' if job is None else 'prepared'
        if done.is_file():
            receipt=json.loads(done.read_text())
            if receipt['protocol_sha256']==r['sha256'] and all(Path(x['path']).is_file() and digest(x['path'])==x['sha256'] for x in receipt['outputs']):
                status='completed'
        overview.append(dict(dataset=r['dataset'],scene=r['scene'],status=status,job=str(jobpath),
                             protocol=r['protocol'],test_views=r['test_views']))
        if a.dry_run or a.aggregate or status=='completed': continue
        if job is None:
            raise RuntimeError(f'Native dataset adapter not ready: {jobpath}; see PILOT_READINESS.md. No training launched.')
        if job['protocol_sha256']!=r['sha256']: raise ValueError('Job/protocol mismatch')
        for entry in job['required_inputs']:
            if not Path(entry['path']).is_file() or digest(entry['path'])!=entry['sha256']:
                raise ValueError('Missing/changed frozen native input: '+entry['path'])
        for stage in job['stages']:
            # Stages resume at validated completion boundaries; no partial optimizer
            # resume is implied for native trainers that do not implement it.
            mark=folder/(stage['name']+'.completed.json')
            stage_hash=hashlib.sha256(json.dumps(stage,sort_keys=True).encode()).hexdigest()
            if mark.exists():
                old=json.loads(mark.read_text())
                if old['stage_sha256']==stage_hash and all(Path(x['path']).is_file() and digest(x['path'])==x['sha256'] for x in old['outputs']): continue
                raise RuntimeError('Invalid existing stage receipt; retain for inspection: '+str(mark))
            for target in stage['outputs']:
                if not Path(target).resolve().is_relative_to(RUNS.resolve()):
                    raise ValueError('Training output outside isolated directory')
            uuid,lock=gpu_lock(a.gpu)
            started=time.time(); env=os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=uuid,PYTHONDONTWRITEBYTECODE='1',
                       TORCH_EXTENSIONS_DIR=str(RUNS/'extension_cache'))
            folder.mkdir(parents=True,exist_ok=True)
            try:
                with (folder/(stage['name']+'.log')).open('a') as log:
                    proc=subprocess.run(stage['argv'],cwd=stage['cwd'],env=env,stdout=log,stderr=subprocess.STDOUT)
                archived_unchanged(protocol)
                result=dict(stage_sha256=stage_hash,argv=stage['argv'],gpu=uuid,exit_code=proc.returncode,
                            seconds=time.time()-started,outputs=[])
                if proc.returncode: write(folder/(stage['name']+'.failed.json'),result); raise RuntimeError('Stage failed; inspect isolated log')
                result['outputs']=[dict(path=x,sha256=digest(x)) for x in stage['outputs']]
                write(mark,result)
            finally: lock.close()
        outputs=[x for stage in job['stages'] for x in json.loads((folder/(stage['name']+'.completed.json')).read_text())['outputs']]
        write(done,dict(protocol_sha256=r['sha256'],outputs=outputs))
    write(RUNS/f'{a.module}_queue_status.json',overview)
    print(json.dumps(overview,indent=2))
    if a.aggregate:
        # Only accept freshly measured files with matching locked protocols.
        rows=[]
        for r in selected:
            path=RUNS/a.module/f"{r['dataset']}_{r['scene']}"/'metrics.json'
            if path.is_file():
                data=json.loads(path.read_text())
                if data['protocol_sha256']!=r['sha256']: raise ValueError('Metric protocol mismatch')
                rows.extend(data['rows'])
        write(PAPER/f'{a.module}_new_run_metrics.json',{'rows':rows,'measured_scenes':len({(r['dataset'],r['scene']) for r in rows}),
                    'status':'measured' if rows else 'not_measured_no_completed_native_jobs'})

if __name__=='__main__': main()
