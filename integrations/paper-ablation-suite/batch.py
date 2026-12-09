"""Discover every compatible multimodal sequence, run paired arms, equal-scene aggregation."""
import argparse
import csv
import os
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import support as io
from clean_ab import discover

def aggregate(out,scan):
    import numpy as np
    pairs=[];missing=[]
    for item in scan['usable']:
        key=item.get('sequence_key',f'{item["scene"]:03d}');path=out/'scenes'/key/'summary.json'
        if path.exists():pairs.append(io.read(path))
        else:missing.append(key)
    metrics=['psnr','ssim','lpips','depth_mae','depth_rmse','depth_p95'];rows=[]
    for arm in ['A','B','B_minus_A']:
        for key in metrics:
            values=[r['delta_B_minus_A'][key] if arm=='B_minus_A' else r['arms'][arm][key] for r in pairs]
            rows.append(dict(arm=arm,metric=key,n=len(values),mean=float(np.mean(values)) if values else None,
                std=float(np.std(values,ddof=1)) if len(values)>1 else None))
    io.write(out/'aggregate.json',dict(rows=rows,expected_scenes=len(scan['usable']),completed_scenes=[p['sequence_key'] for p in pairs],
        missing_scenes=missing,complete=not missing,equal_scene_weight=True,std='sample standard deviation ddof=1; null when N<2',
        excluded_sequences=scan['skipped']))
    with (out/'aggregate.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    text='# Exp1 equal-scene paired aggregate\n\n'+f'Completed {len(pairs)}/{len(scan["usable"])} usable scenes. Missing: {missing}. Static SH, 300 steps, not converged platform quality.\n\n| Arm | Metric | Scenes | Mean ± sample std |\n|---|---|---:|---|\n'
    for r in rows:
        value='not available' if r['mean'] is None else f'{r["mean"]:.6f} ± '+('not defined' if r['std'] is None else f'{r["std"]:.6f}')
        text+=f'| {r["arm"]} | {r["metric"]} | {r["n"]} | {value} |\n'
    (out/'REPORT.md').write_text(text)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('stage',choices=['scan','all','aggregate'])
    p.add_argument('--external-root',type=Path,default=io.EXTERNAL);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--dry-run',action='store_true');p.add_argument('--gpu-list',help='Optional physical GPU IDs, e.g. 2,3; otherwise inherit one CUDA_VISIBLE_DEVICES')
    a=p.parse_args();out=io.output(a.output)
    if a.stage=='scan' or not (out/'scan.json').exists():
        checked=discover(a.external_root)
        groups={};skipped=[]
        for item in checked:
            if not item['usable']:skipped.append(item);continue
            key=item.get('sequence_key',f'{item["scene"]:03d}')
            groups[key]=item
        scan=dict(external_root=str(a.external_root.resolve()),usable=list(groups.values()),skipped=skipped)
        io.freeze(out/'scan.json',scan)
    scan=io.read(out/'scan.json')
    if Path(scan['external_root']).resolve()!=a.external_root.resolve():raise ValueError('Scan root changed; choose a new output directory for the new cohort')
    print({'usable_sequences':len(scan['usable']),'first_scene_ids':[s['scene'] for s in scan['usable'][:20]],'skipped':len(scan['skipped'])},flush=True)
    if not scan['usable']:raise RuntimeError('No compatible scene sequences found')
    if a.stage=='scan':return
    if a.stage=='aggregate':aggregate(out,scan);return
    devices=a.gpu_list.split(',') if a.gpu_list else [os.environ.get('CUDA_VISIBLE_DEVICES','0')]
    buckets=[scan['usable'][i::len(devices)] for i in range(len(devices))]
    commands=[]
    for device,items in zip(devices,buckets):
        for item in items:
            dest=out/'scenes'/item.get('sequence_key',f'{item["scene"]:03d}')
            command=[str(io.PY),'-u','-B',str(io.HERE/'clean_ab.py'),'all','--scene',str(item['scene']),'--data',item['data_dir'],'--output',str(dest)]
            commands.append(dict(CUDA_VISIBLE_DEVICES=device,command=command))
    io.write(out/'commands.json',commands)
    if a.dry_run:print('Dry run: '+str(out/'commands.json'));return
    def worker(device,items):
        status=[]
        for item in items:
            io.stop();dest=out/'scenes'/item.get('sequence_key',f'{item["scene"]:03d}');dest.mkdir(parents=True,exist_ok=True)
            command=[str(io.PY),'-u','-B',str(io.HERE/'clean_ab.py'),'all','--scene',str(item['scene']),'--data',item['data_dir'],'--output',str(dest)]
            with (dest/'run.log').open('a') as log:
                r=subprocess.run(command,env=dict(os.environ,CUDA_VISIBLE_DEVICES=device),stdout=log,stderr=subprocess.STDOUT)
            status.append(dict(scene=item['scene'],gpu=device,exit_code=r.returncode))
        return status
    with ThreadPoolExecutor(max_workers=len(devices)) as pool:
        results=list(pool.map(lambda args:worker(*args),zip(devices,buckets)))
    io.write(out/'execution.json',[x for group in results for x in group]);aggregate(out,scan)
    if any(x['exit_code'] for group in results for x in group):raise SystemExit(1)

if __name__=='__main__':main()
