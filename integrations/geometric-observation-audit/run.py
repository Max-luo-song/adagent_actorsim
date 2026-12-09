"""Reuse verified native cache automatically; CPU audit/plot/report need no CUDA."""
import argparse,json,os,subprocess,sys,time,hashlib
from pathlib import Path
LOCAL=Path(__file__).resolve().parent;ROOT=LOCAL.parents[1]

def cache_ready(out):
    protocol=out/'protocol.json';status=out/'native_export_status.json'
    if not protocol.exists()or not status.exists():return False
    p=json.loads(protocol.read_text());s=json.loads(status.read_text())
    if s.get('status')!='completed'or s.get('protocol_sha256')!=hashlib.sha256(protocol.read_bytes()).hexdigest():return False
    return all((out/f'native_{f["index"]:03d}.npz').is_file()and(out/f'native_rgb_{f["index"]:03d}.png').is_file()for f in p['frames'])

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--python',default=sys.executable);p.add_argument('--output',type=Path,default=ROOT/'paper_assets_export/hugsim_vs_lidargs_gpu/geometric_audit_scene0383');p.add_argument('--gpu',default='0');p.add_argument('--skip-export',action='store_true',help='Require completed cached export; never run prepare/export');p.add_argument('--cpu-only',action='store_true',help='Never export; alias of strict cached-only mode');a=p.parse_args();out=a.output.resolve();(out/'logs').mkdir(parents=True,exist_ok=True)
    cached=cache_ready(out)
    if (a.skip_export or a.cpu_only)and not cached:
        print(json.dumps({'status':'missing_or_invalid_native_cache','export_started':False,'reason':'CPU-only/skip-export requires a completed protocol-bound native export'}));return 2
    if not cached and any(out.glob('native_*.npz')):
        print(json.dumps({'status':'inconsistent_partial_cache','export_started':False,'reason':'Inspect cache provenance before replacing existing numeric depth'}));return 2
    env=os.environ.copy();env.update(CUDA_VISIBLE_DEVICES=''if cached else a.gpu,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',MKL_NUM_THREADS='2',MPLCONFIGDIR=str(out/'cache/mpl'))
    stages=['audit','plot','report']if cached else['prepare','export','audit','plot','report'];receipts=[]
    for stage in stages:
        command=[a.python,'-u','-B',str(LOCAL/'study.py'),stage,'--output',str(out)];log=out/'logs'/f'{stage}_ablation.log';start=time.monotonic()
        with log.open('w')as f:
            try:code=subprocess.run(command,stdout=f,stderr=subprocess.STDOUT,env=env,timeout=300).returncode
            except subprocess.TimeoutExpired:code=124;f.write('\nOnly this child reached its 300s limit.\n')
            except OSError as e:code=127;f.write(str(e)+'\n')
        receipt=dict(stage=stage,command=command,exit_code=code,wall_seconds=time.monotonic()-start,log=str(log));receipts.append(receipt)
        payload={'cached_native_export_reused':cached,'prepare_and_export_skipped':cached,'gpu_executed':not cached and any(r['stage']=='export'for r in receipts),'source_sha256':hashlib.sha256((LOCAL/'study.py').read_bytes()).hexdigest(),'stages':receipts}
        tmp=out/'execution_ablation.json.tmp';tmp.write_text(json.dumps(payload,indent=2)+'\n');os.replace(tmp,out/'execution_ablation.json');print(json.dumps(receipt),flush=True)
        if code:return code
    return 0
if __name__=='__main__':raise SystemExit(main())
