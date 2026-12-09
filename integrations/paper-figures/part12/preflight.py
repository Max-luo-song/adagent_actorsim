"""CPU preflight for prepared native-renderer pilots; never trains a model."""
import ast
import hashlib
import importlib.util
import json
from pathlib import Path
from .prepare import load_protocols,key,write
from .raw_lidar import ROOT,RUNS
from .config import hugsim_config

def main():
    errors=[];rows=[]
    frozen=RUNS/'bootstrap/frozen_pilot_inputs.json'
    if not frozen.is_file():errors.append('Missing final native-input freeze: '+str(frozen))
    else:
        for record in json.loads(frozen.read_text()):
            for pin in record['native_inputs']:
                path=Path(pin['path'])
                if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=pin['sha256']:
                    errors.append('Frozen native input changed: '+str(path))
    for item,p in load_protocols(['621','scene-0000']):
        cfg=hugsim_config(p)
        data=RUNS/'hugsim_data'/key(p);lidar=RUNS/'lidar_data'/key(p)
        required=[data/f for f in ('meta_data.json','points3d.ply','ground_points3d.ply','ground_param.pkl','bridge_contract.json')]
        required += [lidar/'manifest.json',RUNS/'bootstrap'/f'cpu_full_loader_{key(p)}.json']
        missing=[str(f) for f in required if not f.is_file()]
        if missing:errors+=missing
        else:
            receipt=json.loads(required[-1].read_text())
            if not receipt.get('passed'):errors.append('CPU loader did not pass: '+str(required[-1]))
            if not receipt.get('native_lidargs_reader_executed'):errors.append('Native LiDAR reader not verified: '+str(required[-1]))
        archive=p['archived_checkpoint'];st=Path(archive['path']).stat()
        if (st.st_size,st.st_mtime_ns)!=(archive['bytes'],archive['mtime_ns']):errors.append('Archived checkpoint changed: '+archive['path'])
        rows.append(dict(dataset=p['dataset'],scene=p['scene'],missing=missing,test_views=len(p['test_samples']),test_lidar_frames=len(p['test_frames']),
                         native_config_all_accessed_fields_present=True,unicycle=bool(cfg.unicycle),uc_opt_pos=bool(cfg.uc_opt_pos),semantic_ce=bool(cfg.semantic)))
    for name in ('torch_scatter','diff_lidargs_surfel_rasterization','chamfer_3D','simple_knn','gsplat','tinycudann'):
        if importlib.util.find_spec(name) is None:errors.append('Missing native dependency: '+name)
    scripts=[]
    for path in Path(__file__).parent.glob('*.py'):ast.parse(path.read_text());scripts.append(str(path))
    result=dict(passed=not errors,scenes=rows,errors=errors,syntax_checked=scripts,
        baseline_scope='controlled shared-data native SH; not exact author preprocessing',
        nuScenes_ray_drop_accuracy_available=False,training_executed=False)
    write(RUNS/'bootstrap/pilot_preflight.json',result);print(json.dumps(result,indent=2))
    if errors:raise SystemExit(2)

if __name__=='__main__':main()
