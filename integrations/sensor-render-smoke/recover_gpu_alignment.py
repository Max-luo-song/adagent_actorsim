#!/usr/bin/env python3
"""Recover completed diagnostic render outputs using CPU checks; no re-render."""
import argparse
import json
from pathlib import Path
import sys
import time
import numpy as np
from PIL import Image
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'integrations/scene-platform'))
from platform_io import read,write,verify,asset
from sensor_contracts import configuration
from optional_sensors import sample_cube,FACE_DIRECTIONS,face_rotation
from metrics import alignment


def load_view(folder):
    r=read(folder/'receipt.json')
    verify(r['raw']);verify(r['rgb'])
    with np.load(r['raw']['path'],allow_pickle=False) as z:
        result={k:z[k].copy() for k in z.files}
    result['rgb']=np.asarray(Image.open(r['rgb']['path']))
    result['depth_encoding']=r['depth_encoding']
    if result['depth_encoding']!='expected_camera_z_v1':raise ValueError('Unknown saved depth encoding')
    return result


def recover(out):
    out=Path(out).resolve();began=time.monotonic()
    if (out/'report.json').exists():raise FileExistsError('Existing report retained; no overwrite')
    error=read(out/'run_error.json')
    if "'int' object is not subscriptable" not in error['error']:
        raise ValueError('Recovery only accepts the known final-report variable-shadowing failure')
    check=read(out/'preflight.json');resolution=read(out/'resolved_inputs/resolution.json')
    for key in ['original_manifest','original_source_report','resolved_manifest','resolved_source_report']:verify(resolution[key])
    for a in resolution['calibration_files']:verify(a)
    before={};after={};restored=True
    for name in ['CAM_FRONT_LEFT','CAM_FRONT','CAM_FRONT_RIGHT']:
        before[name]=load_view(out/'fresh/native_before'/name)
        after[name]=load_view(out/'fresh/native_after'/name)
        restored &= all(np.array_equal(before[name][k],after[name][k]) for k in ['rgb','depth','depth_alpha','K','camera_to_world'])
    if not restored:raise ValueError('Saved native before/after differ')
    rows=[];evidence=[]
    for n in check['resolutions']:
        views=[load_view(out/f'fresh/cube_{n}/face_{i}') for i in range(6)]
        c=configuration(dict(enabled=True,cube_resolution=n))
        cloud=sample_cube(views,c)
        scan_path=out/f'fresh/scan_{n}.npz'
        with np.load(scan_path,allow_pickle=False) as z:
            for key,value in cloud.items():
                if not np.array_equal(z[key],value):raise ValueError('Saved/rebuilt scan differs: '+key)
            sensor_world=z['sensor_to_world'].copy();mount=z['sensor_to_ego'].copy()
        for i,view in enumerate(views):
            local=np.eye(4);local[:3,:3]=face_rotation(FACE_DIRECTIONS[i])
            if not np.allclose(view['camera_to_world'],sensor_world@local,atol=1e-8,rtol=0):raise ValueError('Saved cube pose mismatch')
            if view['depth'].shape!=(n,n):raise ValueError('Cube size mismatch')
        for name,v in before.items():
            score,_,_=alignment(cloud['xyz_sensor'],sensor_world,v['camera_to_world'],v['K'],v['depth'],v['depth_alpha'])
            rows.append(dict(cube_resolution=n,camera=name,**score))
        evidence.append(asset(scan_path))
    previous=read(out/'partial_metrics.json')
    if len(previous)!=len(rows):raise ValueError('Partial metric row count differs')
    for a,b in zip(previous,rows):
        for key in a:
            if isinstance(a[key],(int,float)):
                if not np.isclose(a[key],b[key],rtol=1e-10,atol=1e-10):raise ValueError('Metric recomputation differs: '+key)
            elif a[key]!=b[key]:raise ValueError('Metric label differs')
    audits_path=out/'ray_builder_audit.json'
    audit=read(audits_path) if audits_path.exists() else None
    report=dict(status='diagnostic_completed_not_alignment_accepted',scene=check['scene'],source_frame=check['source_frame'],
        rows=rows,native_camera_exactly_restored=bool(restored),fresh_GPU_render=True,
        training_executed=False,decision_model_invoked=False,controller_invoked=False,alignment_accepted=False,
        ray_builder_audit=audit,ray_builder_audit_recovery_note='Original GPU guard ran, but numerical audit was not persisted before the old report writer failed' if audit is None else None,
        source_manifest=resolution['resolved_manifest'],source_resolution=asset(out/'resolved_inputs/resolution.json'),
        recovery=dict(re_rendered=False,all_saved_view_receipts_verified=True,saved_scans_exactly_rebuilt=True,
            metrics_match_original_partial=True,original_run_error=asset(out/'run_error.json'),
            original_run_exit_code=1,cpu_recovery_exit_code=0,wall_seconds=time.monotonic()-began,
            implementation=asset(__file__),scan_files=evidence),
        interpretation='Same scene and poses: increasing cube resolution reduces depth discrepancy. No coordinate correction or geometry acceptance claimed.')
    write(out/'report.json',report)
    print(json.dumps(dict(report=str(out/'report.json'),re_rendered=False,rows=rows),indent=2))
    return report

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('output',type=Path);a=p.parse_args();recover(a.output)
