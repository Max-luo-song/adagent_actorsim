#!/usr/bin/env python3
"""Stage pure-SH native HUGSIM; change only explicit dataset split selection."""
import argparse
import ast
import difflib
import hashlib
import json
from pathlib import Path
import shutil

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/paper_part1_2_runs/sources/native_hugsim'
DEFAULT='/inspire/hdd3/project/intelligent-driving-agent/public/workspace/lch/HUGSIM'

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--source',default=DEFAULT);a=parser.parse_args()
    source=Path(a.source)
    if OUT.exists():
        manifest=json.loads((OUT/'source_manifest.json').read_text())
        for entry in manifest['files']:
            if sha(OUT/entry['relative_path'])!=entry['staged_sha256']:
                raise ValueError('Existing staged source changed: '+entry['relative_path'])
        print('Existing isolated native source verified:',OUT);return
    OUT.mkdir(parents=True)
    for name in ('scene','gaussian_renderer','utils','configs'):
        shutil.copytree(source/name,OUT/name,ignore=shutil.ignore_patterns('__pycache__','.git'))
    for name in ('train.py','train_ground.py','LICENSE','README.md'):
        shutil.copy2(source/name,OUT/name)
    relative='scene/dataset_readers.py'; target=OUT/relative; before=target.read_text()
    needle="            if data_type == 'kitti360':"
    if before.count(needle)!=1: raise ValueError('Native loader changed; inspect before applying split-only adapter')
    injection='''            # Paper protocol: explicit split overrides the historical index modulo.
            if 'split' in frame:
                if frame['split'] == 'test':
                    test_cam_infos.append(cam_info)
                elif frame['split'] == 'train':
                    train_cam_infos.append(cam_info)
                else:
                    raise ValueError('Unknown explicit frame split: ' + str(frame['split']))
                continue

'''
    # Verify original native local variable names rather than guessing aliases.
    if 'test_cam_infos' not in before or 'train_cam_infos' not in before:
        raise ValueError('Unexpected native split-list names')
    after=before.replace(needle,injection+needle);target.write_text(after)
    ast.parse(after)
    patch=''.join(difflib.unified_diff(before.splitlines(True),after.splitlines(True),
                                     fromfile='native/'+relative,tofile='isolated/'+relative))
    (OUT/'explicit_split_only.patch').write_text(patch)
    entries=[]
    for p in sorted(OUT.rglob('*')):
        if not p.is_file() or p.name=='explicit_split_only.patch':continue
        rel=str(p.relative_to(OUT)); original=source/rel
        if p.suffix=='.py':ast.parse(p.read_text())
        entries.append(dict(relative_path=rel,source_sha256=sha(original),staged_sha256=sha(p)))
    changed=[r['relative_path'] for r in entries if r['source_sha256']!=r['staged_sha256']]
    if changed!=[relative]:raise ValueError('Unexpected native implementation changes: '+str(changed))
    result=dict(source=str(source),staged=str(OUT),files=entries,changed_files=changed,
                architecture='native SH static background + multi-plane ground + rigid vehicles',
                training_executed=False,syntax_checked=True)
    (OUT/'source_manifest.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k!='files'},indent=2))

if __name__=='__main__': main()
