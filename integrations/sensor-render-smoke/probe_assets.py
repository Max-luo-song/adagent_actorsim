"""Resolve this diagnostic's source manifest without editing archived inputs."""
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'integrations/scene-platform'))
from platform_io import read,write,asset,sha


def prepare_scene_spec(manifest_path,out):
    manifest=read(manifest_path)
    original_source=manifest['source_report'];source=read(original_source)
    # The renderer loads the native dataset. Its calibration also has pinned
    # hashes in the source report. Use that same dataset for CPU preflight;
    # never trust a relocated source-code directory as an asset root.
    native=Path(source['data_dir'])
    checked=[];missing=[]
    for group in ('intrinsics','extrinsics'):
        for cid in source['camera_ids']:
            relative=f'{group}/{cid}.txt';path=native/relative
            expected=source.get('metadata_sha256',{}).get(relative)
            if not path.is_file():missing.append(str(path));continue
            if not expected:raise ValueError('Source report has no calibration hash: '+relative)
            if sha(path)!=expected:raise ValueError('Native calibration differs from source report: '+str(path))
            checked.append(asset(path))
    if missing:raise FileNotFoundError('Missing native calibrations: '+repr(missing))
    resolved=Path(out)/'resolved_inputs'
    resolved.mkdir(parents=True,exist_ok=True)
    replacement=dict(source,inputs=str(native.resolve()))
    source_path=resolved/'source_report.json'
    new_manifest=dict(manifest,source_report=str(source_path.resolve()))
    manifest_path_out=resolved/'scene_manifest.json'
    for path,value in [(source_path,replacement),(manifest_path_out,new_manifest)]:
        if path.exists() and read(path)!=value:raise ValueError('Existing diagnostic inputs differ; choose a new output directory: '+str(path))
        write(path,value)
    for p in [ROOT/'integrations/sr-hugsim',ROOT/'waymo23-native-import']:
        if str(p) not in sys.path:sys.path.insert(0,str(p))
    from scene_api import SceneSpec
    spec=SceneSpec.read(manifest_path_out)
    resolution=dict(original_manifest=asset(manifest_path),original_source_report=asset(original_source),
        resolved_manifest=asset(manifest_path_out),resolved_source_report=asset(source_path),
        old_declared_inputs=source['inputs'],verified_native_inputs=str(native),calibration_files=checked,
        scene_preflight_passed=True,archived_inputs_modified=False,
        reason='Diagnostic-local manifest points calibration preflight to the same hash-verified native dataset used for rendering')
    write(resolved/'resolution.json',resolution)
    return spec,resolution
