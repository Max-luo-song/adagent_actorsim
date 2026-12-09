"""Copy a source-only snapshot; never modify the working implementation or jobs."""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil

DEST = Path(__file__).resolve().parents[1]
ROOT = DEST.parent
SUFFIXES = {'.py', '.sh', '.bash', '.c', '.cc', '.cpp', '.cu', '.h', '.hpp',
            '.cuh', '.yaml', '.yml', '.json', '.toml', '.cfg', '.ini', '.in',
            '.md', '.rst', '.txt', '.cmake', '.xml', '.proto', '.pyx', '.pxd'}
SKIP = {'.git', '.pixi', '.teacher-env', '.venv', 'venv', 'env', '.conda',
        '__pycache__', '.cache', 'node_modules', 'site-packages', 'build', 'dist',
        'outputs', 'output', 'logs', 'runs', 'campaigns', 'checkpoints', 'ckpts',
        'lidar_cpt', 'wandb', 'tensorboard', 'credentials', '.aws', '.ssh'}
PRIVATE = ('autonomous-patch-agent', 'v9-cegar-e2e-v1', 'light-agent-v9-', 'patch-agent-v9-')
SECRET = re.compile(rb'(?:sk-[A-Za-z0-9_-]{24,}|-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----)')


def excluded_dir(name):
    return name in SKIP or name.startswith(PRIVATE) or name.endswith('.egg-info')


def main():
    files, skipped = [], []
    for top in ('code', 'integrations', 'waymo23-native-import'):
        for folder, dirs, names in os.walk(ROOT / top, followlinks=False):
            base = Path(folder)
            keep = []
            for name in sorted(dirs):
                p = base / name
                if excluded_dir(name) or p.is_symlink():
                    skipped.append({'path': str(p.relative_to(ROOT)), 'reason': 'excluded_directory_or_symlink'})
                else:
                    keep.append(name)
            dirs[:] = keep
            for name in sorted(names):
                p = base / name
                rel = p.relative_to(ROOT)
                lower = name.lower()
                if p.is_symlink():
                    skipped.append({'path': str(rel), 'reason': 'symlink_not_dereferenced'})
                    continue
                if (p.suffix.lower() not in SUFFIXES and not name.startswith(('LICENSE', 'COPYING', 'NOTICE', 'Dockerfile', 'Makefile'))):
                    continue
                if (lower.startswith(('.env', 'credentials', 'secrets', 'state.', 'candidate_registry', 'validation_'))
                    or '.private.' in lower or '.local.' in lower or p.stat().st_size > 10 * 1024 * 1024):
                    skipped.append({'path': str(rel), 'reason': 'local_record_sensitive_name_or_oversize'})
                    continue
                data = p.read_bytes()
                if SECRET.search(data):
                    skipped.append({'path': str(rel), 'reason': 'possible_secret_not_copied'})
                    continue
                target = DEST / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() and target.read_bytes() != data:
                    raise RuntimeError('Refusing to overwrite changed snapshot: ' + str(rel))
                shutil.copyfile(p, target)
                target.chmod(p.stat().st_mode & 0o777)
                files.append({'path': str(rel), 'bytes': len(data), 'sha256': hashlib.sha256(data).hexdigest()})
    result = {'schema': 'actorsim_source_snapshot_v1', 'source_root': str(ROOT),
              'copied_files': len(files), 'copied_bytes': sum(x['bytes'] for x in files),
              'original_sources_modified': False, 'gpu_invoked': False,
              'files': files, 'excluded': skipped}
    (DEST / 'source_manifest.json').write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items() if k not in ('files', 'excluded')}, indent=2))


if __name__ == '__main__':
    main()
