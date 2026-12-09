"""Verify copied sources and lightweight platform entrypoints on CPU."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / 'source_manifest.json').read_text())
    mismatches = []
    for row in manifest['files']:
        p = ROOT / row['path']
        if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != row['sha256']:
            mismatches.append(row['path'])
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', PYTHONDONTWRITEBYTECODE='1',
               HUGSIM_ROOT=str(ROOT), HUGSIM_OUTPUT_ROOT=str(ROOT / 'outputs'),
               HUGSIM_CHAIN_CODE_ROOT=str(ROOT / 'integrations/chain-repair'),
               HUGSIM_EXTERNAL_ROOT=str(ROOT / 'assets/external'), PYTHONPATH=str(ROOT))
    commands = [
        [sys.executable, '-B', '-m', 'integrations._shared.paths', '--help'],
        [sys.executable, '-B', '-c',
         'from integrations._shared.paths import ROOT, expand_string; '
         'p=str(ROOT/"integrations/scene-platform/catalog.json"); '
         'assert expand_string(expand_string(p)) == p; print("nested-root path expansion: OK")'],
        [sys.executable, '-B', 'integrations/scene-platform/cli.py', '--help'],
        [sys.executable, '-B', 'integrations/scene-platform/cli.py', 'tools'],
    ]
    checks = []
    for cmd in commands:
        result = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True, timeout=60)
        checks.append({'command': cmd, 'exit_code': result.returncode,
                       'stdout': result.stdout, 'stderr': result.stderr})
    report = {'copied_files': manifest['copied_files'], 'copied_bytes': manifest['copied_bytes'],
              'hash_mismatches': mismatches, 'checks': checks, 'gpu_invoked': False,
              'passed': not mismatches and all(x['exit_code'] == 0 for x in checks)}
    (ROOT / 'verification.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'checks'}, indent=2))
    for check in checks:
        print('exit=' + str(check['exit_code']) + ' ' + ' '.join(check['command']))
        if check['exit_code']:
            print(check['stderr'][-3000:])
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
