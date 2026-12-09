"""Create a portable ZIP from the verified source manifest, without local reports."""
import datetime
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[1]


def main():
    manifest = json.loads((ROOT / 'source_manifest.json').read_text())
    preflight = json.loads((ROOT / 'github_preflight.json').read_text())
    # Potential matches need human review before publishing, even in source code.
    if preflight['potential_secret_locations'] or preflight['large_files']:
        raise RuntimeError('Review github_preflight.json before packaging')
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%dT%H%M%SZ')
    output = ROOT.parent / ('actorsim_source_' + stamp + '.zip')
    paths = [row['path'] for row in manifest['files']]
    paths += ['README.md', 'env.sh', '.gitignore']
    paths += [str(p.relative_to(ROOT)) for p in sorted((ROOT / 'tools').glob('*.py'))]
    expected = {row['path']: row['sha256'] for row in manifest['files']}
    with zipfile.ZipFile(output, 'x', compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        for name in sorted(set(paths)):
            path = ROOT / name
            data = path.read_bytes()
            if name in expected and hashlib.sha256(data).hexdigest() != expected[name]:
                raise RuntimeError('Source changed since verification: ' + name)
            info = zipfile.ZipInfo.from_file(path, arcname='actorsim/' + name)
            info.compress_type = zipfile.ZIP_DEFLATED
            archive.writestr(info, data, compresslevel=6)
        public_manifest = {k: v for k, v in manifest.items() if k not in ('source_root', 'excluded')}
        archive.writestr('actorsim/source_manifest.json', json.dumps(public_manifest, indent=2) + '\n')
    with zipfile.ZipFile(output) as archive:
        bad = archive.testzip()
        if bad:
            raise RuntimeError('ZIP integrity check failed: ' + bad)
        count = len(archive.infolist())
    receipt = {'archive': str(output), 'bytes': output.stat().st_size, 'files': count,
               'sha256': hashlib.sha256(output.read_bytes()).hexdigest(), 'zip_integrity_passed': True,
               'git_invoked': False, 'gpu_invoked': False}
    output.with_suffix('.json').write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt, indent=2))


if __name__ == '__main__':
    main()
