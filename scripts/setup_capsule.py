"""Install a pinned, unmodified Electron runtime for the optional Windows capsule."""

import argparse, hashlib, os, sys, tempfile, zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
VERSION = '45.5.0'
NAME = f'electron-v{VERSION}-win32-x64.zip'
URL = f'https://github.com/electron/electron/releases/download/v{VERSION}/{NAME}'
SHA = '20155c8b8aa5b1f575f3757bdf21490e0bac2f19a65a26ce9ba99bcf9f2c69bd'
SIZE = 158528093
DEST = ROOT / 'runtime' / f'electron-v{VERSION}'


def digest(p):
    with p.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def correct(p):
    return p.is_file() and p.stat().st_size == SIZE and digest(p) == SHA


def verify(folder):
    here = folder / 'RELEASE.sha256'
    if not here.is_file():
        raise RuntimeError(
            'Existing directory is not a verified installation. Move it aside before retrying.'
        )
    files = here.read_text('utf8').splitlines()
    if not files or not all(
        (folder / n).is_file()
        for n in ['electron.exe', 'LICENSE', 'LICENSES.chromium.html', 'resources/default_app.asar']
    ):
        raise RuntimeError('Incomplete runtime')
    for pair in files:
        want, rel = pair.split('  ', 1)
        file = folder / rel
        if (
            not file.resolve().is_relative_to(folder.resolve())
            or file.is_symlink()
            or digest(file) != want
        ):
            raise RuntimeError('Runtime mismatch: ' + rel)
    if (folder / 'version').read_text('ascii').strip() != VERSION:
        raise RuntimeError('Unexpected Electron version')
    print('Verified Electron', VERSION, len(files), 'files')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive', type=Path, help='Use an official Electron release zip, offline')
    p.add_argument('--verify', action='store_true', help='Check the existing runtime, offline')
    args = p.parse_args()
    if sys.platform != 'win32' or sys.maxsize < 2**32:
        raise SystemExit('Windows x64 required')
    if DEST.exists() or args.verify:
        verify(DEST)
        return
    DEST.parent.mkdir(exist_ok=True)
    archive = args.archive
    if archive:
        if not correct(archive):
            raise ValueError('Incorrect upstream ZIP or hash')
    else:
        cache = Path(os.environ['LOCALAPPDATA']) / 'electron' / 'Cache'
        archive = (
            next((item for item in cache.rglob(NAME) if correct(item)), None) if cache.exists() else None
        )
        if archive is None:
            from fetch import download

            archive = ROOT / 'runtime' / (NAME + '.partial')
            print(
                'Downloading pinned Electron release from GitHub (158.5 MB). Re-run to resume.',
                flush=True,
            )
            download([URL], archive, 0, SIZE, SIZE, SHA)
    if not correct(archive):
        raise RuntimeError('ZIP hash mismatch')
    with tempfile.TemporaryDirectory(dir=DEST.parent, prefix='electron-staging-') as temp:
        folder = Path(temp) / 'runtime'
        folder.mkdir()
        with zipfile.ZipFile(archive) as z:
            if any(not (folder / file).resolve().is_relative_to(folder) for file in z.namelist()):
                raise ValueError('Invalid archive paths')
            z.extractall(folder)
        rows = [
            digest(f) + '  ' + f.relative_to(folder).as_posix()
            for f in sorted(folder.rglob('*'))
            if f.is_file()
        ]
        (folder / 'RELEASE.sha256').write_text('\n'.join(rows) + '\n', 'utf8')
        verify(folder)
        folder.rename(DEST)
    if archive == ROOT / 'runtime' / (NAME + '.partial'):
        archive.unlink()
    print('Ready. Run run-capsule.cmd')


if __name__ == '__main__':
    main()
