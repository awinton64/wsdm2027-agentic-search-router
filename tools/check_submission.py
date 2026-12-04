#!/usr/bin/env python3
"""Validate submission.zip against the WSDM Cup 2027 Agentic Search checklist.

Standard library only. Checks:
  1. Exactly five top-level items; docker/ holds exactly the two allowed files; no data/,
     resources/, results/, .git, caches or a wrapping submission/ folder.
  2. Every organizer file matches tools/starter-kit.lock byte for byte, except that
     docker/Dockerfile.algorithm must carry exactly the one edit in tools/dockerfile_edit.py
     and match the lock once that edit is reverted.
  3. Every other file under algorithms/ is one of this repository's method files and is
     byte-identical to the repository copy (with --repo).
  4. README.md states the image tag, the method path and the exact build command.
  5. algorithm-image.tar is a docker-save archive for linux/amd64 with the tag, no declared
     volumes, the template user and command, and an /app/algorithms tree identical to the zip.
  6. No credential-shaped strings or local home paths in the source files.

Usage: tools/check_submission.py build/submission.zip --tag winton-labs-router:r2 [--repo .]
"""
import argparse
import hashlib
import json
import re
import sys
import tarfile
import tempfile
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dockerfile_edit  # noqa: E402

TOP = {'algorithm-image.tar', 'algorithms', 'docker', '.dockerignore', 'README.md'}
DOCKER_FILES = {'docker/Dockerfile.algorithm', 'docker/requirements.algorithm.txt'}
METHOD = 'algorithms/methods/router.py'
OURS_PREFIXES = ('algorithms/wl_router/',)
FORBIDDEN = re.compile(r'(^|/)(data|resources|results|submission|\.git|__pycache__)(/|$)|\.pyc$|\.DS_Store$')
SECRETS = re.compile(r'hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}'
                     r'|-----BEGIN [A-Z ]*PRIVATE KEY-----|/Users/[a-z]|/home/[a-z]|@gmail\.com')


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('zip', type=Path)
    parser.add_argument('--tag', required=True)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    errors, notes = [], []
    lock = {}
    for line in (args.repo / 'tools/starter-kit.lock').read_text().splitlines():
        if line and not line.startswith('#'):
            digest, path = line.split(None, 1)
            lock[path] = digest

    with zipfile.ZipFile(args.zip) as archive:
        infos = [i for i in archive.infolist()]
        names = [i.filename for i in infos]
        files = {i.filename: i for i in infos if not i.is_dir()}
        top = {n.split('/', 1)[0] for n in names}
        if top != TOP:
            errors.append(f'top-level items {sorted(top)} != {sorted(TOP)}')
        for name in names:
            if FORBIDDEN.search(name):
                errors.append(f'forbidden path in zip: {name}')
        docker_files = {n for n in files if n.startswith('docker/')}
        if docker_files != DOCKER_FILES:
            errors.append(f'docker/ holds {sorted(docker_files)}')
        for path, digest in lock.items():
            if path not in files:
                errors.append(f'missing organizer file {path}')
            elif path == 'docker/Dockerfile.algorithm':
                try:
                    pristine = dockerfile_edit.revert(archive.read(path).decode('utf-8')).encode('utf-8')
                except ValueError as error:
                    errors.append(f'{path}: {error}')
                else:
                    if sha(pristine) != digest:
                        errors.append(f'{path} differs from the template beyond the documented edit')
                    else:
                        notes.append(f'{path}: template plus the one documented edit')
            elif sha(archive.read(path)) != digest:
                errors.append(f'organizer file modified: {path}')
        ours = sorted(n for n in files if n.startswith('algorithms/') and n not in lock)
        for name in ours:
            if name != METHOD and not name.startswith(OURS_PREFIXES):
                errors.append(f'unexpected file under algorithms/: {name}')
                continue
            repo_copy = args.repo / name
            if not repo_copy.is_file() or repo_copy.read_bytes() != archive.read(name):
                errors.append(f'{name} differs from the repository copy')
        if METHOD not in files:
            errors.append(f'missing method entry point {METHOD}')
        readme = archive.read('README.md').decode('utf-8') if 'README.md' in files else ''
        if (args.repo / 'README.md').is_file() and readme.encode() != (args.repo / 'README.md').read_bytes():
            errors.append('README.md differs from the repository README.md')
        build = f'docker build --platform linux/amd64 -f docker/Dockerfile.algorithm -t {args.tag} .'
        for needle in (args.tag, METHOD, build):
            if needle not in readme:
                errors.append(f'README.md does not state: {needle}')
        for name in files:
            if name == 'algorithm-image.tar':
                continue
            text = archive.read(name).decode('utf-8', 'replace')
            for match in SECRETS.finditer(text):
                errors.append(f'credential or local path pattern in {name}: {match.group(0)[:12]}...')
        zip_algorithms = {n: archive.read(n) for n in files if n.startswith('algorithms/')}

        with tempfile.TemporaryDirectory() as temporary:
            image_path = Path(archive.extract('algorithm-image.tar', temporary))
            notes.append(f'image tar {image_path.stat().st_size / 1e6:.1f} MB')
            with tarfile.open(image_path) as image:
                manifest = json.load(image.extractfile('manifest.json'))
                if len(manifest) != 1:
                    errors.append(f'image tar holds {len(manifest)} images, expected 1')
                entry = manifest[0]
                if f'{args.tag}' not in (entry.get('RepoTags') or []) and \
                        f'docker.io/library/{args.tag}' not in (entry.get('RepoTags') or []):
                    errors.append(f'tag {args.tag} not in RepoTags {entry.get("RepoTags")}')
                config = json.load(image.extractfile(entry['Config']))
                if (config.get('os'), config.get('architecture')) != ('linux', 'amd64'):
                    errors.append(f'image platform {config.get("os")}/{config.get("architecture")}')
                runtime = config.get('config', {})
                if runtime.get('Volumes'):
                    errors.append('image declares volumes')
                if runtime.get('User') != '10002:10002':
                    errors.append(f'image user {runtime.get("User")}')
                if runtime.get('Cmd') != ['python', '-m', 'algorithms.service']:
                    errors.append(f'image command {runtime.get("Cmd")}')
                notes.append('image config sha256:' + entry['Config'].rsplit('/', 1)[-1].removesuffix('.json'))
                in_image = {}
                for layer_name in entry['Layers']:
                    with tarfile.open(fileobj=image.extractfile(layer_name), mode='r:*') as layer:
                        for member in layer:
                            path = member.name.removeprefix('./')
                            if path.startswith('app/algorithms/') and member.isfile():
                                in_image[path.removeprefix('app/')] = layer.extractfile(member).read()
            in_image = {k: v for k, v in in_image.items() if '__pycache__' not in k}
            if in_image != zip_algorithms:
                only_image = sorted(set(in_image) - set(zip_algorithms))
                only_zip = sorted(set(zip_algorithms) - set(in_image))
                changed = sorted(k for k in set(in_image) & set(zip_algorithms) if in_image[k] != zip_algorithms[k])
                errors.append(f'/app/algorithms in image differs from zip: only image {only_image}, '
                              f'only zip {only_zip}, changed {changed}')
            else:
                notes.append(f'/app/algorithms in image equals zip ({len(in_image)} files)')

    for note in notes:
        print('note:', note)
    for error in errors:
        print('FAIL:', error)
    if errors:
        return 1
    print(f'PASS: {args.zip} ({len(lock)} organizer files verified, {len(ours)} method files, platform linux/amd64)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
