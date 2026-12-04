#!/usr/bin/env python3
"""Scan every blob and every layer member of a `docker save` archive for build records.

Standard library only. Fails when it finds:
  - Hugging Face build records: anything under a huggingface xet/ directory, an
    .agent_harnesses.json catalog, or a file with hf_xet JSON log lines;
  - whiteout entries (a later layer hiding bytes that an earlier layer still carries) in
    layers above the base image;
  - any --needle text (for example a build-host name, user name or home path) in any blob,
    layer member, file name or link target. Needles are matched case-insensitively.

  tools/scan_image.py build/submission/algorithm-image.tar [--needle TEXT ...] [--base-layers N]
"""
import argparse
import json
import re
import sys
import tarfile

XET_LOG_LINE = re.compile(rb'\{"timestamp":"\d{4}-\d\d-\d\dT[^"]*","level":"[A-Z]+","fields":\{')
HF_RECORD_PATH = re.compile(r'(^|/)huggingface/(xet/|\.agent_harnesses\.json$)')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('archive')
    parser.add_argument('--needle', action='append', default=[])
    parser.add_argument('--base-layers', type=int, default=None,
                        help='layers that come from the base image (default: from image history)')
    args = parser.parse_args()
    needles = [n.lower().encode() for n in args.needle if n]
    problems, members, blobs = [], 0, 0

    def check_bytes(where, data):
        low = data.lower()
        for needle, raw in zip(needles, args.needle):
            if needle in low:
                problems.append(f'needle {raw!r} in {where}')

    with tarfile.open(args.archive) as outer:
        manifest = json.load(outer.extractfile('manifest.json'))
        if len(manifest) != 1:
            problems.append(f'{len(manifest)} images in archive')
        entry = manifest[0]
        config = json.load(outer.extractfile(entry['Config']))
        history = [h for h in config.get('history', []) if not h.get('empty_layer')]
        base = args.base_layers
        if base is None:  # layers created before the template's first build instruction
            base = next((i for i, h in enumerate(history) if 'WORKDIR' in h.get('created_by', '')
                         or 'requirements.algorithm.txt' in h.get('created_by', '')), 0)
        layers = entry['Layers']
        for member in outer:
            if not member.isfile():
                continue
            blobs += 1
            data = outer.extractfile(member).read()
            check_bytes(f'archive member {member.name}', data)
            if member.name not in layers:
                continue
            position = layers.index(member.name)
            with tarfile.open(fileobj=outer.extractfile(member), mode='r:*') as layer:
                for item in layer:
                    members += 1
                    where = f'layer {position} ({member.name[-20:]}) {item.name}'
                    check_bytes(where + ' [name]', item.name.encode() + b'\0' + item.linkname.encode())
                    name = item.name.removeprefix('./')
                    if HF_RECORD_PATH.search(name):
                        problems.append(f'Hugging Face build record: {where}')
                    if position >= base and item.name.rsplit('/', 1)[-1].startswith('.wh.'):
                        problems.append(f'whiteout above the base image: {where}')
                    if item.isfile():
                        content = layer.extractfile(item).read()
                        check_bytes(where, content)
                        if XET_LOG_LINE.search(content):
                            problems.append(f'hf_xet log lines: {where}')
    for problem in problems:
        print('FAIL:', problem)
    if problems:
        return 1
    print(f'PASS: no build records in {args.archive} ({blobs} archive blobs, {len(layers)} layers, '
          f'{members} layer members, {len(needles)} needles)')
    return 0


if __name__ == '__main__':
    sys.exit(main())
