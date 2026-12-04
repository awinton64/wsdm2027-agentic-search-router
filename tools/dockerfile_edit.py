#!/usr/bin/env python3
"""The one change Winton Labs makes to the organizer's docker/Dockerfile.algorithm.

The template's weight-download instruction leaves Hugging Face build records in the image:
an hf_xet download log (session and request identifiers, build-host memory figures) under
/opt/models/huggingface/xet/ and a downloaded agent catalog, .agent_harnesses.json. This edit
turns off Hub telemetry for that one command and deletes those records in the same layer,
so their bytes never reach a saved layer. Everything else, including every container setting
(base image, ENV, WORKDIR, USER, CMD) and the downloaded weights, stays as in the template.

  tools/dockerfile_edit.py apply PATH     # edit a pristine organizer copy in place
  tools/dockerfile_edit.py revert PATH    # print the pristine template text (for checking)
"""
import sys
from pathlib import Path

ORIGINAL = (
    'RUN HF_HUB_OFFLINE=0 python -c "from huggingface_hub import snapshot_download; '
    "snapshot_download('BAAI/bge-small-en-v1.5', revision='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a', "
    "allow_patterns=['onnx/model.onnx','tokenizer.json'])\"\n"
)
EDITED = (
    '# Winton Labs edit (the only change to the template): no Hub telemetry, and the download log and\n'
    '# agent catalog that huggingface_hub writes are deleted in this same layer. Same weights.\n'
    'RUN HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 python -c "from huggingface_hub import snapshot_download; '
    "snapshot_download('BAAI/bge-small-en-v1.5', revision='5c38ec7c405ec4b44b94cc5a9bb96e735b38267a', "
    "allow_patterns=['onnx/model.onnx','tokenizer.json'])\" "
    '&& rm -rf /opt/models/huggingface/xet /opt/models/huggingface/.agent_harnesses.json\n'
)


def apply(text):
    if text.count(ORIGINAL) != 1 or EDITED in text:
        raise ValueError('Dockerfile.algorithm is not the pristine organizer template')
    return text.replace(ORIGINAL, EDITED)


def revert(text):
    if text.count(EDITED) != 1:
        raise ValueError('Dockerfile.algorithm does not carry exactly one Winton Labs edit')
    return text.replace(EDITED, ORIGINAL)


if __name__ == '__main__':
    mode, path = sys.argv[1], Path(sys.argv[2])
    if mode == 'apply':
        path.write_text(apply(path.read_text()))
    elif mode == 'revert':
        sys.stdout.write(revert(path.read_text()))
    else:
        sys.exit(__doc__)
