"""Exact, typed content hashes and ordered, fail-closed trace comparison."""
import dataclasses
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np


def digest(value):
    h = hashlib.sha256()

    def add(tag, data=b''):
        h.update(tag + struct.pack('>Q', len(data)) + data)

    def visit(x):
        torch = sys.modules.get('torch')
        if torch is not None and isinstance(x, torch.Tensor):
            y = x.detach().resolve_conj().resolve_neg().cpu().contiguous()
            add(b'T', str(y.dtype).encode())
            visit(tuple(y.shape))
            add(b'B', y.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, np.ndarray):
            add(b'A', x.dtype.str.encode())
            visit(tuple(x.shape))
            add(b'B', x.tobytes('C'))
        elif dataclasses.is_dataclass(x):
            add(b'D', type(x).__qualname__.encode())
            visit({f.name: getattr(x, f.name) for f in dataclasses.fields(x)})
        elif isinstance(x, dict):
            add(b'M', struct.pack('>Q', len(x)))
            for k in sorted(x, key=digest):
                visit(k)
                visit(x[k])
        elif isinstance(x, (set, frozenset, list, tuple)):
            add({list:b'L', tuple:b'Q', set:b'S', frozenset:b'F'}[type(x)], struct.pack('>Q', len(x)))
            for item in (sorted(x, key=digest) if isinstance(x, (set, frozenset)) else x):
                visit(item)
        elif isinstance(x, np.generic):
            visit(np.asarray(x))
        elif x is None:
            add(b'N')
        elif type(x) is bool:
            add(b'Z', bytes([x]))
        elif type(x) is int:
            add(b'I', str(x).encode())
        elif type(x) is float:
            add(b'R', struct.pack('>d', x))
        elif isinstance(x, str):
            add(b'U', x.encode())
        else:
            raise TypeError(f'Untracked trace data: {type(x)}')

    visit(value)
    return h.hexdigest()


class Recorder:
    def __init__(self, stream):
        self.stream = stream
        self.seq = 0

    def emit(self, stage, value):
        row = dict(seq=self.seq, stage=stage, sha256=digest(value))
        self.stream.write(json.dumps(row) + '\n')
        self.stream.flush()
        self.seq += 1


def compare(left, right):
    def read(path):
        with Path(path).open() as f:
            rows = [json.loads(line) for line in f]
        if not rows or rows[-1]['stage'] != 'completed':
            raise ValueError(f'Missing completed trace in {path}')
        if any(row['seq'] != i for i, row in enumerate(rows)):
            raise ValueError(f'Invalid event order in {path}')
        return rows

    a, b = read(left), read(right)
    mismatches = []
    for i in range(max(len(a), len(b))):
        x = a[i] if i < len(a) else None
        y = b[i] if i < len(b) else None
        if x != y:
            mismatches.append(dict(index=i, left=x, right=y))
            break
    # Additional aligned diagnostic markers distinguish unused stream entropy
    # from model, published observation, action and physics differences.
    def stages(rows):
        return {r['stage']: r['sha256'] for r in rows}
    aa, bb = stages(a), stages(b)
    same_stage_differences = [k for k in aa if k in bb and aa[k] != bb[k]]
    return dict(passed=not mismatches, events=[len(a), len(b)],
                first_difference=mismatches[0] if mismatches else None,
                differing_aligned_stages=same_stage_differences[:80])
