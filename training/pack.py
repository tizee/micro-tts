"""Small files: INT8 weights and other data as raw LZMA blocks, without names or headers."""

import lzma
from pathlib import Path

import numpy as np
import torch

FILTERS = [[{'id': lzma.FILTER_LZMA2, 'preset': 9, 'lc': c, 'lp': p, 'pb': p}] for c, p in ((3, 0), (0, 0), (0, 1))]


def squeeze(data):
    packs = [bytes([i]) + lzma.compress(data, format=lzma.FORMAT_RAW, filters=f) for i, f in enumerate(FILTERS)]
    return min(packs, key=len)


def write(path, blocks):
    out = b''
    for data in blocks:
        pack = squeeze(data)
        out += len(pack).to_bytes(3, 'little') + pack
    Path(path).write_bytes(out)


def read(path):
    data, blocks = Path(path).read_bytes(), []
    while data:
        size = int.from_bytes(data[:3], 'little')
        blocks.append(lzma.decompress(data[4:3 + size], format=lzma.FORMAT_RAW, filters=FILTERS[data[3]]))
        data = data[3 + size:]
    return blocks


def weights(net):
    """INT8 weights with one FP16 scale per output row. The few 1D tensors stay in FP16."""
    small, exact = [], []
    for name, value in net.state_dict().items():
        v = value.cpu().numpy()
        if not np.isfinite(v).all():
            raise ValueError(f'Non-finite weight: {name}')
        if v.ndim > 1:
            scale = np.maximum(abs(v.reshape(len(v), -1)).max(axis=1) / 127, 1e-7).astype('f2')
            small.append(np.rint(v / scale.reshape(-1, *[1] * (v.ndim - 1))).clip(-127, 127).astype('i1'))
            v = scale
        exact.append(v.astype('f2'))
    return [b''.join(a.tobytes() for a in part) for part in (small, exact)]


def restore(net, small, exact):
    """Load the two blocks from weights() into a network of the same shape."""
    state, i, j = {}, 0, 0
    for name, value in net.state_dict().items():
        many = value.ndim > 1
        count = len(value) if many else value.numel()
        v = np.frombuffer(exact, 'f2', count, 2 * j).astype('f')
        j += count
        if many:
            v = np.frombuffer(small, 'i1', value.numel(), i).reshape(value.shape) * v.reshape(-1, *[1] * (value.ndim - 1))
            i += value.numel()
        state[name] = torch.from_numpy(v.reshape(value.shape))
    if i != len(small) or 2 * j != len(exact):
        raise ValueError('The file does not fit this network')
    net.load_state_dict(state)
    return net.eval()
