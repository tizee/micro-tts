"""Learn phones from aligned teacher spectra. Only joint training uses the frozen classifier.

python phones.py runs/joint/brief.pt runs/joint/phones.pt
"""
import argparse
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import acoustic


def classifier():
    layers = []
    width = acoustic.MELS
    for kernel in (5, 5, 5, 3):
        layers.extend([nn.Conv1d(width, 128, kernel, padding=kernel // 2, bias=False),
                       nn.BatchNorm1d(128), nn.SiLU(), nn.Dropout(0.1)])
        width = 128
    return nn.Sequential(*layers, nn.Conv1d(width, len(acoustic.SYMBOLS), 1))


def frozen(path, device):
    # Loading the classifier must not change which clips joint.py samples.
    with torch.random.fork_rng(devices=[]):
        net = classifier()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    return net.to(device).eval().requires_grad_(False)


def logits(net, mel, batch):
    if net.training:
        gain, tilt = torch.randn(2, len(mel), 1, 1, device=mel.device) * 0.3
        bands = torch.linspace(-1, 1, mel.size(1), device=mel.device)[None, :, None]
        mel = mel + gain + tilt * bands + 0.25 * torch.randn_like(mel)
    # No gradient through padding, even in the context of the last real frame.
    mel = mel.masked_fill(batch['mask'][:, None] == 0, -11.5)
    return net((mel + 5) / 3)


def loss(net, mel, batch):
    labels = batch['symbols'].gather(1, batch['index'])
    error = F.cross_entropy(logits(net, mel, batch), labels, reduction='none')
    # Give short consonants as much weight as vowels. Alignments near the edges are less certain.
    position = batch['place'][:, :, 0]
    frames = batch['target'].gather(1, batch['index']).expm1().clamp_min(1)
    weight = batch['mask'] * (labels > 4) * (1 - (position - 0.5).abs()) / frames
    return (error * weight).sum() / weight.sum().clamp_min(1)


@torch.no_grad()
def check(net, batch):
    net.eval()
    scores = logits(net, batch['mel'], batch)
    symbols, index = batch['symbols'], batch['index']
    # Sum frame scores within each phone. Zero-length phones have no evidence.
    votes = scores.new_zeros(len(scores), scores.size(1), symbols.size(1))
    votes.scatter_add_(2, index[:, None].expand_as(scores), scores * batch['mask'][:, None])
    valid = (symbols > 4) & (batch['target'] > 0)
    right = votes.argmax(1) == symbols
    print(f'held-out phones: {int(right[valid].sum())}/{int(valid.sum())} ({right[valid].float().mean():.1%})')
    for a, b in [('S', 'Z'), ('T', 'D'), ('N', 'NG'), ('K', 'G'), ('in', 'ing')]:
        i, j = acoustic.INDEX[a], acoustic.INDEX[b]
        better = votes[:, i] > votes[:, j]
        first, second = valid & (symbols == i), valid & (symbols == j)
        print(f'{a}/{b} forced choice: {int(better[first].sum())}/{int(first.sum())}, '
              f'{int((~better)[second].sum())}/{int(second.sum())}')


def train(source, output):
    torch.manual_seed(42)
    device = 'cuda'
    clips = torch.load(source, weights_only=True)['clips']
    held = acoustic.HELD_OUT
    train_clips = sorted(clips[:-held], key=lambda c: len(c['f0']))
    validation = acoustic.collate(clips[-held:], device)
    batches = [acoustic.collate(train_clips[i:i + 32], device) for i in range(0, len(train_clips), 32)]
    net = classifier().to(device)
    opt = torch.optim.AdamW(net.parameters(), lr=0.002)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 24 * len(batches))
    for epoch in range(24):
        net.train()
        total = torch.zeros((), device=device)
        for i in torch.randperm(len(batches)).tolist():
            batch = batches[i]
            error = loss(net, batch['mel'], batch)
            opt.zero_grad()
            error.backward()
            opt.step()
            schedule.step()
            total += error.detach()
        if not total.isfinite():
            raise ValueError('Phone classifier diverged')
        if (epoch + 1) % 6 == 0:
            print(f'epoch {epoch + 1}: loss {total / len(batches):.4f}')
            check(net, validation)
    torch.save(net.state_dict(), output)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    train(args.source, args.output)
