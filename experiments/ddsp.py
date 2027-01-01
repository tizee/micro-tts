"""A small source-filter vocoder on the 10 ms clock of the existing voice.

PYTHONPATH=training python experiments/ddsp.py --minutes 15
The trial uses only the aligned teacher clips, never the last 60 for training.
"""
import argparse
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn
from torch.nn import functional as F

import acoustic
import vocoder
from vocoder import CROP, HOP, MELS, RATE, Block, Critic, fill, mel_loss

DATA = Path('runs/joint/brief.pt')
OUT = Path('runs/vocoder/ddsp')
FFT = 1024
STRIDE = HOP // 2
WINDOW = HOP * 2
BANDS = 64, 24


def interpolation(bands, tract, device):
    """Linear weights on a log frequency axis. Move formants without moving F0."""
    hz = torch.linspace(0, RATE / 2, FFT // 2 + 1, device=device)
    at = torch.log1p(hz / (700 * tract)) / math.log1p(RATE / 1400)
    distance = at.clamp_max(1)[:, None] * (bands - 1) - torch.arange(bands, device=device)
    return (1 - distance.abs()).clamp_min(0).T


def excitation(hz, noise):
    """Band-limited impulse train: closed form sum of unit cosines, with a fractional last harmonic."""
    n = (hz.shape[1] - 1) * HOP
    pitch = F.interpolate(hz[:, None], size=n + 1, mode='linear', align_corners=True)[:, 0]
    turns = (pitch[:, 1:] + pitch[:, :-1]) / (2 * RATE)
    phase = turns.cumsum(1, dtype=torch.float64).remainder(1).float() - 0.5
    limit = 0.47 / turns
    count = limit.floor()
    angle = math.pi * phase
    wave = count * torch.sinc(count * phase) * torch.cos((count + 1) * angle) / torch.sinc(phase)
    wave += (limit - count) * torch.cos(2 * (count + 1) * angle)
    return torch.stack([wave * (2 / limit).sqrt(), noise], 1)


class SourceFilter(nn.Module):
    def __init__(self):
        super().__init__()
        self.envelope = nn.Sequential(nn.Conv1d(MELS + 2, 64, 1), Block(64), Block(64), Block(64),
                                      nn.Conv1d(64, sum(BANDS), 1))
        # Fixed DSP tables are derived at load time, not stored in the model.
        for bands in BANDS:
            self.register_buffer(f'bank{bands}', interpolation(bands, 1, 'cpu'), persistent=False)
        self.register_buffer('window', torch.hann_window(WINDOW) / 2, persistent=False)

    def forward(self, mel, hz, voiced, *, pitch=None, tract=1., cord=1., air=1., noise=None):
        """Predict envelopes at the original pitch. Only the excitation follows pitch edits."""
        n = (mel.size(2) - 1) * HOP
        features = torch.cat([(mel + 5) / 3, (hz[:, None] / 300).log(), voiced[:, None]], 1)
        bands = self.envelope(features) * 2 - 4
        bands = F.interpolate(bands, size=n // STRIDE + 1, mode='linear', align_corners=True)
        spectra = []
        for x, size in zip(bands.split(BANDS, 1), BANDS):
            bank = getattr(self, f'bank{size}') if tract == 1 else interpolation(size, tract, x.device)
            spectra.append(x.transpose(1, 2) @ bank)
        # Causal real cepstrum: keep DC and Nyquist, fold negative quefrencies onto positive ones.
        log_gain = torch.stack(spectra, 1).clamp(-13, 3)
        cep = torch.fft.irfft(log_gain)
        causal = torch.cat([cep[..., :1], 2 * cep[..., 1:FFT // 2], cep[..., FFT // 2:FFT // 2 + 1]], -1)
        response = torch.fft.rfft(causal, n=FFT).exp()
        if noise is None:
            noise = torch.randn(len(mel), n, device=mel.device)
        source = excitation(hz if pitch is None else pitch, noise)
        chunks = F.pad(source, (HOP, HOP)).unfold(-1, WINDOW, STRIDE)
        filtered = torch.fft.rfft(chunks * self.window, n=FFT) * response
        frames = torch.fft.irfft(cord * filtered[:, 0] + air * filtered[:, 1])
        wave = F.fold(frames.transpose(1, 2), (1, n + FFT), (1, FFT), stride=(1, STRIDE))
        return wave[:, 0, 0, HOP:HOP + n]


def batches(clips, device):
    offsets, starts, frames, samples = [], [], 0, 0
    for clip in clips:
        size = len(clip['f0'])
        if len(clip['audio']) != (size - 1) * HOP or size < CROP:
            raise ValueError(f"Invalid training clip: {clip['name']}")
        offsets.append(samples + torch.arange(size) * HOP)
        starts.append(frames + torch.arange(size - CROP + 1))
        samples += len(clip['audio'])
        frames += size
    offsets = torch.cat(offsets).to(device)
    mel = torch.cat([c['mel'] for c in clips], 1).T.contiguous().to(device)
    hz = torch.cat([fill(c['f0']) for c in clips]).to(device)
    voiced = (torch.cat([c['f0'] for c in clips]) > 0).float().to(device)
    audio = torch.cat([c['audio'] for c in clips]).to(device)
    train = torch.cat(starts[:-acoustic.HELD_OUT]).to(device)
    check = torch.stack([s[len(s) // 2] for s in starts[-acoustic.HELD_OUT:]]).to(device)

    def batch(validation=False):
        start = check if validation else train[torch.randint(len(train), (16,), device=device)]
        i = start[:, None] + torch.arange(CROP, device=device)
        j = offsets[start, None] + torch.arange((CROP - 1) * HOP, device=device)
        return (mel[i].transpose(1, 2).float(), hz[i], voiced[i]), audio[j]
    return batch


def adversarial_loss(critics, disc, real, fake):
    """Update the critics, then score the generator against their updated features."""
    critics.requires_grad_(True)
    disc.zero_grad()
    d = sum((c(real)[0] - 1).square().mean() + c(fake.detach())[0].square().mean() for c in critics)
    d.backward()
    disc.step()
    critics.requires_grad_(False)
    loss = 0
    for critic in critics:
        target = critic(real)[1]
        score, maps = critic(fake)
        loss = loss + (score - 1).square().mean() + 2 * sum(F.l1_loss(a, b) for a, b in zip(maps, target)) / len(maps)
    return loss


def train(minutes):
    if not torch.cuda.is_available() or not math.isfinite(minutes) or minutes <= 0:
        raise ValueError('Training needs CUDA and a positive time budget')
    torch.manual_seed(42)
    OUT.mkdir(parents=True, exist_ok=True)
    batch = batches(torch.load(DATA, weights_only=True)['clips'], 'cuda')
    net = SourceFilter().cuda()
    critics = nn.ModuleList([Critic(period=3), Critic(period=7), Critic(fft=512), Critic(fft=1024)]).cuda()
    gen = torch.optim.AdamW(net.parameters(), lr=0.001, betas=(0.8, 0.99))
    disc = torch.optim.AdamW(critics.parameters(), lr=0.0003, betas=(0.8, 0.99))
    inputs, reference = batch(True)
    noise = torch.randn_like(reference)
    start, step = perf_counter(), 0

    @torch.no_grad()
    def report():
        error = mel_loss(net(*inputs, noise=noise), reference).item()
        if not math.isfinite(error):
            raise ValueError('Non-finite validation loss')
        print(f'{step} {perf_counter() - start:.1f}s held-out mel L1={error:.4f}', flush=True)

    print(f'{sum(p.numel() for p in net.parameters())} parameters', flush=True)
    report()
    while (progress := (perf_counter() - start) / (60 * minutes)) < 1:
        gen.param_groups[0]['lr'] = 0.001 * (1 - 0.95 * progress)
        x, real = batch()
        fake = net(*x)
        loss = 15 * mel_loss(fake, real)
        if step >= 800:
            loss = loss + adversarial_loss(critics, disc, real, fake)
        gen.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 5)
        gen.step()
        step += 1
        if step % 1000 == 0:
            report()
            torch.save(net.state_dict(), OUT / 'float.pt')
    if not step:
        raise ValueError('No steps within the time budget')
    report()
    torch.save(net.state_dict(), OUT / 'float.pt')
    vocoder.export(net, OUT / 'filter.bin')
    print(f"{step} steps, {(OUT / 'filter.bin').stat().st_size} bytes")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--minutes', type=float, default=15)
    train(parser.parse_args().minutes)
