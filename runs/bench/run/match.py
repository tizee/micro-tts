"""Tune the vocoder on spectra that the text network predicts. Until now it only learned from real ones.

PYTHONPATH=training .venv/bin/python runs/bench/run/match.py prepare     on the Mac, writes runs/vocoder/match/data.pt
python match.py train --minutes 60                                       on the PC, writes runs/vocoder/match/tomorin.bin
"""
import argparse
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import acoustic
import vocoder
from vocoder import CROP, HOP, LEVEL, RATE, fill, inputs, mel_loss

OUT = Path('runs/vocoder/match')
VARIANTS = 3  # Predictions per clip, each with other dropout. Without it, spectra of known clips are too good.
RATES = 2e-4, 2e-4


def attach(clips, folder):
    """Add the sound to every clip of acoustic.py, cut to fit its spectrum."""
    import soundfile as sf
    from scipy.signal import resample_poly
    for c in clips:
        x, rate = sf.read(f"{folder}/{c['name']}.wav", dtype='float32', always_2d=True)
        x = x.mean(axis=1)
        x = torch.from_numpy(resample_poly(x * (LEVEL / np.sqrt(np.mean(x**2))), RATE, rate).astype('f'))
        mel, n = vocoder.log_mel(x), c['mel'].shape[1]
        # acoustic.py cut silence from the start but did not store how much.
        miss = [float((mel[:, h:h + n] - c['mel']).abs().mean()) for h in range(mel.shape[1] - n + 1)]
        head = int(np.argmin(miss))
        if miss[head] > 0.01:
            raise ValueError(f"{c['name']} does not fit its spectrum: {miss[head]:.3f}")
        c['audio'] = x[head * HOP:(head + n - 1) * HOP].clone()
        if len(c['audio']) != (n - 1) * HOP:
            raise ValueError(f"{c['name']} is too short")
    return clips


def prepare():
    clips = attach(torch.load('runs/acoustic/round3/data.pt', weights_only=True), 'runs/corpus-bi3/target')
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(dict(clips=clips, dry=torch.load('runs/vocoder/dry.pt', weights_only=True),
                    text=torch.from_numpy(np.fromfile(acoustic.VOICE, 'u1')), net=torch.load('runs/vocoder/float.pt', map_location='cpu'),
                    critics=torch.load('runs/vocoder/critics.pt', map_location='cpu')), OUT / 'data.pt')
    print(f'{len(clips)} clips, {(OUT / "data.pt").stat().st_size} bytes')


@torch.no_grad()
def predict(net, c, device):
    """The spectrum for the real lengths and the real pitch, with the breath noise of synthesize()."""
    x, _ = net.encode(c['symbols'][None].to(device), c['tones'][None].to(device))
    index, place = acoustic.expand(c['frames'])
    f0 = c['f0'].to(device)
    mel = net.decode(x, index[None].to(device), place[None].to(device), f0[None])[0][0]
    return mel + 0.3 * torch.randn_like(mel) * (f0 <= 0)


def train(minutes):
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.manual_seed(42)
    data = torch.load(OUT / 'data.pt', weights_only=True)
    clips, held = data['clips'], acoustic.HELD_OUT
    (OUT / 'text.bin').write_bytes(data['text'].numpy().tobytes())
    text = vocoder.load_int8(acoustic.Acoustic(), OUT / 'text.bin').to(device)

    # One long tape of frames per kind of input. Every frame knows its sample on the tape of sound.
    dry_audio, dry_mel, dry_f0 = data['dry']
    sound, hz, voiced, frame, firsts, samples, frames = [dry_audio], [fill(dry_f0)], [(dry_f0 > 0).float()], [], [], 0, 0
    first = np.arange(len(dry_f0) - CROP + 1)
    dry = torch.from_numpy(first[np.convolve(vocoder.held_out_mask(len(dry_f0)), np.ones(CROP), mode='valid') == 0])
    frame.append(torch.arange(len(dry_f0)) * HOP)
    samples, frames = len(dry_audio), len(dry_f0)
    tapes = [[dry_mel.half().to(device)] for _ in range(VARIANTS + 1)]  # Tape 0 is real, the others are predicted.
    for i, c in enumerate(clips):
        n = len(c['f0'])
        firsts.append(torch.arange(n - CROP + 1) + frames)
        frame.append(torch.arange(n) * HOP + samples)
        sound.append(c['audio'])
        hz.append(fill(c['f0']))
        voiced.append((c['f0'] > 0).float())
        frames, samples = frames + n, samples + len(c['audio'])
        tapes[0].append(c['mel'].to(device))
        text.train(i < len(clips) - held)
        for tape in tapes[1:]:
            tape.append(predict(text, c, device).half())
    tapes = [torch.cat(t, dim=1) for t in tapes]
    sound, hz, voiced, frame = torch.cat(sound).to(device), torch.cat(hz).to(device), torch.cat(voiced).to(device), torch.cat(frame)
    pool, check = torch.cat(firsts[:-held]), torch.cat([f[::CROP] for f in firsts[-held:]])

    def batch(first, tape):
        i = first.to(device)[:, None] + torch.arange(CROP, device=device)
        j = frame[first].to(device)[:, None] + torch.arange((CROP - 1) * HOP, device=device)
        return inputs(tapes[tape][:, i].transpose(0, 1).float(), hz[i], voiced[i]), sound[j]

    net = vocoder.Vocoder().to(device)
    net.load_state_dict(data['net'])
    critics = nn.ModuleList([*(vocoder.Critic(period=p) for p in (2, 3, 5, 7, 11)),
                             *(vocoder.Critic(fft=n) for n in (512, 1024, 2048))]).to(device)
    critics.load_state_dict(data['critics'])
    g_opt = torch.optim.AdamW(net.parameters(), RATES[0], betas=(0.8, 0.99))
    d_opt = torch.optim.AdamW(critics.parameters(), RATES[1], betas=(0.8, 0.99))
    pick = lambda p, n: p[torch.randint(len(p), (n,))]

    @torch.no_grad()
    def report(step, start):
        error = [np.mean([mel_loss(net(x), y).item() for x, y in (batch(f, t) for f in check.split(64))]) for t in (0, 1)]
        if not np.isfinite(error).all():
            raise ValueError('Training diverged')
        print(f'{step} {perf_counter()-start:.0f}s held-out mel L1 real={error[0]:.4f} predicted={error[1]:.4f}', flush=True)

    print(f'{len(clips)} clips, {len(pool)} crops, {device}', flush=True)
    start, step, budget = perf_counter(), 0, minutes * 60
    report(0, start)
    while (progress := (perf_counter() - start) / budget) < 1:
        for opt, base in zip((g_opt, d_opt), RATES):
            opt.param_groups[0]['lr'] = base * (0.05 + 0.95 * (1 - progress))
        # Half predicted. The real spectra keep the timbre that the listener accepted.
        parts = [batch(pick(pool, 8), 1 + step % VARIANTS), batch(pick(pool, 4), 0), batch(pick(dry, 4), 0)]
        x, real = (torch.cat(p) for p in zip(*parts))
        fake = net(x)
        d_loss = sum(((c(real)[0] - 1)**2).mean() + (c(fake.detach())[0]**2).mean() for c in critics)
        d_opt.zero_grad()
        d_loss.backward()
        d_opt.step()
        loss = 15 * mel_loss(fake, real)
        for critic in critics:
            with torch.no_grad():
                target = critic(real)[1]
            score, maps = critic(fake)
            loss = loss + ((score - 1)**2).mean() + 2 * sum(F.l1_loss(a, b) for a, b in zip(maps, target)) / len(maps)
        g_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 10)
        g_opt.step()
        step += 1
        if step % 1000 == 0:
            report(step, start)
            torch.save(net.state_dict(), OUT / 'float.pt')
            vocoder.export(net, OUT / 'tomorin.bin')
    report(step, start)
    torch.save(net.state_dict(), OUT / 'float.pt')
    vocoder.export(net, OUT / 'tomorin.bin')
    print(f'{step} steps, {OUT / "tomorin.bin"}: {(OUT / "tomorin.bin").stat().st_size} bytes')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('prepare')
    sub.add_parser('train').add_argument('--minutes', type=float, required=True)
    args = parser.parse_args()
    prepare() if args.mode == 'prepare' else train(args.minutes)
