"""Train a sub-1 MB single-speaker vocoder on the dry recording and teacher speech.

.venv/bin/python training/vocoder.py train --minutes 480 --init runs/vocoder/v1/float.pt
.venv/bin/python training/vocoder.py render runs/rvc/zero/06.wav ...

Mel + F0 go in, a complex spectrum comes out. The network predicts phase, which
WORLD and the hand-written pulse source got audibly wrong.
"""

import argparse
from pathlib import Path
from time import perf_counter

import librosa
import numpy as np
import soundfile as sf
import torch
from scipy import signal
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.parametrizations import weight_norm

RATE, HOP, FFT, MELS, HARMONICS = 24000, 240, 960, 80, 32
OUT = Path('runs/vocoder')
DRY = Path('audio-data/tomorin-dry.wav')
CORPUS = Path('runs/corpus')
CHECKPOINT = OUT / 'float.pt'
MODEL = OUT / 'tomorin.npz'
HELD_OUT = [(783.73, 791.08), (955.04, 964.27)]  # Seconds, as in voice.py.
SPEECH_CHECK = 20  # Teacher clips kept out of training.
CROP = 51  # Frames, giving exactly half a second of audio.


def stft(x, fft, hop):
    window = torch.hann_window(fft, device=x.device)
    return torch.stft(x, fft, hop, window=window, return_complex=True)


def mel_bank(fft, mels, device):
    return torch.tensor(librosa.filters.mel(sr=RATE, n_fft=fft, n_mels=mels), device=device)


def log_mel(x, fft=FFT, hop=HOP, mels=MELS):
    return torch.log((mel_bank(fft, mels, x.device) @ stft(x, fft, hop).abs()).clamp_min(1e-5))


def pitch_session():
    # Imported here so that training from cached features needs no RVC files.
    import onnxruntime as ort

    from rmvpe import ASSETS
    return ort.InferenceSession(str(ASSETS / 'rmvpe.onnx'), providers=['CPUExecutionProvider'])


def analyze(path, session, level=None):
    """Return 24 kHz audio, log mel and F0 on a shared 10 ms frame clock."""
    from rmvpe import pitch
    x, rate = sf.read(path, dtype='float32', always_2d=True)
    x = x.mean(axis=1)
    if len(x) < rate or not np.isfinite(x).all() or not x.any():
        raise ValueError(f'Invalid speech: {path}')
    if level is not None:
        x = x * (level / np.sqrt(np.mean(x**2)))
    audio = signal.resample_poly(x, RATE, rate).astype('f')
    low = signal.resample_poly(x, 16000, rate).astype('f')
    step = 60 * 16000
    starts = range(0, max(len(low) - 16000, 1), step)
    f0 = []
    for s in starts:
        last = s == starts[-1]
        track = pitch(session, low[s:] if last else low[s:s + step])[0]
        f0.append(track if last else track[:step // 160])
    f0 = torch.cat(f0)
    mel = log_mel(torch.from_numpy(audio))
    n = min(mel.shape[1], len(f0), len(audio) // HOP + 1)
    return torch.from_numpy(audio[:(n - 1) * HOP]), mel[:, :n], f0[:n]


def fill(f0):
    # Hold a pitch through unvoiced frames so the oscillator phase stays continuous.
    voiced = np.flatnonzero(f0.numpy() > 0)
    return torch.from_numpy(np.interp(np.arange(len(f0)), voiced, f0.numpy()[voiced]).astype('f'))


def inputs(mel, pitch_hz, voiced):
    # Average neighbouring frames, so harmonics stay aligned while the pitch glides.
    mean = (pitch_hz + F.pad(pitch_hz, (1, 0), mode='replicate')[:, :-1]) / 2
    cycles = torch.cumsum(mean * HOP / RATE, dim=-1)
    k = torch.arange(1, HARMONICS + 1, device=mel.device)[None, :, None]
    angle = 2 * torch.pi * ((cycles[:, None] * k) % 1)
    voiced = voiced[:, None]
    gate = voiced * (k * pitch_hz[:, None] < RATE / 2)
    return torch.cat([(mel + 5) / 3, voiced, torch.log(pitch_hz[:, None] / 300),
                      torch.cos(angle) * gate, torch.sin(angle) * gate], dim=1)


class Block(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.depth = nn.Conv1d(width, width, 7, padding=3, groups=width)
        self.norm = nn.LayerNorm(width)
        self.up = nn.Linear(width, 2 * width)
        self.down = nn.Linear(2 * width, width)
        self.scale = nn.Parameter(torch.full((width,), 0.2))

    def forward(self, x):
        y = self.norm(self.depth(x).transpose(1, 2))
        return x + (self.scale * self.down(F.gelu(self.up(y)))).transpose(1, 2)


class Vocoder(nn.Module):
    def __init__(self, width=128, blocks=5):
        super().__init__()
        self.pre = nn.Conv1d(MELS + 2 + 2 * HARMONICS, width, 3, padding=1)
        self.blocks = nn.Sequential(*[Block(width) for _ in range(blocks)])
        self.norm = nn.LayerNorm(width)
        self.head = nn.Linear(width, FFT + 2)

    def forward(self, x):
        y = self.head(self.norm(self.blocks(self.pre(x)).transpose(1, 2))).transpose(1, 2)
        mag, phase = y.chunk(2, dim=1)
        mag = torch.exp(mag.clamp(max=6))
        spec = torch.complex(mag * torch.cos(phase), mag * torch.sin(phase))
        window = torch.hann_window(FFT, device=x.device)
        frames = torch.fft.irfft(spec, n=FFT, dim=1) * window[:, None]
        size = (x.shape[-1] - 1) * HOP + FFT
        fold = dict(output_size=(1, size), kernel_size=(1, FFT), stride=(1, HOP))
        audio = F.fold(frames, **fold)
        weight = F.fold((window**2)[None, :, None].expand(1, -1, x.shape[-1]), **fold)
        trim = FFT // 2
        return audio[:, 0, 0, trim:-trim] / weight[:, 0, 0, trim:-trim]


class Critic(nn.Module):
    """2D patch discriminator over a folded waveform or a spectrogram."""

    def __init__(self, period=None, fft=None):
        super().__init__()
        self.period, self.fft = period, fft
        kernel, stride, pad = ((5, 1), (3, 1), (2, 0)) if period else ((5, 3), (2, 2), (2, 1))
        widths = [1, 32, 64, 128, 256]
        self.convs = nn.ModuleList(weight_norm(nn.Conv2d(a, b, kernel, stride, pad))
                                   for a, b in zip(widths, widths[1:]))
        self.post = weight_norm(nn.Conv2d(256, 1, 3, padding=1))

    def forward(self, x):
        if self.period:
            x = x[:, :x.shape[1] // self.period * self.period].reshape(len(x), 1, -1, self.period)
        else:
            x = torch.log(stft(x, self.fft, self.fft // 4).abs().clamp_min(1e-5))[:, None]
        maps = []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            maps.append(x)
        return self.post(x), maps


def mel_loss(fake, real):
    return sum(F.l1_loss(log_mel(fake, n, n // 4, m), log_mel(real, n, n // 4, m))
               for n, m in ((256, 32), (512, 64), (1024, 80), (2048, 128))) / 4


def held_out_mask(frames):
    mask = np.zeros(frames, bool)
    for a, b in HELD_OUT:
        mask[int(a * RATE / HOP):int(b * RATE / HOP) + 1] = True
    return mask


def load_clips():
    """Return [(audio, mel, f0)] with the dry recording first, then teacher speech."""
    cache = OUT / 'dry.pt'
    if not cache.exists():
        torch.save(analyze(DRY, pitch_session()), cache)
    dry = torch.load(cache, weights_only=True)
    names = (CORPUS / 'kept.txt').read_text().split()
    cache = OUT / 'speech.pt'
    speech = torch.load(cache, weights_only=True) if cache.exists() else {}
    if list(speech) != names:
        session, level = pitch_session(), dry[0].square().mean().sqrt().item()
        speech = {n: analyze(CORPUS / 'target' / f'{n}.wav', session, level) for n in names}
        torch.save(speech, cache)
    return [dry, *speech.values()]


def warm_start(net, path):
    # Older checkpoints had fewer harmonics. Start the new input channels at zero.
    state = torch.load(path, map_location='cpu', weights_only=True)
    old = state['pre.weight']
    count = (old.shape[1] - MELS - 2) // 2
    weight = torch.zeros_like(net.pre.weight, device='cpu')
    weight[:, :MELS + 2 + count] = old[:, :MELS + 2 + count]
    weight[:, MELS + 2 + HARMONICS:][:, :count] = old[:, MELS + 2 + count:]
    net.load_state_dict(state | {'pre.weight': weight})


def train(minutes, init):
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    OUT.mkdir(parents=True, exist_ok=True)
    clips = load_clips()
    if len(clips) < 2 * SPEECH_CHECK:
        raise ValueError(f'Only {len(clips) - 1} teacher clips')
    pools, checks, frame, sample = ([], []), ([], []), [], []
    frames = samples = 0
    for i, (audio, _, f0) in enumerate(clips):
        n, kind = len(f0), int(i > 0)
        # Start only where the whole crop exists inside one clip. MPS does not check
        # index bounds, so a start past the end would silently read garbage.
        first = np.arange(n - CROP + 1)
        if kind == 0:
            first = first[np.convolve(held_out_mask(n), np.ones(CROP), mode='valid') == 0]
            held = [int(a * 100) + d for a, b in HELD_OUT for d in range(0, int((b - a) * 100) - CROP, CROP)]
            checks[0].append(np.array(held) + frames)
        # Frame j of clip i sits at sample (j - frames) * HOP + samples.
        if kind == 1 and i >= len(clips) - SPEECH_CHECK:
            checks[1].append(first[::CROP] + frames)
        else:
            pools[kind].append(first + frames)
        frame.append(torch.arange(n) * HOP + samples)
        frames, samples = frames + n, samples + len(audio)
    pools = [torch.from_numpy(np.concatenate(p)) for p in pools]
    checks = [torch.from_numpy(np.concatenate(c)) for c in checks]
    audio = torch.cat([c[0] for c in clips]).to(device)
    mel = torch.cat([c[1] for c in clips], dim=1).to(device)
    hz = torch.cat([fill(c[2]) for c in clips]).to(device)
    voiced = torch.cat([(c[2] > 0).float() for c in clips]).to(device)
    frame = torch.cat(frame)

    def batch(first):
        i = first.to(device)[:, None] + torch.arange(CROP, device=device)
        j = frame[first].to(device)[:, None] + torch.arange((CROP - 1) * HOP, device=device)
        return inputs(mel[:, i].transpose(0, 1), hz[i], voiced[i]), audio[j]

    torch.manual_seed(42)
    net = Vocoder()
    if init:
        warm_start(net, init)
    net = net.to(device)
    critics = nn.ModuleList([*(Critic(period=p) for p in (2, 3, 5, 7, 11)),
                             *(Critic(fft=n) for n in (512, 1024, 2048))]).to(device)
    g_opt = torch.optim.AdamW(net.parameters(), 5e-4, betas=(0.8, 0.99))
    d_opt = torch.optim.AdamW(critics.parameters(), 3e-4, betas=(0.8, 0.99))
    print(f'{sum(p.numel() for p in net.parameters())} parameters, '
          f'{len(pools[0])} dry and {len(pools[1])} speech crops, {device}')
    start, step, budget = perf_counter(), 0, minutes * 60
    # A trained generator only needs to wait until the new critics are useful.
    warm = 0 if init else 0.1
    while (progress := (perf_counter() - start) / budget) < 1:
        for opt, base in ((g_opt, 5e-4), (d_opt, 3e-4)):
            opt.param_groups[0]['lr'] = base * (0.05 + 0.95 * (1 - progress))
        x, real = batch(torch.cat([p[torch.randint(len(p), (8,))] for p in pools]))
        fake = net(x)
        loss = spectral = mel_loss(fake, real)
        if progress > warm:
            d_loss = 0
            for critic in critics:
                d_loss = d_loss + ((critic(real)[0] - 1)**2).mean() + (critic(fake.detach())[0]**2).mean()
            d_opt.zero_grad()
            d_loss.backward()
            d_opt.step()
            loss = 15 * spectral
            for critic in critics if step >= 500 else ():
                with torch.no_grad():
                    target = critic(real)[1]
                score, maps = critic(fake)
                loss = loss + ((score - 1)**2).mean()
                loss = loss + 2 * sum(F.l1_loss(a, b) for a, b in zip(maps, target)) / len(maps)
        g_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 10)
        g_opt.step()
        step += 1
        if step % 500 == 0:
            with torch.no_grad():
                error = [mel_loss(net(x), real).item() for x, real in map(batch, checks)]
            if not np.isfinite(error).all():
                raise ValueError('Training diverged')
            torch.save(net.state_dict(), CHECKPOINT)
            torch.save(critics.state_dict(), OUT / 'critics.pt')
            export(net)
            print(f'{step} {perf_counter()-start:.0f}s held-out mel L1 '
                  f'dry={error[0]:.4f} speech={error[1]:.4f}', flush=True)
    torch.save(net.state_dict(), CHECKPOINT)
    print(f'{step} steps, {(perf_counter()-start)/step:.3f}s per step')
    export(net)
    print(f'{MODEL}: {MODEL.stat().st_size} bytes')


def export(net, path=None):
    # INT8 weights with one FP16 scale per output row. Keep the few 1D tensors in FP16.
    arrays = {}
    for name, value in net.state_dict().items():
        v = value.cpu().numpy()
        if not np.isfinite(v).all():
            raise ValueError(f'Non-finite weight: {name}')
        if v.ndim == 1:
            arrays[name] = v.astype('f2')
            continue
        scale = np.maximum(abs(v.reshape(len(v), -1)).max(axis=1) / 127, 1e-7).astype('f2')
        arrays[name] = np.rint(v / scale.reshape(-1, *[1] * (v.ndim - 1))).clip(-127, 127).astype('i1')
        arrays[name + '/scale'] = scale
    np.savez_compressed(path or MODEL, **arrays)


def load_int8(net=None, path=None):
    net = net or Vocoder()
    with np.load(path or MODEL) as data:
        state = {}
        for name in net.state_dict():
            v = data[name].astype('f')
            if name + '/scale' in data:
                v *= data[name + '/scale'].astype('f').reshape(-1, *[1] * (v.ndim - 1))
            state[name] = torch.from_numpy(v)
    net.load_state_dict(state)
    return net.eval()


@torch.inference_mode()
def render(paths):
    net = load_int8()
    dry, _, _ = torch.load(OUT / 'dry.pt', weights_only=True)
    level = dry.square().mean().sqrt().item()
    session = pitch_session()
    clips = {p.stem: analyze(p, session, level) for p in paths}
    for i, (a, b) in enumerate(HELD_OUT, 1):
        path = OUT / f'held{i}-source.wav'
        sf.write(path, dry[round(a * RATE):round(b * RATE)].numpy(), RATE, subtype='FLOAT')
        clips[f'held{i}'] = analyze(path, session)
    for name, (audio, mel, f0) in clips.items():
        start = perf_counter()
        fake = net(inputs(mel[None], fill(f0)[None], (f0 > 0).float()[None]))[0]
        elapsed = perf_counter() - start
        error = mel_loss(fake[None], audio[None]).item()
        # Same RMS for both files, with headroom for the louder peak.
        gain = min(0.95 / (w.abs().max() / w.square().mean().sqrt()).item() for w in (fake, audio))
        for tag, w in (('source', audio), ('tiny', fake)):
            sf.write(OUT / f'{name}-{tag}.wav', (w * gain / w.square().mean().sqrt()).numpy(), RATE)
        print(f'{name}: mel L1={error:.4f} RTF={elapsed/(len(audio)/RATE):.4f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    command = sub.add_parser('train')
    command.add_argument('--minutes', type=float, required=True)
    command.add_argument('--init', type=Path, help='Continue from an earlier float.pt')
    sub.add_parser('render').add_argument('paths', type=Path, nargs='+')
    args = parser.parse_args()
    if args.mode == 'train':
        train(args.minutes, args.init)
    else:
        render(args.paths)


if __name__ == '__main__':
    main()
