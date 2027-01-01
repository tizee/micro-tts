"""Mandarin text to the vocoder's mel, F0 and voicing. Under 450 KB in INT8.

CORPUS_ROOT=runs/corpus2 .venv/bin/python training/acoustic.py prepare
python training/acoustic.py train --minutes 30            (PC or Mac, needs only the prepared file)
.venv/bin/python training/acoustic.py speak '你好。' out.wav
"""

import argparse
import os
import re
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import librosa
import numpy as np
import soundfile as sf
import torch
from torch import nn
from torch.nn import functional as F

import lexicon
import vocoder
from frontend import PAUSES, spell, split
from vocoder import HOP, MELS, RATE, Block, fill, inputs, load_int8

ROOT = Path(os.environ.get('CORPUS_ROOT', 'runs/corpus2'))
OUT = Path('runs/acoustic')
DATA, CHECKPOINT, MODEL = OUT / 'data.pt', OUT / 'float.pt', OUT / 'tomorin-text.bin'
VOICE = Path('voice/text.bin')  # The one in use. Replace it only after the listener agreed.
HELD_OUT = 60  # Last clips, never trained on: 20 Mandarin, 20 English, 20 mixed.
INITIALS = 'b p m f d t n l g k h j q x zh ch sh r z c s'.split()
FINALS = ('a o e ê ai ei ao ou an en ang eng ong er i ii iii ia io ie iao iou ian in iang ing iong '
          'u ua uo uai uei uan uen uang ueng v ve van vn n ng m').split()
ENGLISH = {  # ARPABET phones and the letters the aligner hears them as.
    'AA': 'a', 'AE': 'a', 'AH': 'a', 'AO': 'o', 'AW': 'au', 'AY': 'ai', 'B': 'b', 'CH': 'ch', 'D': 'd', 'DH': 'th',
    'EH': 'e', 'ER': 'er', 'EY': 'ei', 'F': 'f', 'G': 'g', 'HH': 'h', 'IH': 'i', 'IY': 'i', 'JH': 'j', 'K': 'k',
    'L': 'l', 'M': 'm', 'N': 'n', 'NG': 'ng', 'OW': 'o', 'OY': 'oi', 'P': 'p', 'R': 'r', 'S': 's', 'SH': 'sh',
    'T': 't', 'TH': 'th', 'UH': 'u', 'UW': 'u', 'V': 'v', 'W': 'w', 'Y': 'y', 'Z': 'z', 'ZH': 'zh'}
SYMBOLS = ['^', ',', '.', '!', '?', *INITIALS, *FINALS, *ENGLISH]
TONES = 9  # 0 pause, 1-5 Mandarin, 6-8 English stress.
INDEX = {s: i for i, s in enumerate(SYMBOLS)}
WIDTH = 128
COMB = 40  # Mel bands below 2.2 kHz, narrow enough to show single harmonics.


def spellings(text):
    """Letters for the aligner, one (letters, length of the initial) per syllable or English phone."""
    units = []
    for chunk in split(text):
        if chunk in PAUSES:
            continue
        if chunk.isascii():
            units += [(ENGLISH[phone], 0) for phone, _ in spell(chunk)]
            continue
        for syllable in lexicon.chinese(chunk):
            letters = syllable[:-1].replace('ê', 'e')
            units.append((letters, len(re.match('[zcs]h|[bpmfdtnlgkhjqxrzcsyw](?=.)|', letters)[0])))
    return units


def phonemes(text):
    """Return [(symbol, tone, syllable)]. Pauses have tone 0 and syllable -1. English phones count as syllables."""
    out, count = [(',', 0, -1)], 0  # A sentence starts from silence, like after a comma.
    for chunk in split(text):
        if chunk in PAUSES:
            if out[-1][2] >= 0:
                out.append((PAUSES[chunk], 0, -1))
            continue
        if chunk.isascii():
            for phone, stress in spell(chunk):
                out.append((phone, stress, count))
                count += 1
            continue
        for syllable in lexicon.chinese(chunk):
            start, end = lexicon.parts(syllable[:-1])
            if start:
                out.append((start, int(syllable[-1]), count))
            out.append((end, int(syllable[-1]), count))
            count += 1
    if out[-1][2] >= 0:
        out.append(('.', 0, -1))
    return out


def durations(phones, spans, level):
    """Phones with their frame counts from aligned letter spans. spans: per syllable (start, final, end)."""
    loud = level > 0.08 * np.median(level[level > level.max() * 0.1])
    total, starts = len(level), []
    for i, (symbol, _, syllable) in enumerate(phones):
        if i == 0:
            starts.append(0)
        elif syllable < 0:
            # A pause starts where the voice actually fades, not where the aligner stopped.
            after = phones[i + 1][2] if i + 1 < len(phones) else None
            stop = total if after is None else spans[after][0]
            begin = min(spans[phones[i - 1][2]][2], stop)
            quiet = np.flatnonzero(~loud[begin:stop])
            starts.append(begin + int(quiet[0]) if len(quiet) else stop)
        elif symbol in INITIALS:
            starts.append(spans[syllable][0])
        else:
            has_initial = phones[i - 1][2] == syllable
            starts.append(spans[syllable][1 if has_initial else 0])
    starts = np.maximum.accumulate(np.array(starts + [total]))
    # The teacher also pauses where the text has no mark. Label that silence, or it stretches the vowel.
    out, counts = [], []
    for phone, start, stop in zip(phones, starts, starts[1:]):
        # Longest silent run: a breath may follow it, so the phone need not end in silence.
        edges = np.flatnonzero(np.diff(np.r_[True, loud[start:stop], True].astype(int)))
        runs = edges.reshape(-1, 2)
        first, last = max(runs, key=lambda r: r[1] - r[0], default=(0, 0))
        end = start + int(first)
        split = phone[2] >= 0 and phone[0] not in INITIALS and last - first >= 12 and first > 0
        out.append(phone)
        counts.append((end if split else stop) - start)
        if split:
            out.append((',', 0, -1))
            counts.append(stop - end)
    return out, np.array(counts)


def prepare():
    import torchaudio
    from scipy.signal import resample_poly

    from corpus import rows

    bundle = torchaudio.pipelines.MMS_FA
    aligner, letters = bundle.get_model(with_star=False).eval(), bundle.get_dict(star=None)
    texts, session = dict(rows()), vocoder.pitch_session()
    clips, dropped = [], 0
    for name in (ROOT / 'kept.txt').read_text().split():
        audio, mel, f0 = vocoder.analyze(ROOT / 'target' / f'{name}.wav', session, vocoder.LEVEL)
        phones = phonemes(texts[name])
        units = spellings(texts[name])
        low = torch.from_numpy(resample_poly(audio.numpy(), 2, 3).astype('f'))[None]
        with torch.inference_mode():
            scores = torch.log_softmax(aligner(low)[0], -1)
        path, prob = torchaudio.functional.forced_align(
            scores, torch.tensor([[letters[c] for word, _ in units for c in word]]), blank=0)
        tokens = torchaudio.functional.merge_tokens(path[0], prob[0].exp())
        frames = low.shape[1] / scores.shape[1] / 160
        spans, i, scores = [], 0, []
        for word, initial in units:
            part = tokens[i:i + len(word)]
            i += len(word)
            middle = part[min(initial, len(word) - 1)]
            # The aligner marks letters slightly late, so move onsets 20 ms earlier.
            spans.append((max(0, round(part[0].start * frames) - 2), round(middle.start * frames),
                          round(part[-1].end * frames)))
            scores.append(np.mean([t.score for t in part]))
        # Judge the whole clip: weak syllables such as "yi" score low but still sit at the right time.
        if np.mean(scores) < 0.5 or len(spans) != max(p[2] for p in phones) + 1:
            dropped += 1
            continue
        level = np.sqrt(np.mean(np.pad(audio.numpy(), (0, HOP)).reshape(-1, HOP)**2, axis=1))
        phones, frame_counts = durations(phones, spans, level)
        # Keep at most 80 ms of silence before and 160 ms after the sentence.
        head, tail = max(0, frame_counts[0] - 8), max(0, frame_counts[-1] - 16)
        frame_counts[0] -= head
        frame_counts[-1] -= tail
        stop = mel.shape[1] - tail
        clips.append(dict(
            name=name, symbols=torch.tensor([INDEX[p[0]] for p in phones]), tones=torch.tensor([p[1] for p in phones]),
            frames=torch.from_numpy(frame_counts), mel=mel[:, head:stop].half(), f0=f0[head:stop]))
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(clips, DATA)
    total = sum(len(c['f0']) for c in clips) / 6000
    print(f'{len(clips)} clips, {total:.1f} min, dropped {dropped}')


def stack(kernel, dropout, count=3):
    layers = []
    for _ in range(count):
        block = Block(WIDTH)
        block.depth = nn.Conv1d(WIDTH, WIDTH, kernel, padding=kernel // 2, groups=WIDTH)
        layers += [nn.Dropout(dropout), block]
    return nn.Sequential(*layers)


class Acoustic(nn.Module):
    def __init__(self, dropout=0.2):
        super().__init__()
        self.symbol = nn.Embedding(len(SYMBOLS), WIDTH)
        self.tone = nn.Embedding(TONES, WIDTH)
        self.encoder = stack(7, dropout)
        self.length = nn.Conv1d(WIDTH, 1, 3, padding=1)
        self.place = nn.Linear(4, WIDTH)
        # Wide depthwise filters reach across syllables cheaply.
        self.melody = stack(17, dropout, 1)
        self.tune = nn.Conv1d(WIDTH, 2, 1)
        self.pitch = nn.Linear(COMB + 2, WIDTH)
        self.decoder = stack(17, dropout, 2)
        self.head = nn.Conv1d(WIDTH, MELS, 1)

    def encode(self, symbols, tones):
        x = self.encoder((self.symbol(symbols) + self.tone(tones)).transpose(1, 2))
        return x, self.length(x)[:, 0]

    def decode(self, x, index, place, hz=None):
        """index: phone of every frame. place: position features. hz: the real F0 in training, 0 if unvoiced.

        The spectrum follows a known pitch. Without it, the network averages over every possible
        pitch, and the blurred harmonics sound breathy.
        """
        x = torch.gather(x, 2, index[:, None].expand(-1, WIDTH, -1)) + self.place(place).transpose(1, 2)
        x = self.melody(x)
        pitch, voice = self.tune(x).unbind(1)
        if hz is None:
            hz = 300 * torch.exp(pitch / 4) * (voice > 0)
        x = x + self.pitch(harmonics(hz)).transpose(1, 2)
        return self.head(self.decoder(x)) * 3 - 5, pitch, voice


@lru_cache(maxsize=2)
def band_centers(device):
    return torch.tensor(librosa.mel_frequencies(MELS + 2, fmin=0, fmax=RATE / 2)[1:COMB + 1], dtype=torch.float32, device=device)


def harmonics(hz):
    """Where every low mel band sits between the harmonics of the pitch: 1 on a harmonic, -1 between two."""
    voiced = (hz > 0).float()
    safe = hz.clamp_min(50)[..., None]
    comb = torch.cos(2 * torch.pi * band_centers(hz.device) / safe)
    return torch.cat([comb, torch.log(safe / 300), torch.ones_like(safe)], -1) * voiced[..., None]


def expand(frames):
    """Map phone durations to per-frame phone indexes and positions."""
    index = torch.repeat_interleave(torch.arange(len(frames)), frames)
    start = torch.cumsum(frames, 0) - frames
    offset = torch.arange(len(index)) - start[index]
    length = frames[index].float()
    ratio = (offset + 0.5) / length
    place = torch.stack([ratio, ratio**2, (offset + 1).float().log() / 3, length.log() / 3], dim=1)
    return index, place


class MelCritic(nn.Module):
    def __init__(self, width):
        super().__init__()
        norm = nn.utils.parametrizations.weight_norm
        sizes = [1, width, 2 * width, 4 * width, 4 * width]
        self.convs = nn.ModuleList(norm(nn.Conv2d(a, b, (5, 5), (2, 2), 2)) for a, b in zip(sizes, sizes[1:]))
        self.post = norm(nn.Conv2d(sizes[-1], 1, 3, padding=1))

    def forward(self, x):
        x, maps = (x[:, None] + 5) / 3, []
        for conv in self.convs:
            x = F.leaky_relu(conv(x), 0.1)
            maps.append(x)
        return self.post(x), maps


def collate(clips, device):
    parts = [expand(c['frames']) for c in clips]
    phones, frames = max(len(c['symbols']) for c in clips), max(len(p[0]) for p in parts)
    batch = {k: [] for k in ('symbols', 'tones', 'target', 'index', 'place', 'mel', 'f0', 'phone_mask', 'mask')}
    for c, (index, place) in zip(clips, parts):
        a, b = phones - len(c['symbols']), frames - len(index)
        batch['symbols'].append(F.pad(c['symbols'], (0, a), value=INDEX['.']))
        batch['tones'].append(F.pad(c['tones'], (0, a)))
        batch['target'].append(F.pad(torch.log1p(c['frames'].float()), (0, a)))
        batch['phone_mask'].append(F.pad(torch.ones(len(c['symbols'])), (0, a)))
        batch['index'].append(F.pad(index, (0, b), value=len(c['symbols']) - 1))
        batch['place'].append(F.pad(place, (0, 0, 0, b)))
        batch['mel'].append(F.pad(c['mel'].float(), (0, b), value=float(np.log(1e-5))))
        batch['f0'].append(F.pad(c['f0'], (0, b)))
        batch['mask'].append(F.pad(torch.ones(len(index)), (0, b)))
    return {k: torch.stack(v).to(device) for k, v in batch.items()}


def losses(net, b):
    x, length = net.encode(b['symbols'], b['tones'])
    mel, pitch, voice = net.decode(x, b['index'], b['place'], b['f0'])
    mask, voiced = b['mask'], (b['f0'] > 0).float()
    parts = dict(
        mel=((mel - b['mel']).abs().mean(1) * mask).sum() / mask.sum(),
        pitch=((pitch - torch.log(b['f0'].clamp_min(50) / 300) * 4).abs() * voiced).sum() / voiced.sum(),
        voice=(F.binary_cross_entropy_with_logits(voice, voiced, reduction='none') * mask).sum() / mask.sum(),
        length=((length - b['target'])**2 * b['phone_mask']).sum() / b['phone_mask'].sum())
    return mel, parts


def sentences(clip):
    """Cut a clip at long pauses. Each part starts from silence, like a sentence of its own."""
    symbols, frames = clip['symbols'], clip['frames']
    ends = torch.cumsum(frames, 0)
    cuts = [i for i in range(1, len(symbols) - 1) if clip['tones'][i] == 0 and frames[i] >= 24]
    if not cuts:
        return
    for a, b in zip([0, *cuts], [*cuts, len(symbols) - 1]):
        part, count = symbols[a:b + 1].clone(), frames[a:b + 1].clone()
        first, last = int(ends[a]) - 8, int(ends[b] - frames[b]) + 16
        if a:
            part[0], count[0] = INDEX[','], 8
        else:
            first = 0
        if b < len(symbols) - 1:
            count[-1] = 16
        else:
            last = int(ends[b])
        yield dict(name=clip['name'], symbols=part, tones=clip['tones'][a:b + 1], frames=count,
                   mel=clip['mel'][:, first:last], f0=clip['f0'][first:last])


def train(minutes, init, batch_size=16):
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    clips = torch.load(DATA, weights_only=True)
    held = HELD_OUT if len(clips) > 5 * HELD_OUT else 1
    pool, checks = clips[:-held], [collate(clips[-held:], device)]
    pool += [part for clip in pool for part in sentences(clip)]
    torch.manual_seed(42)
    net = (load_int8(Acoustic(), init).train() if init else Acoustic()).to(device)
    critics = nn.ModuleList([MelCritic(32), MelCritic(48)]).to(device)
    g_opt = torch.optim.AdamW(net.parameters(), 1e-3, betas=(0.8, 0.99), weight_decay=0.01)
    d_opt = torch.optim.AdamW(critics.parameters(), 2e-4, betas=(0.8, 0.99))
    print(f'{sum(p.numel() for p in net.parameters())} parameters, {len(pool)} clips, {device}', flush=True)
    start, step, budget = perf_counter(), 0, minutes * 60
    while (progress := (perf_counter() - start) / budget) < 1:
        for opt, base in ((g_opt, 1e-3), (d_opt, 2e-4)):
            opt.param_groups[0]['lr'] = base * (0.03 + 0.97 * (1 - progress))
        b = collate([pool[i] for i in torch.randint(len(pool), (batch_size,))], device)
        fake, parts = losses(net, b)
        loss = parts['mel'] + 0.5 * parts['pitch'] + 0.3 * parts['voice'] + 0.3 * parts['length']
        if progress > 0.15:
            # Random 1 s windows, the second critic on the low half where harmonics and formants live.
            width = min(96, fake.shape[2])
            low = [int(torch.randint(max(1, int(n) - width + 1), (1,))) for n in b['mask'].sum(1).cpu()]
            window = torch.tensor(low, device=device)[:, None] + torch.arange(width, device=device)
            cut = lambda m: torch.gather(m, 2, window[:, None].expand(-1, MELS, -1))
            real, made = cut(b['mel']), cut(fake)
            views = lambda m: (m, m[:, :MELS // 2])
            d_loss = sum(((c(r)[0] - 1)**2).mean() + (c(f.detach())[0]**2).mean()
                         for c, r, f in zip(critics, views(real), views(made)))
            d_opt.zero_grad()
            d_loss.backward()
            d_opt.step()
            for critic, r, f in zip(critics, views(real), views(made)):
                with torch.no_grad():
                    target = critic(r)[1]
                score, maps = critic(f)
                loss = loss + 0.1 * ((score - 1)**2).mean()
                loss = loss + 0.4 * sum(F.l1_loss(p, q) for p, q in zip(maps, target)) / len(maps)
        g_opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(net.parameters(), 1)
        g_opt.step()
        step += 1
        if step % 500 == 0:
            net.eval()
            with torch.no_grad():
                error = {k: round(float(v), 3) for k, v in losses(net, checks[0])[1].items()}
            net.train()
            if not np.isfinite(list(error.values())).all():
                raise ValueError('Training diverged')
            torch.save(net.state_dict(), CHECKPOINT)
            vocoder.export(net, MODEL)
            print(f'{step} {perf_counter()-start:.0f}s train mel={float(parts["mel"]):.3f} held-out {error}', flush=True)
    torch.save(net.state_dict(), CHECKPOINT)
    vocoder.export(net, MODEL)
    print(f'{step} steps, {MODEL}: {MODEL.stat().st_size} bytes')


def switch_frames(phones, frames, speed):
    """Give the outgoing sound its missing time, not an extra pause. One frame is 10 ms."""
    for i, ((symbol, tone, _), (_, following, _)) in enumerate(zip(phones, phones[1:])):
        if 2 <= tone <= 5 and following >= 6:
            frames[i] += round(1 / speed)
        elif tone >= 6 and 1 <= following <= 5 and symbol in ('P', 'T', 'K', 'B', 'D', 'G'):
            frames[i] += round(3 / speed)


def plan(phones, net, speed=1.0, *, smooth_switch=False):
    """Encode the phones and choose how many frames each one lasts."""
    symbols = torch.tensor([[INDEX[p[0]] for p in phones]])
    x, length = net.encode(symbols, torch.tensor([[p[1] for p in phones]]))
    least = torch.tensor([0 if p[2] < 0 else 2 for p in phones])
    frames = torch.maximum((torch.expm1(length[0]) / speed).round().long(), least)
    if smooth_switch:
        switch_frames(phones, frames, speed)
    return x, frames


@torch.inference_mode()
def synthesize(text, net, voice, speed=1.0):
    phones = phonemes(text)
    x, frames = plan(phones, net, speed)
    index, place = expand(frames)
    mel, pitch, voiced = net.decode(x, index[None], place[None])
    hz = 300 * torch.exp(pitch[0] / 4) * (voiced[0] > 0)
    # Predicted breath is too smooth: the vocoder would repeat it every frame and buzz at 100 Hz.
    noise = torch.randn(mel.shape, generator=torch.Generator().manual_seed(0))
    mel = mel + 0.3 * noise * (hz <= 0)
    return voice(inputs(mel, fill(hz)[None], (hz > 0).float()[None]))[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('prepare')
    command = sub.add_parser('train')
    command.add_argument('--minutes', type=float, required=True)
    command.add_argument('--init', type=Path, help='Continue from a finished network, such as voice/text.bin')
    command = sub.add_parser('speak')
    command.add_argument('text')
    command.add_argument('out', type=Path)
    command.add_argument('--model', type=Path, default=VOICE)
    command.add_argument('--vocoder', type=Path, default=vocoder.VOICE)
    args = parser.parse_args()
    if args.mode == 'prepare':
        prepare()
    elif args.mode == 'train':
        train(args.minutes, args.init)
    else:
        start = perf_counter()
        audio = synthesize(args.text, load_int8(Acoustic(), args.model), load_int8(path=args.vocoder)).numpy()
        elapsed = perf_counter() - start
        sf.write(args.out, audio * min(0.12 / np.sqrt(np.mean(audio**2)), 0.95 / abs(audio).max()), RATE)
        size = sum(p.stat().st_size for p in (args.model, args.vocoder, lexicon.FILE))
        print(f'{args.out} {len(audio)/RATE:.2f}s, load+synthesis={elapsed:.3f}s, voice files={size} bytes')


if __name__ == '__main__':
    main()
