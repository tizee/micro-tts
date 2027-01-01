"""Train both networks as one: the error of the sound also teaches the text network. Starts from the voice in use.

python joint.py train --minutes 60 --name joint               same networks as now, so the runtime needs no change
python joint.py train --minutes 60 --name context --context   the encoder also sees further, and a loss on pitch movement
python joint.py train --minutes 60 --name hard --init runs/joint/joint --data runs/joint/hard.pt     go on, with more clips

python joint.py train --minutes 60 --name phones --init runs/joint/start --data runs/joint/brief.pt --phones runs/joint/phones.pt

Needs runs/vocoder/match/data.pt from match.py and runs/acoustic/round3/float.pt. Writes runs/joint/NAME/.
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
from vocoder import CROP, HOP, MELS, fill, inputs, mel_loss

ENDS = [acoustic.INDEX[c] for c in '.!?']
DILATIONS = 1, 2, 4
PULL = 0.1  # Share of the gradient of the sound that reaches the text network. See the first line of the log.
WARM = 1000  # Steps in which the new critics of the spectrum only learn.


class Context(acoustic.Acoustic):
    """The encoder reaches 21 phones instead of 9, and knows the mark at the end of the sentence and both ends."""

    def __init__(self, dropout=0.2):
        super().__init__(dropout)
        for block, d in zip([m for m in self.encoder if isinstance(m, vocoder.Block)], DILATIONS, strict=True):
            block.depth.dilation, block.depth.padding = (d,), (3 * d,)
        self.context = nn.Parameter(torch.zeros(len(ENDS) + 2, acoustic.WIDTH))

    def encode(self, symbols, tones):
        size = symbols.shape[1]
        place = torch.arange(size, device=symbols.device).expand_as(symbols)
        kinds = torch.stack([symbols == e for e in ENDS], -1)
        after = torch.where(kinds.any(-1), place, size - 1).flip(1).cummin(1)[0].flip(1)  # The next mark that ends a sentence.
        kind = torch.gather(kinds, 1, after[..., None].expand(-1, -1, len(ENDS))).float()
        # Padding looks like more full stops, so the end is the first of the last run of them.
        last = torch.where(tones > 0, place, 0).amax(1, keepdim=True)
        near = torch.stack([1 - place / 32, 1 - (last - place).abs() / 32], -1).clamp_min(0)
        x = self.symbol(symbols) + self.tone(tones) + torch.cat([kind, near], -1) @ self.context
        x = self.encoder(x.transpose(1, 2))
        return x, self.length(x)[:, 0]


def load(context, path):
    net = Context() if context else acoustic.Acoustic()
    missing, extra = net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True), strict=False)
    if extra or missing != (['context'] if context else []):
        raise ValueError(f'{path} does not fit: {missing} {extra}')
    return net


def train(minutes, name, context, init, source, phone_path=None):
    device = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    torch.manual_seed(42)
    if phone_path is not None:
        import phones
        classifier = phones.frozen(phone_path, device)
    out = Path('runs/joint') / name
    out.mkdir(parents=True, exist_ok=True)
    data = torch.load(source, weights_only=True)
    clips, held = data['clips'], acoustic.HELD_OUT

    # One tape for all clips. Parts of clips only point into it.
    dry_audio, dry_mel, dry_f0 = data['dry']
    first = np.arange(len(dry_f0) - CROP + 1)
    dry = torch.from_numpy(first[np.convolve(vocoder.held_out_mask(len(dry_f0)), np.ones(CROP), mode='valid') == 0])
    frames, samples, real_crops, pool, short = len(dry_f0), len(dry_audio), [], [], 0
    where = [torch.arange(frames) * HOP]
    for i, c in enumerate(clips):
        n = len(c['f0'])
        c['at'] = frames
        where.append(torch.arange(n) * HOP + samples)
        if i < len(clips) - held:
            real_crops.append(torch.arange(n - CROP + 1) + frames)
            pool.append(c)
            # The pitch track carries the frame numbers through sentences(), to know where each part comes from.
            for part in acoustic.sentences({**c, 'f0': torch.arange(n)}):
                a, size = int(part['f0'][0]), len(part['f0'])
                short += size < CROP
                if size >= CROP:
                    pool.append({**part, 'f0': c['f0'][a:a + size], 'at': frames + a})
        frames, samples = frames + n, samples + (n - 1) * HOP
    where, real_crops, checks = torch.cat(where).to(device), torch.cat(real_crops), clips[-held:]
    sound = torch.cat([dry_audio, *(c['audio'] for c in clips)]).to(device)
    mels = torch.cat([dry_mel.half(), *(c['mel'] for c in clips)], dim=1).to(device)
    hz = torch.cat([fill(dry_f0), *(fill(c['f0']) for c in clips)]).to(device)
    voiced = torch.cat([(dry_f0 > 0).float(), *((c['f0'] > 0).float() for c in clips)]).to(device)
    assert len(where) == len(hz) == mels.shape[1] and len(sound) == samples

    def crop(start, mel=None):
        """Inputs of the vocoder and the real sound, from frames of the tape. Without mel, the real spectrum."""
        i = start.to(device)[:, None] + torch.arange(CROP, device=device)
        j = where[start.to(device)][:, None] + torch.arange((CROP - 1) * HOP, device=device)
        mel = mels[:, i].transpose(0, 1).float() if mel is None else mel
        return inputs(mel, hz[i], voiced[i]), sound[j]

    def predicted(mel, batch, chosen, pull=1.0):
        """Crops of predicted spectra, with the breath noise of synthesize()."""
        offsets = torch.tensor([int(torch.randint(len(c['f0']) - CROP + 1, (1,))) for c in chosen])
        i = offsets.to(device)[:, None] + torch.arange(CROP, device=device)
        part = torch.gather(mel[:len(chosen)], 2, i[:, None].expand(-1, MELS, -1))
        part = pull * part + (1 - pull) * part.detach()
        breath = torch.gather(batch['f0'][:len(chosen)], 1, i)[:, None] <= 0
        return crop(torch.tensor([c['at'] for c in chosen]) + offsets, part + 0.3 * torch.randn_like(part) * breath)

    text = load(context, init / 'text.pt' if init else 'runs/acoustic/round3/float.pt').to(device)
    voice = vocoder.Vocoder().to(device)
    voice.load_state_dict(torch.load(init / 'vocoder.pt', map_location='cpu', weights_only=True) if init else data['net'])
    sound_critics = nn.ModuleList([*(vocoder.Critic(period=p) for p in (2, 3, 5, 7, 11)),
                                   *(vocoder.Critic(fft=n) for n in (512, 1024, 2048))]).to(device)
    sound_critics.load_state_dict(data['critics'])
    mel_critics = nn.ModuleList([acoustic.MelCritic(32), acoustic.MelCritic(48)]).to(device)
    rates = 3e-4, 2e-4, 2e-4
    g_opt = torch.optim.AdamW([{'params': text.parameters(), 'weight_decay': 0.01}, {'params': voice.parameters()}], betas=(0.8, 0.99))
    d_opt = torch.optim.AdamW([*sound_critics.parameters(), *mel_critics.parameters()], betas=(0.8, 0.99))
    pick = lambda p, n: p[torch.randint(len(p), (n,))]

    def judge(critics, pairs):
        """Losses for critics and for the network, for pairs of (real, made)."""
        d = sum(((c(r)[0] - 1)**2).mean() + (c(m.detach())[0]**2).mean() for c, (r, m) in zip(critics, pairs))

        def g(adversary, match):
            loss = 0
            for c, (r, m) in zip(critics, pairs):
                with torch.no_grad():
                    target = c(r)[1]
                score, maps = c(m)
                loss = loss + adversary * ((score - 1)**2).mean() + match * sum(F.l1_loss(a, b) for a, b in zip(maps, target)) / len(maps)
            return loss
        return d, g

    def report(step, start):
        text.eval()
        state = torch.get_rng_state()
        torch.manual_seed(7)
        with torch.no_grad():
            rows = []
            for k in range(0, held, 20):
                b = acoustic.collate(checks[k:k + 20], device)
                mel, parts = acoustic.losses(text, b)
                heard = np.mean([mel_loss(voice(x), y).item() for x, y in (predicted(mel, b, checks[k:k + 20]) for _ in range(4))])
                if phone_path is not None:
                    parts['phones'] = phones.loss(classifier, mel, b)
                rows.append([heard, *(float(v) for v in parts.values())])
            real = np.mean([mel_loss(voice(x), y).item() for x, y in
                            (crop(torch.arange(0, len(c['f0']) - CROP + 1, CROP) + c['at']) for c in checks)])
        torch.set_rng_state(state)
        text.train()
        error = [real, *np.mean(rows, axis=0)]
        if not np.isfinite(error).all():
            raise ValueError('Training diverged')
        print(f'{step} {perf_counter()-start:.0f}s held-out ' + ' '.join(
            f'{n}={e:.4f}' for n, e in zip(('vocoder', 'together', 'mel', 'pitch', 'voice', 'length', 'phones'), error)), flush=True)

    def save():
        for net, file in ((text, 'text'), (voice, 'vocoder')):
            torch.save(net.state_dict(), out / f'{file}.pt')
            vocoder.export(net, out / f'{file}.bin')

    print(f'{len(pool)} clips and parts, {short} too short, context={context}, {device}', flush=True)
    start, step, budget = perf_counter(), 0, minutes * 60
    report(0, start)
    while (progress := (perf_counter() - start) / budget) < 1:
        slow = 0.05 + 0.95 * (1 - progress)
        for group, rate in zip([*g_opt.param_groups, *d_opt.param_groups], rates, strict=True):
            group['lr'] = rate * slow
        chosen = [pool[i] for i in torch.randint(len(pool), (16,))]
        b = acoustic.collate(chosen, device)
        mel, parts = acoustic.losses(text, b)
        plain = parts['mel'] + 0.5 * parts['pitch'] + 0.3 * parts['voice'] + 0.3 * parts['length']
        if context:
            x, _ = text.encode(b['symbols'], b['tones'])
            pitch = text.decode(x, b['index'], b['place'], b['f0'])[1]
            on = (b['f0'] > 0).float()
            both, want = on[:, 1:] * on[:, :-1], torch.log(b['f0'].clamp_min(50) / 300) * 4
            plain = plain + ((pitch.diff() - want.diff()).abs() * both).sum() / both.sum()

        width = min(96, mel.shape[2])
        low = torch.tensor([int(torch.randint(max(1, len(c['f0']) - width + 1), (1,))) for c in chosen], device=device)
        window = low[:, None] + torch.arange(width, device=device)
        cut = lambda m: torch.gather(m, 2, window[:, None].expand(-1, MELS, -1))
        r, m = cut(b['mel']), cut(mel)
        mel_d, mel_g = judge(mel_critics, [(r, m), (r[:, :MELS // 2], m[:, :MELS // 2])])

        # Half of the sound comes from predicted spectra. The real ones keep the timbre that the listener accepted.
        x, real = (torch.cat(p) for p in zip(predicted(mel, b, chosen[:8], PULL), crop(pick(real_crops, 4)), crop(pick(dry, 4))))
        fake = voice(x)
        sound_d, sound_g = judge(sound_critics, [(real, fake)] * len(sound_critics))
        d_opt.zero_grad()
        (mel_d + sound_d).backward()
        d_opt.step()
        if step >= WARM:
            plain = plain + mel_g(0.1, 0.4)
        heard = 15 * mel_loss(fake, real) + sound_g(1, 2)
        objectives = {'its own losses': plain, 'the sound': heard}
        if phone_path is not None:
            objectives['phones'] = 0.08 * phones.loss(classifier, mel, b)
        if step == 0:
            sizes = []
            for label, loss in objectives.items():
                gradients = torch.autograd.grad(loss, list(text.decoder.parameters()), retain_graph=True)
                norm = torch.cat([g.flatten() for g in gradients]).norm().item()
                sizes.append(f'{label} {norm:.3f}')
            print('gradient on the text network: ' + ', '.join(sizes), flush=True)
        g_opt.zero_grad()
        sum(objectives.values()).backward()
        nn.utils.clip_grad_norm_(text.parameters(), 1)
        nn.utils.clip_grad_norm_(voice.parameters(), 10)
        g_opt.step()
        step += 1
        if step % 1000 == 0:
            report(step, start)
            save()
    report(step, start)
    save()
    print(f'{step} steps, ' + ', '.join(f'{f.name} {f.stat().st_size} bytes' for f in sorted(out.glob('*.bin'))))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    command = parser.add_subparsers(dest='mode', required=True).add_parser('train')
    command.add_argument('--minutes', type=float, required=True)
    command.add_argument('--name', required=True)
    command.add_argument('--context', action='store_true')
    command.add_argument('--init', type=Path, help='folder with text.pt and vocoder.pt')
    command.add_argument('--data', type=Path, default='runs/vocoder/match/data.pt')
    command.add_argument('--phones', type=Path, help='frozen frame classifier from phones.py')
    args = parser.parse_args()
    train(args.minutes, args.name, args.context, args.init, args.data, args.phones)
