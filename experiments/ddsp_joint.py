"""Fine-tune the two DDSP networks with or without the waveform gradient into text.

PYTHONPATH=training:runs/bench/run python experiments/ddsp_joint.py train joint --minutes 15
Repeat with control instead of joint. Use say in place of train to render the same benchmark texts.
"""
import argparse
import math
from pathlib import Path
from time import perf_counter

import torch
from torch import nn

import acoustic
import ddsp
import phones
import vocoder
from vocoder import CROP, HOP, Critic, fill, mel_loss

START = Path('runs/joint/phones')
PULL = 0.05


def crop(clips, starts, device):
    """Keep audio, interpolated F0 and mel crops on the same teacher frame clock."""
    batch = acoustic.collate(clips, device)
    index = torch.tensor(starts, device=device)[:, None] + torch.arange(CROP, device=device)
    hz = torch.stack([c['hz'][s:s + CROP] for c, s in zip(clips, starts)]).to(device)
    voiced = (batch['f0'].gather(1, index) > 0).float()
    audio = torch.stack([c['audio'][s * HOP:(s + CROP - 1) * HOP] for c, s in zip(clips, starts)]).to(device)
    return batch, index, hz, voiced, audio


def window(mel, index):
    return mel.gather(2, index[:, None].expand(-1, mel.size(1), -1))


def mixed_input(predicted, teacher, joint):
    # Half teacher spectra to retain timbre. Both arms see identical forward values.
    half = len(predicted) // 2
    part = predicted[:half].detach()
    if joint:
        part = part + PULL * (predicted[:half] - part)
    return torch.cat([part, teacher[half:]])


def train(arm, minutes):
    if not torch.cuda.is_available() or not math.isfinite(minutes) or minutes <= 0:
        raise ValueError('Training needs CUDA and a positive time budget')
    torch.manual_seed(42)
    clips = torch.load(ddsp.DATA, weights_only=True, map_location='cpu')['clips']
    for c in clips:
        n = len(c['f0'])
        if n < CROP or len(c['audio']) != (n - 1) * HOP or c['frames'].sum() != n:
            raise ValueError(f"Invalid alignment: {c['name']}")
        c['hz'] = fill(c['f0'])
    pool, held = clips[:-acoustic.HELD_OUT], clips[-acoustic.HELD_OUT:]
    checks = []
    for i in range(0, len(held), 20):
        group = held[i:i + 20]
        data = crop(group, [(len(c['hz']) - CROP + 1) // 2 for c in group], 'cuda')
        checks.append((*data, torch.randn_like(data[-1])))

    text, synth = acoustic.Acoustic(), ddsp.SourceFilter()
    text.load_state_dict(torch.load(START / 'text.pt', weights_only=True, map_location='cpu'))
    synth.load_state_dict(torch.load(ddsp.OUT / 'float.pt', weights_only=True, map_location='cpu'))
    text.cuda()
    synth.cuda()
    classifier = phones.frozen(START.with_suffix('.pt'), 'cuda')
    critics = nn.ModuleList([Critic(period=3), Critic(period=7), Critic(fft=512), Critic(fft=1024)]).cuda()
    gen = torch.optim.AdamW([{'params': text.parameters()}, {'params': synth.parameters()}], betas=(0.8, 0.99))
    disc = torch.optim.AdamW(critics.parameters(), lr=2e-4, betas=(0.8, 0.99))
    out = ddsp.OUT / arm
    out.mkdir(exist_ok=False)

    @torch.no_grad()
    def report():
        text.eval()
        rows = []
        for b, index, hz, voiced, real, noise in checks:
            mel, _ = acoustic.losses(text, b)
            copy, predicted = [mel_loss(synth(window(m, index), hz, voiced, noise=noise), real) for m in (b['mel'], mel)]
            rows.append(torch.stack([copy, predicted, phones.loss(classifier, mel, b)]))
        errors = torch.stack(rows).mean(0)
        if not errors.isfinite().all():
            raise ValueError('Non-finite validation loss')
        print(f'{step} {perf_counter() - start:.1f}s held-out copy={errors[0]:.4f} predicted={errors[1]:.4f} phones={errors[2]:.4f}', flush=True)
        text.train()

    start, step = perf_counter(), 0
    print(f'{arm}: {len(pool)} training, {len(held)} held out', flush=True)
    report()
    while (progress := (perf_counter() - start) / (60 * minutes)) < 1:
        for opt, rate in zip(gen.param_groups, (6e-5, 2e-4)):
            opt['lr'] = rate * (1 - 0.95 * progress)
        chosen = [pool[i] for i in torch.randint(len(pool), (16,))]
        starts = [torch.randint(len(c['hz']) - CROP + 1, ()).item() for c in chosen]
        b, index, hz, voiced, real = crop(chosen, starts, 'cuda')
        mel, parts = acoustic.losses(text, b)
        base = parts['mel'] + 0.5 * parts['pitch'] + 0.3 * parts['voice'] + 0.3 * parts['length']
        base = base + 0.08 * phones.loss(classifier, mel, b)
        x = mixed_input(window(mel, index), window(b['mel'], index), arm == 'joint')
        fake = synth(x, hz, voiced)
        sound = 15 * mel_loss(fake, real)
        if step >= 400:
            sound = sound + ddsp.adversarial_loss(critics, disc, real, fake)
        if step in (0, 400):
            grad, = torch.autograd.grad(sound, mel, retain_graph=True, allow_unused=True)
            norm = 0. if grad is None else grad.norm().item()
            if not math.isfinite(norm) or (norm > 0) != (arm == 'joint'):
                raise ValueError(f'Unexpected waveform gradient: {norm}')
            print(f'{step} waveform gradient into predicted mel: {norm:.6f}', flush=True)
        gen.zero_grad()
        (base + sound).backward()
        nn.utils.clip_grad_norm_(text.parameters(), 1)
        nn.utils.clip_grad_norm_(synth.parameters(), 5)
        gen.step()
        step += 1
        if step % 1000 == 0:
            report()
    if step <= 400:
        raise ValueError('Budget too short for adversarial training')
    report()
    for model, name in ((text, 'text'), (synth, 'filter')):
        torch.save(model.state_dict(), out / f'{name}.pt')
        vocoder.export(model, out / f'{name}.bin')
    print(f'{arm} complete: {step} steps')


def say(arm):
    import soundfile as sf
    from ddsp_listen import CONTROLS, speak

    torch.set_num_threads(1)
    folder = ddsp.OUT / arm
    text = vocoder.load_int8(acoustic.Acoustic(), folder / 'text.bin')
    synth = vocoder.load_int8(ddsp.SourceFilter(), folder / 'filter.bin')
    settings = {k: bounds[2] for k, bounds in CONTROLS.items()}
    for task, count in (('mix300', 300), ('zh400', 399), ('en200', 200)):
        refs = sorted(Path(f'runs/seed/ddsp-phones-{task}').glob('*.txt'))
        if len(refs) != count:
            raise ValueError(f'Incomplete baseline: {task}')
        target = Path(f'runs/seed/ddsp-{arm}-{task}')
        target.mkdir(exist_ok=False)
        for ref in refs:
            line = ref.read_text()
            y = speak(line, settings, text, synth)
            sf.write(target / f'{ref.stem}.wav', y.numpy(), vocoder.RATE)
            (target / ref.name).write_text(line)
        print(target, len(refs), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('train', 'say'))
    parser.add_argument('arm', choices=('joint', 'control'))
    parser.add_argument('--minutes', type=float, default=15)
    args = parser.parse_args()
    if args.action == 'train':
        train(args.arm, args.minutes)
    else:
        say(args.arm)
