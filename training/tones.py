"""Check Mandarin tones from the pitch of finished audio, without speech recognition.

.venv/bin/python training/tones.py fit               Learn what each tone looks like from the teacher, runs/tones.pt
.venv/bin/python training/tones.py corpus            List teacher clips whose tones disagree with their labels
.venv/bin/python training/tones.py speak MODEL.bin TEXTS.txt     Say every line and score the tones

A syllable is clearly wrong if the intended tone gets under 10% and another tone over 70%.
"""

import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

import acoustic
from acoustic import DATA, FINALS, INDEX, SYMBOLS

FILE = Path('runs/tones.pt')
FIRST, LAST = INDEX[FINALS[0]], INDEX[FINALS[-1]]
POINTS = 6


def syllables(symbols, tones, frames, f0):
    """Yield (features, tone, phone index) for every Mandarin final with enough voice."""
    symbols, tones, frames = (np.asarray(x) for x in (symbols, tones, frames))
    f0 = np.asarray(f0, 'float32')
    if not (f0 > 0).any():
        return
    pitch = np.where(f0 > 0, 12 * np.log2(np.maximum(f0, 1)), np.nan)
    pitch -= np.nanmedian(pitch)
    ends = np.cumsum(frames)
    finals = [i for i, s in enumerate(symbols) if FIRST <= s <= LAST and 1 <= tones[i] <= 5]

    def curve(i):
        part = pitch[ends[i] - frames[i]:ends[i]]
        good = np.flatnonzero(~np.isnan(part))
        if len(good) < 5 or len(good) < 0.5 * len(part):
            return None
        return np.interp(np.linspace(good[0], good[-1], POINTS), good, part[good])

    curves = {i: curve(i) for i in finals}
    for a, i in enumerate(finals):
        if curves[i] is None:
            continue
        around = []
        for step in (-1, 1):
            j = finals[a + step] if 0 <= a + step < len(finals) else None
            near = j is not None and abs(i - j) <= 2  # A pause or an English word breaks the neighbourhood.
            shape = curves[j] if near and curves[j] is not None else np.zeros(POINTS)
            around += [shape[[0, -1]], np.eye(6)[tones[j] if near else 0]]
        yield (np.concatenate([curves[i] / 4, [np.log(frames[i]) / 3, ends[i] / ends[-1]], *around]).astype('float32'),
               int(tones[i]), i)


def judge(x):
    size, state = torch.load(FILE, weights_only=True)
    net = network(size)
    net.load_state_dict(state)
    return torch.softmax(net.eval()(torch.from_numpy(np.stack(x))), 1).detach().numpy()


def network(size):
    return nn.Sequential(nn.Linear(size, 64), nn.GELU(), nn.Dropout(0.2), nn.Linear(64, 64), nn.GELU(),
                         nn.Dropout(0.2), nn.Linear(64, 5))


def verdict(rows):
    """Return (share recognised, share clearly wrong, wrong flags) over tones 1 to 4."""
    p = judge([r[0] for r in rows])
    want = np.array([r[1] for r in rows]) - 1
    mine = p[np.arange(len(p)), want]
    wrong = (mine < 0.1) & (p.max(1) > 0.7) & (want < 4)
    full = want < 4
    return (p.argmax(1) == want)[full].mean(), wrong[full].mean(), wrong, p.argmax(1) + 1


def fit():
    clips = torch.load(DATA, weights_only=True)
    rows = [(k % 10 == 0, x, t) for k, c in enumerate(clips) for x, t, _ in
            syllables(c['symbols'], c['tones'], c['frames'], c['f0'])]
    held = torch.tensor([r[0] for r in rows])
    x, y = torch.from_numpy(np.stack([r[1] for r in rows])), torch.tensor([r[2] for r in rows]) - 1
    torch.manual_seed(0)
    net = network(x.shape[1])
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    train = (~held).nonzero()[:, 0]
    for step in range(4000):
        i = train[torch.randint(len(train), (512,))]
        loss = F.cross_entropy(net(x[i]), y[i], label_smoothing=0.02)
        opt.zero_grad()
        loss.backward()
        opt.step()
        opt.param_groups[0]['lr'] = 2e-3 * (1 - step / 4000)
    torch.save((x.shape[1], net.state_dict()), FILE)
    best = net.eval()(x[held]).argmax(1)
    table = np.zeros((5, 5), int)
    np.add.at(table, (y[held].numpy(), best.numpy()), 1)
    good, bad, *_ = verdict([(a, int(b) + 1) for a, b in zip(x[held].numpy(), y[held])])
    print(f'{len(rows)} syllables. Unseen teacher clips: recognised {good:.1%}, clearly wrong {bad:.1%}')
    print('rows: written tone 1 to 5, columns: heard\n', table)


def corpus():
    clips, found = torch.load(DATA, weights_only=True), []
    for c in clips:
        rows = list(syllables(c['symbols'], c['tones'], c['frames'], c['f0']))
        if rows:
            _, _, wrong, heard = verdict(rows)
            found += [(int(wrong.sum()), len(rows), c['name'], [(SYMBOLS[c['symbols'][r[2]]], r[1], int(h))
                      for r, w, h in zip(rows, wrong, heard) if w])]
    found.sort(key=lambda f: -f[0] / f[1])
    print(f'{sum(f[0] for f in found)} of {sum(f[1] for f in found)} syllables clearly wrong')
    for f in found[:15]:
        print(*f)


def speak(model, lines):
    """Return rows for verdict() and the text of each. The pitch is measured on the audio, not taken from the model."""
    import vocoder
    from scipy import signal

    from rmvpe import pitch
    net, voice, session = vocoder.load_int8(acoustic.Acoustic(), model), vocoder.load_int8(), vocoder.pitch_session()
    rows = []
    for line in lines:
        phones = acoustic.phonemes(line)
        audio = acoustic.synthesize(line, net, voice).numpy()
        f0 = pitch(session, signal.resample_poly(audio, 2, 3).astype('f'))[0].numpy()
        with torch.inference_mode():
            frames = acoustic.plan(phones, net)[1]
        total = min(len(f0), int(frames.sum()))
        f0 = np.pad(f0[:total], (0, int(frames.sum()) - total))
        rows += [(x, t, line, i) for x, t, i in
                 syllables([INDEX[p[0]] for p in phones], [p[1] for p in phones], frames, f0)]
    return rows


def main():
    mode, *rest = sys.argv[1:] or ['']
    if mode == 'fit':
        fit()
    elif mode == 'corpus':
        corpus()
    elif mode == 'speak':
        rows = speak(Path(rest[0]), Path(rest[1]).read_text().splitlines())
        good, bad, *_ = verdict(rows)
        print(f'{len(rows)} syllables: recognised {good:.1%}, clearly wrong {bad:.1%}')
    else:
        raise SystemExit(__doc__)


if __name__ == '__main__':
    main()
