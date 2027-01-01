"""Local listening bench. Run from the project root after ddsp.py:

PYTHONPATH=training .venv/bin/python experiments/ddsp_listen.py compare
PYTHONPATH=training .venv/bin/python experiments/ddsp_listen.py serve
"""
import argparse
import io
import json
import math
import random
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import soundfile as sf
import torch
from torch.nn import functional as F

import acoustic
import vocoder
from ddsp import DATA, OUT, SourceFilter
from vocoder import HOP, RATE, fill, inputs, mel_loss

# Minimum, maximum and default. The page uses the same bounds.
CONTROLS = {
    'pitch': (-8, 8, 0), 'range': (0, 1.8, 1), 'tract': (0.8, 1.25, 1), 'speed': (0.7, 1.4, 1),
    'cord': (0, 1.5, 1), 'air': (0, 2, 1), 'shake': (0, 1.5, 0), 'voices': (1, 4, 1),
}
PRESETS = {
    '自然': {},
    '轻声': dict(pitch=-1, speed=0.91, cord=0.42, air=1.55, range=0.85),
    '明快': dict(pitch=2, speed=1.12, range=1.25, tract=1.04),
    '沉稳': dict(pitch=-3, range=0.8, speed=0.94, tract=0.93),
    '困倦': dict(pitch=-2, speed=0.78, range=0.65, air=1.2),
    '紧张': dict(pitch=1.5, speed=1.09, shake=0.55, range=1.2),
    '童声': dict(pitch=4, tract=1.16, speed=1.1),
    '低沉': dict(pitch=-7, tract=0.85, speed=0.92),
    '夸张': dict(range=1.6, pitch=1, speed=0.96),
    '机械': dict(range=0, air=0.85),
    '颤音': dict(shake=1, speed=0.93),
    '齐声': dict(voices=3, range=1.1),
}


def level(x):
    if not torch.isfinite(x).all() or x.abs().max() < 1e-6:
        raise ValueError('No usable audio')
    return x / x.square().mean().sqrt()


def tuning(hz, voiced, settings):
    log = hz.log()
    center = log[voiced.bool()].mean()
    t = torch.arange(hz.shape[-1]) * (HOP / RATE)
    shift = settings['pitch'] + settings['shake'] * torch.sin(2 * math.pi * 5.4 * t)
    return (center + (log - center) * settings['range'] + shift * (math.log(2) / 12)).exp().clamp(65, 850)


@torch.inference_mode()
def speak(text, settings, net, synth, *, smooth_switch=True):
    if not isinstance(text, str) or not 1 <= len(text) <= 160:
        raise ValueError('请输入 1 至 160 个字符。')
    if not isinstance(settings, dict) or settings.keys() != CONTROLS.keys():
        raise ValueError('Invalid controls')
    for key, (low, high, _) in CONTROLS.items():
        if type(settings[key]) not in (int, float) or not low <= settings[key] <= high:
            raise ValueError(f'Invalid {key}')
    if type(settings['voices']) is not int or settings['cord'] == settings['air'] == 0:
        raise ValueError('请检查人数，声带和气流不能同时为零。')
    phones = acoustic.phonemes(text)
    if not any(tone for _, tone, _ in phones) or len(phones) > 400:
        raise ValueError('没有可读文字，或展开后过长。')
    x, frames = acoustic.plan(phones, net, settings['speed'], smooth_switch=smooth_switch)
    if frames.sum() > 3000:
        raise ValueError('请把句子分成 30 秒以内的短句。')
    index, place = acoustic.expand(frames)
    mel, pitch, voice = net.decode(x, index[None], place[None])
    voiced = (voice > 0).float()
    if not voiced.any():
        raise ValueError('没有检测到有声音节。')
    hz = fill((300 * (pitch / 4).exp() * voiced)[0])[None]
    edited = tuning(hz, voiced, settings)
    length = (len(index) - 1) * HOP
    count = settings['voices']
    delay = round(0.018 * RATE)
    mix = torch.zeros(length + (count - 1) * delay)
    rng = torch.Generator().manual_seed(42)
    for i in range(count):
        spread = i - (count - 1) / 2
        wave = synth(mel, hz, voiced, pitch=edited * 2 ** (spread / 30), tract=settings['tract'] * (1 + spread * 0.018),
                     cord=settings['cord'], air=settings['air'], noise=torch.randn(1, length, generator=rng))
        mix[i * delay:i * delay + length] += wave[0]
    mix = level(mix)
    return mix * min(0.12, 0.95 / mix.abs().max().item())


@torch.inference_mode()
def compare(synth):
    """Same held-out inputs for both vocoders. Do not print the blind key."""
    clips = torch.load(DATA, weights_only=True, mmap=True)['clips'][-acoustic.HELD_OUT:]
    old = vocoder.load_int8()
    folder = OUT / 'blind'
    folder.mkdir(exist_ok=False)
    order = [0, 1] * 3
    random.SystemRandom().shuffle(order)
    key, errors = [], []
    torch.manual_seed(42)
    for i, c in enumerate(clips):
        mel, f0 = c['mel'][None].float(), c['f0']
        args = mel, fill(f0)[None], (f0 > 0).float()[None]
        waves = [old(inputs(*args))[0], synth(*args)[0]]
        ref = c['audio']
        if any(w.shape != ref.shape for w in waves):
            raise ValueError('Mismatched frame clocks')
        errors.append([mel_loss(w[None], ref[None]).item() for w in waves])
        if i % 10 == 0:
            a = order[i // 10]
            group = torch.stack([level(w) for w in (ref, waves[a], waves[1 - a])])
            group *= min(0.12, 0.95 / group.abs().max().item())
            name = f'{i // 10 + 1:02d}'
            sf.write(folder / f'{name}.wav', F.pad(group, (0, RATE // 2)).flatten().numpy(), RATE)
            key.append(f'{name}\t{c["name"]}\tDDSP={2 - a}')
    (folder / 'key.tsv').write_text('\n'.join(key) + '\n')
    scores = torch.tensor(errors)
    if not scores.isfinite().all():
        raise ValueError('Invalid scores')
    for label, group in zip(['Mandarin', 'English', 'mixed', 'all'], [*scores.split(20), scores]):
        a, b = group.mean(0)
        print(f'{label} ({len(group)}): mel L1 current={a:.4f} DDSP={b:.4f}')
    net = vocoder.load_int8(acoustic.Acoustic(), acoustic.VOICE)
    for name, changes in PRESETS.items():
        settings = {k: changes.get(k, v[2]) for k, v in CONTROLS.items()}
        y = speak('早上好，昨晚睡得好吗？今天一起去散步吧。', settings, net, synth)
        sf.write(OUT / f'{name}.wav', y.numpy(), RATE)
    print(f'{len(key)} blind comparisons: reference, A, B. {len(PRESETS)} styles in {OUT}')


class Listen(BaseHTTPRequestHandler):
    timeout = 5

    def send(self, mime, body, status=200):
        self.send_response(status)
        self.send_header('Content-Type', mime)
        self.send_header('Content-Length', str(len(body)))
        self.send_header('Cache-Control', 'no-store')
        self.send_header('X-Frame-Options', 'DENY')
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == '/examples.js':
            return self.send('text/javascript; charset=utf-8', Path('runtime/web/examples.js').read_bytes())
        if self.path != '/':
            return self.send_error(404)
        page = Path(__file__).with_suffix('.html').read_text(encoding='utf8')
        self.send('text/html; charset=utf-8', page.replace('/*settings*/', json.dumps([CONTROLS, PRESETS])).encode())

    def do_POST(self):
        if self.path != '/say' or self.headers.get('Origin') != f'http://127.0.0.1:{self.server.server_port}':
            return self.send_error(403)
        try:
            n = int(self.headers.get('Content-Length', '0'))
            if not 0 < n <= 4096 or self.headers.get_content_type() != 'application/json':
                return self.send_error(400)
            data = json.loads(self.rfile.read(n))
            if not isinstance(data, dict):
                return self.send_error(400)
            y = speak(data.get('text'), data.get('controls'), self.server.net, self.server.synth, smooth_switch=self.server.smooth_switch)
        except (ValueError, KeyError, IndexError, OverflowError) as exc:
            return self.send('text/plain; charset=utf-8', str(exc).encode(), 400)
        buf = io.BytesIO()
        sf.write(buf, y.numpy(), RATE, format='WAV')
        self.send('audio/wav', buf.getvalue())


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('serve', 'compare'))
    parser.add_argument('--port', default=8138, type=int)
    parser.add_argument('--text-model', type=Path, default=acoustic.VOICE, help='acoustic weights for the listening page')
    parser.add_argument('--filter-model', type=Path, default=OUT / 'filter.bin', help='DDSP weights for the listening page')
    parser.add_argument('--smooth-switch', action=argparse.BooleanOptionalAction, default=True,
                        help='adjust bilingual timing in the listening page (default: on)')
    args = parser.parse_args()
    torch.set_num_threads(1)
    model = vocoder.load_int8(SourceFilter(), args.filter_model)
    if args.action == 'compare':
        compare(model)
    else:
        with HTTPServer(('127.0.0.1', args.port), Listen) as server:
            server.net = vocoder.load_int8(acoustic.Acoustic(), args.text_model)
            server.synth = model
            server.smooth_switch = args.smooth_switch
            print(f'http://127.0.0.1:{server.server_port}/', flush=True)
            server.serve_forever()
