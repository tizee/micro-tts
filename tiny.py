"""Offline Mandarin phrase synthesizer. Requires only Python 3.12+ and the voice file."""

import argparse
import json
import struct
import wave
from array import array
from itertools import accumulate
from pathlib import Path
from sys import byteorder
from time import perf_counter

MODEL = Path('runs/tiny/zh.voice')
BLOCK = 48
PAUSES = {'，': 140, '、': 90, '。': 300, '！': 300, '？': 300, '；': 220}


def read_voice(path):
    with path.open('rb') as f:
        header = json.loads(f.readline())
        data = f.read()
    return header['rate'], header['levels'], header['units'], data


def decode(data, levels):
    pcm = array('h')
    # Each block starts with an absolute sample, so prediction errors cannot drift.
    for first, scale, packed in struct.iter_unpack('<hH24s', data):
        delta = [round(x * scale) for x in levels]
        steps = (delta[i] for pair in packed for i in (pair & 15, pair >> 4))
        pcm.extend(accumulate(steps, initial=first))
        pcm.pop()  # The last nibble always points to the zero level.
    return pcm


def synthesize(text, path=MODEL):
    rate, levels, units, data = read_voice(path)
    text = ''.join(text.split()).translate(str.maketrans(',.!?;', '，。！？；'))
    pcm = array('h')
    pause = 0
    while text:
        if text[0] in PAUSES:
            pause = max(pause, PAUSES[text[0]])
            text = text[1:]
            continue
        unit = next((word for word in units if text.startswith(word)), None)
        if unit is None:
            raise ValueError(f'Unsupported phrase: {text[:16]}')
        if pcm and pause:
            pcm.extend(array('h', [0]) * (pause * rate // 1000))
        offset, size = units[unit]
        pcm.extend(decode(data[offset:offset + size], levels))
        text = text[len(unit):]
        pause = 0
    if not pcm:
        raise ValueError('No speech in input')
    if byteorder != 'little':
        pcm.byteswap()
    return rate, pcm.tobytes()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('text', nargs='?')
    parser.add_argument('--list', action='store_true')
    parser.add_argument('-o', type=Path, default=MODEL.with_name('speech.wav'))
    args = parser.parse_args()
    if args.list:
        print(' / '.join(read_voice(MODEL)[2]))
        return
    if not args.text:
        parser.error('Provide a supported sentence or use --list')
    if args.o.resolve() == MODEL.resolve():
        parser.error('Output must not replace the voice')
    start = perf_counter()
    try:
        rate, audio = synthesize(args.text)
    except ValueError as exc:
        parser.error(str(exc))
    with wave.open(str(args.o), 'wb') as f:
        f.setparams((1, 2, rate, 0, 'NONE', 'not compressed'))
        f.writeframes(audio)
    elapsed = perf_counter() - start
    duration = len(audio) / (rate * 2)
    print(f'{args.o} {duration:.2f}s synthesis+write={elapsed:.4f}s RTF={elapsed/duration:.4f}')


if __name__ == '__main__':
    main()
