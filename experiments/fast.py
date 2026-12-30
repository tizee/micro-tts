#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = ["mlx-audio==0.6.13", "numpy", "soundfile", "huggingface-hub"]
# ///
"""Apple Silicon: run voice.py demo once, then uv run experiments/fast.py demo."""

import argparse
from pathlib import Path
from time import perf_counter

import mlx.core as mx
import numpy as np
import soundfile as sf
from huggingface_hub import snapshot_download
from mlx_audio.tts import load

from samples import LANGUAGES, SAMPLES

BASE = Path('.cache/base4')
OUT = Path('runs/fast')
VOICE = OUT / 'tomorin.q4'
REFERENCE = Path('runs/ref-14.18.wav')


def original_voice(path=Path('runs/tomorin.f16')):
    data = path.read_bytes()
    vector = np.frombuffer(data, dtype='<f2').astype(np.float32)
    if vector.shape != (1024,) or not np.isfinite(vector).all() or not vector.any():
        raise ValueError('Expected a finite nonzero 1024-dimensional speaker vector')
    return vector


def pack(vector):
    # One FP16 scale per 32 values. Pack two signed levels per byte, biased by 7.
    blocks = vector.astype(np.float32).reshape(-1, 32)
    scale = np.maximum(np.max(abs(blocks), axis=1) / 7, 2**-24).astype('<f2')
    levels = (np.rint(blocks / scale[:, None]) + 7).astype(np.uint8).ravel()
    return scale.tobytes() + (levels[::2] | (levels[1::2] << 4)).tobytes()


def unpack(data):
    if len(data) != 576:
        raise ValueError('Expected a 576-byte q4 voice')
    scale = np.frombuffer(data, dtype='<f2', count=32).astype(np.float32)
    pairs = np.frombuffer(data, dtype=np.uint8, offset=64)
    levels = np.stack([pairs & 15, pairs >> 4], axis=1).reshape(32, 32)
    if not np.isfinite(scale).all() or (scale <= 0).any() or (levels == 15).any():
        raise ValueError('Invalid q4 voice')
    return ((levels.astype(np.float32) - 7) * scale[:, None]).ravel()


def speak(model, language, text, name, *, vector=None, transcript=None, seed=42, out=OUT,
          max_tokens=None):
    mx.random.seed(seed)
    start = perf_counter()
    if vector is None:
        if not transcript or not model.speech_tokenizer.has_encoder:
            raise ValueError('Context mode requires a transcript and audio encoder')
        reference = str(REFERENCE)
    else:
        # mlx-audio 0.6.13 accepts only audio. Route this precomputed embedding
        # through its speaker-only path without encoding it as a waveform.
        reference = mx.array(vector[None, :])
        model.extract_speaker_embedding = lambda audio: audio
    try:
        chunks = model.generate(text=text, lang_code=language, ref_audio=reference,
                                ref_text=transcript, split_pattern=None, max_tokens=max_tokens)
        audio = np.concatenate([np.asarray(chunk.audio).ravel() for chunk in chunks])
    finally:
        if vector is not None:
            del model.extract_speaker_embedding
    elapsed = perf_counter() - start
    if not audio.size or not np.isfinite(audio).all() or abs(audio).max() < 1e-4:
        raise ValueError(f'Invalid synthesis for {name}')
    duration = audio.size / model.sample_rate
    path = out / f'{name}.wav'
    sf.write(path, audio / max(1, abs(audio).max()), model.sample_rate)
    print(f'{path} duration={duration:.2f}s synthesis={elapsed:.2f}s RTF={elapsed/duration:.3f}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['demo', *LANGUAGES])
    parser.add_argument('text', nargs='?')
    parser.add_argument('--context', metavar='TRANSCRIPT', help='Japanese transcript of runs/ref-14.18.wav')
    args = parser.parse_args()
    demo = args.mode == 'demo'
    if args.context is not None and not args.context.strip():
        parser.error('Provide the reference transcript')
    if demo and args.text is not None:
        parser.error('demo uses fixed samples')
    if not demo and not (args.text or '').strip():
        parser.error('Provide text to read')
    OUT.mkdir(parents=True, exist_ok=True)
    if demo:
        original = original_voice()
        VOICE.write_bytes(pack(original))
        vector = unpack(VOICE.read_bytes())
        cosine = original @ vector / (np.linalg.norm(original) * np.linalg.norm(vector))
        print(f'voice={VOICE.stat().st_size} bytes vector_cosine={cosine:.5f}')
        snapshot_download('mlx-community/Qwen3-TTS-12Hz-0.6B-Base-4bit', local_dir=BASE,
                          revision='0d6bb6fe33f92d47a507e23b9148940e8366ab5b')
    elif not args.context:
        vector = original_voice() if args.mode == 'en' else unpack(VOICE.read_bytes())
    start = perf_counter()
    model = load(str(BASE))
    print(f'load={perf_counter()-start:.2f}s')
    if demo:
        for lang, text in SAMPLES.items():
            speak(model, LANGUAGES[lang], text, lang, vector=vector)
        speak(model, 'English', SAMPLES['en'], 'en-f16', vector=original)
        if args.context:
            speak(model, 'English', SAMPLES['en'], 'en-context', transcript=args.context)
    elif args.context:
        speak(model, LANGUAGES[args.mode], args.text, 'speech-context', transcript=args.context)
    else:
        speak(model, LANGUAGES[args.mode], args.text, 'speech', vector=vector)


if __name__ == '__main__':
    main()
