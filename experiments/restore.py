"""Restore speech with Sidon v0.1 (arXiv 2509.17052, MIT): remove noise and roughness, keep the speaker.

.venv/bin/python experiments/restore.py IN_FOLDER OUT_FOLDER
Weights: sarulab-speech/sidon-v0.1 in .cache/sidon. Output is 48 kHz with the input length.
"""

import argparse
from pathlib import Path

import soundfile as sf
import torch
import torchaudio.functional as AF
from transformers import SeamlessM4TFeatureExtractor

CACHE = Path('.cache/sidon')
PAD = 24000  # The model needs 1.5 s of silence after the speech.


def load(device='cpu'):
    kind = 'cuda' if device == 'cuda' else 'cpu'
    return (SeamlessM4TFeatureExtractor.from_pretrained(CACHE),
            torch.jit.load(CACHE / f'feature_extractor_{kind}.pt', map_location=device).eval(),
            torch.jit.load(CACHE / f'decoder_{kind}.pt', map_location=device).eval(), device)


@torch.inference_mode()
def restore(audio, rate, models):
    """audio: mono float tensor, under 90 s."""
    prepare, encoder, decoder, device = models
    x = 0.9 * audio / audio.abs().max()
    x = AF.resample(AF.highpass_biquad(x[None], rate, 50), rate, 16000)[0]
    x = torch.nn.functional.pad(x, (160, PAD + 160))
    features = prepare(x.numpy(), sampling_rate=16000, return_tensors='pt')['input_features']
    hidden = encoder(features.to(device))['last_hidden_state']
    y = decoder(hidden.transpose(1, 2)).view(-1).cpu()
    return y[:round(len(audio) * 48000 / rate)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('target', type=Path)
    args = parser.parse_args()
    args.target.mkdir(parents=True, exist_ok=True)
    models = load('cuda' if torch.cuda.is_available() else 'cpu')
    for path in sorted(args.source.glob('*.wav')):
        x, rate = sf.read(path, dtype='float32', always_2d=True)
        sf.write(args.target / path.name, restore(torch.from_numpy(x.mean(1)), rate, models).numpy(), 48000)


if __name__ == '__main__':
    main()
