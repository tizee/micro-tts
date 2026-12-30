"""Fine-tune the teacher VoxCPM2 on real speech with LoRA. Runs on the PC, in less than 16 GB.

vox/Scripts/python.exe vox_lora.py lora/data.json lora/wav ref.wav lora/run1 --steps 120

The official script keeps the frozen weights in FP32 and needs about 20 GB. Here they stay in BF16.
Sequences follow voxcpm.training.packers: [103 ref 104] text 101 audio 102, with the loss on the audio only.
"""

import argparse
import json
import random
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import save_file
from torch.nn import functional as F
from voxcpm.model.voxcpm2 import LoRAConfig, VoxCPM2Model

from vox_speak import grouped_attention

LORA = dict(enable_lm=True, enable_dit=True, enable_proj=False, r=32, alpha=32, dropout=0.0)


def sequence(text, audio, ref):
    """Return the inputs of VoxCPM2Model.forward for one clip."""
    blank = torch.zeros(1, *audio.shape[1:])
    tokens, feats, spoken, scored = [], [], [], []

    def add(ids, sound=None, loss=0):
        n = len(ids) if sound is None else len(sound)
        tokens.append(torch.tensor(ids) if sound is None else torch.zeros(n, dtype=torch.long))
        feats.append(blank.expand(n, -1, -1) if sound is None else sound)
        spoken.append(torch.full((n,), int(sound is not None)))
        scored.append(torch.full((n,), loss))

    if ref is not None:
        add([103])
        add(None, ref)
        add([104])
    add([*text, 101])
    add(None, audio, 1)
    add([102])
    tokens, feats, spoken, scored = map(torch.cat, (tokens, feats, spoken, scored))
    labels = torch.zeros_like(tokens)
    labels[-2] = 1
    return dict(text_tokens=tokens[None], text_mask=1 - spoken[None], audio_feats=feats[None], audio_mask=spoken[None],
                loss_mask=scored[None], position_ids=None, labels=labels[None])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('data', type=Path)
    parser.add_argument('wav', type=Path)
    parser.add_argument('reference', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--steps', type=int, default=120)
    parser.add_argument('--batch', type=int, default=8)
    parser.add_argument('--save', type=int, default=20)
    parser.add_argument('--rate', type=float, default=1e-4)
    args = parser.parse_args()
    data = json.loads(args.data.read_text(encoding='utf8'))
    if torch.__version__ < '2.5':
        F.scaled_dot_product_attention = grouped_attention
    torch.manual_seed(1)
    rng = random.Random(1)
    model = VoxCPM2Model.from_local('voxcpm2', optimize=False, training=True, lora_config=LoRAConfig(**LORA))
    model.audio_vae.to('cuda')
    encode = lambda p: model._encode_wav(str(p)).float()
    ref = encode(args.reference)
    clips = {kind: [(model.text_tokenizer(r['text']), encode(args.wav / r['audio'])) for r in data[kind]] for kind in data}
    del model.audio_vae
    for name, p in model.named_parameters():
        if 'lora_' not in name:
            p.data = p.data.to(torch.bfloat16)
    model.to('cuda').train()
    weights = [p for p in model.parameters() if p.requires_grad]
    print(f'{sum(p.numel() for p in weights)} trained weights, {len(clips["train"])} clips', flush=True)
    opt = torch.optim.AdamW(weights, args.rate, weight_decay=0.01)

    def run(clip, other):
        with torch.autocast('cuda', torch.bfloat16):
            out = model(**sequence(*clip, other))
        return out['loss/diff'] + out['loss/stop']

    def check():
        # The same noise every time, or six clips could not show a trend.
        state = torch.cuda.get_rng_state()
        torch.cuda.manual_seed(7)
        with torch.no_grad():
            losses = [run(c, ref).item() for _ in range(8) for c in clips['held']]
        torch.cuda.set_rng_state(state)
        return sum(losses) / len(losses)

    print(f'step 0 held-out {check():.4f}', flush=True)
    start, order, total = perf_counter(), [], 0
    for step in range(1, args.steps + 1):
        # Short warm-up, then a constant rate, so that every checkpoint has had comparable training.
        opt.param_groups[0]['lr'] = args.rate * min(1, step / 10)
        for _ in range(args.batch):
            if not order:
                order = rng.sample(range(len(clips['train'])), len(clips['train']))
            i = order.pop()
            pick = rng.random()  # The teacher always gets the chosen reference, so train mostly that way.
            other = None if pick < 0.3 else ref if pick < 0.7 else clips['train'][rng.randrange(len(clips['train']))][1]
            loss = run(clips['train'][i], other) / args.batch
            if not torch.isfinite(loss):
                raise ValueError('Training diverged')
            loss.backward()
            total += loss.item()
        torch.nn.utils.clip_grad_norm_(weights, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % args.save == 0:
            folder = args.out / f'{step:04d}'
            folder.mkdir(parents=True, exist_ok=True)
            save_file({k: v.contiguous() for k, v in model.state_dict().items() if 'lora_' in k}, folder / 'lora_weights.safetensors')
            (folder / 'lora_config.json').write_text(json.dumps(dict(base_model='voxcpm2', lora_config=LORA)))
            print(f'step {step} epoch {step * args.batch / len(clips["train"]):.1f} train {total / args.save:.4f} '
                  f'held-out {check():.4f} {perf_counter() - start:.0f}s {torch.cuda.max_memory_allocated() / 2**30:.1f} GB', flush=True)
            total = 0


if __name__ == '__main__':
    main()
