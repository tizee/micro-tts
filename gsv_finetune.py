"""Fine-tune only the GPT-SoVITS v2ProPlus acoustic model. Runs on the PC.

Mirrors open1abc and open1Ba in the official webui.py. The text-to-semantic GPT stays
pretrained: the recording is Japanese singing and must not teach Mandarin prosody.
Working directory: the GPT-SoVITS checkout.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

VERSION, NAME = 'v2ProPlus', 'tomorin'
PRETRAINED = 'GPT_SoVITS/pretrained_models'
CONFIG = f'GPT_SoVITS/configs/s2{VERSION}.json'
WEIGHTS = 'SoVITS_weights_v2ProPlus'


def run(script, *args, **env):
    env = os.environ | {k: str(v) for k, v in env.items()}
    print('RUN', script, flush=True)
    subprocess.run([sys.executable, '-s', script, *args], env=env, check=True)


def merge(folder, pattern, target, header=''):
    parts = sorted(folder.glob(pattern))
    lines = [line for p in parts for line in p.read_text(encoding='utf8').strip('\n').split('\n') if line]
    if len(lines) < 50:
        raise ValueError(f'Only {len(lines)} rows for {target}')
    (folder / target).write_text(header + '\n'.join(lines) + '\n', encoding='utf8')
    print(f'{target}: {len(lines)} rows', flush=True)


def main():
    data, epochs, batch = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
    folder = Path('logs') / NAME
    (folder / f'logs_s2_{VERSION}').mkdir(parents=True, exist_ok=True)
    Path(WEIGHTS).mkdir(exist_ok=True)
    Path('TEMP').mkdir(exist_ok=True)
    generator = f'{PRETRAINED}/v2Pro/s2G{VERSION}.pth'
    shared = dict(inp_text=data / 'tomorin.list', inp_wav_dir='', exp_name=NAME, opt_dir=folder.as_posix(),
                  i_part=0, all_parts=1, _CUDA_VISIBLE_DEVICES=0, is_half=True, version=VERSION)
    steps = 'GPT_SoVITS/prepare_datasets'
    run(f'{steps}/1-get-text.py', bert_pretrained_dir=f'{PRETRAINED}/chinese-roberta-wwm-ext-large', **shared)
    merge(folder, '2-name2text-*.txt', '2-name2text.txt')
    audio = dict(cnhubert_base_dir=f'{PRETRAINED}/chinese-hubert-base',
                 sv_path=f'{PRETRAINED}/sv/pretrained_eres2netv2w24s4ep4.ckpt')
    run(f'{steps}/2-get-hubert-wav32k.py', **audio, **shared)
    run(f'{steps}/2-get-sv.py', **audio, **shared)
    run(f'{steps}/3-get-semantic.py', pretrained_s2G=generator, s2config_path=CONFIG, **shared)
    merge(folder, '6-name2semantic-*.tsv', '6-name2semantic.tsv', 'item_name\tsemantic_audio\n')

    config = json.loads(Path(CONFIG).read_text())
    config['train'] |= dict(
        batch_size=batch, epochs=epochs, text_low_lr_rate=0.4, pretrained_s2G=generator,
        pretrained_s2D=generator.replace('s2G', 's2D'), if_save_latest=True, if_save_every_weights=True,
        save_every_epoch=4, gpu_numbers='0', grad_ckpt=False, lora_rank=32)
    config['model']['version'] = config['version'] = VERSION
    config['data']['exp_dir'] = config['s2_ckpt_dir'] = folder.as_posix()
    config |= dict(save_weight_dir=WEIGHTS, name=NAME)
    path = Path('TEMP/tomorin_s2.json')
    path.write_text(json.dumps(config))
    run('GPT_SoVITS/s2_train.py', '--config', str(path), version=VERSION)
    print('FINISHED', [p.name for p in Path(WEIGHTS).glob(f'{NAME}*')], flush=True)


if __name__ == '__main__':
    main()
