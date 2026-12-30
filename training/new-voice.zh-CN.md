# 制作自己的声音

[English](new-voice.md)

`voice/` 里的三个文件就是完整的声音。词典适用于所有声音，所以只需要替换 `text.bin` 和 `vocoder.bin`。训练从这两个成品文件继续，不需要其他权重。

**只使用你有权使用的声音**：你自己的、已经同意的人的，或者凭空设计的（见第 1 步）。本仓库的许可证不提供任何人的声音权利。

| | |
|---|---|
| 录音 | 约 10 秒 |
| 老师模型 | 一台带 NVIDIA 显卡的电脑。VoxCPM2 需要约 8 GB 显存 |
| Whisper 检查 | 一台 Apple 芯片的 Mac |
| 训练 | 用上面的 PC；用 Mac 也行，只是慢一些 |
| 时间 | 朗读约 4 小时，检查约 1 小时，训练两次，各 15 分钟 |

两台机器都在仓库根目录运行命令。用 `runs/my-voice` 在两台机器之间传数据。

## 准备

```sh
# 两台机器：训练环境
uv venv --python 3.12 && uv pip install -r training/requirements.txt
mkdir -p .cache/rvc-assets && curl -L -o .cache/rvc-assets/rmvpe.onnx \
  https://huggingface.co/lj1995/VoiceConversionWebUI/resolve/e6d0c1a17da07c33557852f9dfa2bd44cc75737d/rmvpe.onnx

# PC：老师模型
uv venv vox --python 3.12 && uv pip install --python vox/bin/python voxcpm==2.0.3 soundfile
uvx hf download openbmb/VoxCPM2 --local-dir voxcpm2

# Mac：Whisper
uv venv .cache/mlx --python 3.12
uv pip install --python .cache/mlx/bin/python mlx-whisper==0.4.3 pypinyin==0.56.0 torch scipy soundfile
```

在 Windows 上，路径改成 `vox/Scripts/python.exe` 和 `.venv/Scripts/python.exe`。

## 1. 选参考录音

选 6 到 12 秒平静的说话声，不要有音乐、噪声或唱歌。它决定整个声音的音色，所以先用几句话多试几段，再往下做。录音发闷，做出来的声音也会发闷：我们有一整轮训练就是因此作废的。

没有录音时，可以让老师模型设计一个不属于任何人的声音：

```python
import soundfile as sf, torch
from voxcpm import VoxCPM

model = VoxCPM.from_pretrained('voxcpm2', load_denoiser=False)
torch.manual_seed(1)  # 换一个数字，就换一个声音。
sound = model.generate(text='(A calm man in his thirties, clear and warm voice)早上好，今天的会议改到下午三点，地点在二楼。')
sf.write('ref.wav', sound, model.tts_model.sample_rate)
```

## 2. 让老师朗读

可以直接用现在这个声音的 3,688 句语料。它包含中文、英文、中英混合和短句。

```sh
mkdir -p runs/my-voice && cp runs/corpus-bi3/texts.tsv runs/my-voice/
vox/bin/python training/vox_speak.py runs/my-voice/texts.tsv ref.wav runs/my-voice/source --seed 42 --limit 20   # 先听一听。
vox/bin/python training/vox_speak.py runs/my-voice/texts.tsv ref.wav runs/my-voice/source --seed 42
```

## 3. 清理和检查

```sh
export CORPUS_ROOT=runs/my-voice
.venv/bin/python training/corpus.py clean --pitch 80 180
.cache/mlx/bin/python training/corpus.py verify
```

**按你的声音设置 `--pitch`。** 它是每条语音音高中位数的允许范围，单位是 Hz。不设置时，范围是 195 到 380，只适合高音；低沉的声音会一条都留不下。80 到 180 适合一个 99 Hz 的男声。

`verify` 只留下 Whisper 听写完全正确的语音。留下约 85% 是正常的。

## 4. 训练

`prepare` 找出每个音的起止时间。两次训练都可以放到另一台机器上：第一次只需要复制 `runs/acoustic/data.pt`；第二次需要 `runs/my-voice/kept.txt`、`runs/my-voice/target/` 和音高模型。

```sh
.venv/bin/python training/acoustic.py prepare
.venv/bin/python training/acoustic.py train --minutes 15 --init voice/text.bin
.venv/bin/python training/vocoder.py train --minutes 15 --init voice/vocoder.bin
```

没见过的语音上，误差会先快速下降，几分钟后略微回升。这是正常的：从那时起，判别器会让声音更清晰。下面是我们换成另一个老师声音后测到的误差，越低越好：

| | 成品，不训练 | 从成品训练 15 分钟 | 从零训练 |
|---|---:|---:|---:|
| 文字模型，频谱误差 | 1.135 | 0.690 | 120 分钟后 0.686 |
| 声码器，频谱误差 | 0.262 | 0.215 | 没有测 |

第一行用了 4,124 条语音，第二行用了 800 条，显卡是 RTX 4080 SUPER。文字模型在 Mac M5 上训练 15 分钟，也达到了 0.685。

## 5. 先听，再替换

```sh
.venv/bin/python training/acoustic.py speak '早上好！今天 23~28℃。' new.wav \
  --model runs/acoustic/tomorin-text.bin --vocoder runs/vocoder/tomorin.bin
```

多听几句，比较加和不加 `--vocoder` 的区别。相信耳朵，不要只看数字。满意后再替换：

```sh
cp runs/acoustic/tomorin-text.bin voice/text.bin
cp runs/vocoder/tomorin.bin voice/vocoder.bin
cd runtime && cargo build --release && cd web && npm install && npm run build && npm pack
```

声音会编译进程序和 `.wasm` 文件，所以两者都要重新编译。

## 微调

| 想改什么 | 做法 |
|---|---|
| 自己常用的词不清楚 | 每个词加 5 到 10 句到 `texts.tsv`，用同一段参考录音重做第 2 到 5 步 |
| 某个字读错 | 不用训练。把词加到 `lexicon.py` 的 `FIXES` 或 `HAND`。重建词典需要[更多数据](README.md#data-that-is-not-in-the-repository) |
| 更像某个真人 | 用 5 到 10 分钟真人说话微调老师模型：先用 `vox_lora.py`，再用 `vox_speak.py --lora`。要早点停：我们训练 20 步时最好，再多英文会变差 |
| 用长录音改善音质 | 在 `vocoder.py` 里设置 `RECORDING` 和 `HELD_OUT`，声码器就会一起学习这段录音 |

现在这个声音用的录音没有公开，所以别人不能用新句子微调出完全相同的声音。

## 测试过什么

- 用一个设计出来的男声走完了第 5 步之前的整条流程，但只有 40 句。这只说明步骤可用，不说明最终音质。
- 从成品文件微调了两个模型，用的是上表里的另一个老师声音。只测了误差，没有做听感评价。
- “准备”里的命令是按现有环境整理的，没有在全新的机器上运行过。
