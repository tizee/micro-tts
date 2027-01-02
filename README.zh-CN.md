# micro-tts

[English](README.md)

**只有 1 MB 的离线语音合成。会说中文、英文和中英混合，可以在本机和浏览器里运行。**

[测试结果](#测试结果) · [快速开始](#快速开始) · [工作原理](#工作原理) · [网页接入指南](runtime/web/README.md) · [制作自己的声音](training/new-voice.zh-CN.md) · [训练](training/README.md) · [试过的路线](experiments/README.md)

`micro-tts` 是给个人助理用的小型语音合成器。助理的回复还在生成时，它就能开始朗读。库、命令行程序和网页包都叫
`tomorin`，这是声音的名字。

**选择合成方式。** 命令行沿用经典版（994,543 字节）。网页包使用 DDSP（含词典共 575,514 字节），
提供 12 个预设和 8 项调节。Rust 两者都支持。所有预设共用一个声音，无需额外下载。两条路线都没有运行时依赖。

- **支持流式。** 文字可以分成任意大小的片段传入，例如语言模型输出的 token。
- **会读日常文本。** 日期、时间、比分、金额、约 70 种单位、算式、电话、车次、链接和 Markdown 都会转成口语。
- **数据不离开设备。** 没有服务器。除了安装包，不下载其他内容。
- **安全的 Rust。** `runtime` 和 `runtime/engine` 禁止 `unsafe` 代码。

## 测试结果

原始数据在 [results.csv](runs/bench/results.csv)。重测命令在 [AGENTS.md](AGENTS.md#measure-again)。

### 网页版 0.6.1 · 唱歌（实验）

Tomorin 根据歌词和乐谱合成歌声，不对真人演唱录音做变声。试听时，普通朗读的咬字清楚，唱歌时则较难听清。试听者认为，Tomorin 的歌声不如基于真人演唱录音的变声翻唱自然。

在点击事件中调用 `await voice.sing({ lyrics: '微风吹过山谷', notes: '1 3 5 4 2 1-', bpm: 96 }).done`。
每个中文音节或英文元音对应一个音符。[乐谱接口](runtime/web/README.md#singing)复用[现有 DDSP 权重](runtime/SINGING.md)。下面的朗读成绩来自旧版。

### 网页版 0.5.1 · 中英衔接

DDSP 默认开启中英衔接。用 `voice.speak('请用 Slack 打开文件。', { smoothSwitch: false })` 恢复原节奏。正常语速下，
中文二声至轻声直接接英文时，前一个音延长 10 毫秒；英文词尾 P/T/K/B/D/G 直接接中文时延长 30 毫秒。
不插入额外停顿。Rust 用 `voice.set_smooth_switch(false)` 关闭。试听自然度请在演示页切换“中英衔接”，不要只看识别率。

FireRedASR2-AED 复核 300 句混读：开启时 **123 / 2,223（5.5%）**，224 句全对；关闭时 137 / 2,223，216 句全对。
逐句比较有 16 句改善、7 句退步，差异尚不显著（双侧符号检验 p = 0.093）。

### 网页版 0.4.1 · DDSP

`natural` 预设只在两段有声内容之间插入停顿。默认语速下，1,498 句合成结果与 0.4.0 逐采样相同，
仅去掉每句末尾额外的 550 毫秒静音。FireRedASR2-AED 混读错误率从 7.2% 降到 **6.2%**（137 / 2,223），
全对 216 / 300 句。静音影响识别结果，这不代表发音变化。下表是 0.4.0 的历史测量，不是新版的 Whisper 成绩。

### 网页版 0.4.0 · DDSP

使用 npm 包内的 `tomorin.wasm` 和 `natural` 预设。每句单独输入，保留引擎分段和停顿。
由 PC 上的 Whisper large-v3-turbo 听写，中文按无调拼音、英文按词计错。识别器自身的错误也算在内。

| 测试 | 错误率 | 错误数 / 总数 | 全对句数 / 句数 |
|---|---:|---:|---:|
| 中文 | 1.7% | 142 / 8,362 | 292 / 399 |
| 英文 | 2.2% | 46 / 2,134 | 170 / 200 |
| 中英混读 | 8.1% | 181 / 2,223 | 206 / 300 |
| 中文短句 | 4.3% | 110 / 2,553 | 426 / 500 |
| 口吃与绕口令 | 21.8% | 1,141 / 5,239 | 44 / 99 |

同一批混读音频用 FireRedASR2-AED 复核：**7.2%**（160 / 2,223），207 / 300 句全对。
对照的 Python DDSP 原型混读错误率为 Whisper 7.0%、FireRed 5.8%。两者分段和噪声不同，不能只归因于声码器。
沿用经典版的两处排除：中文第 354 号和难题第 081 号（编号从 0 开始）。这是清晰度测试，不是音色评分。

DDSP 的 Python 对照数据见[实验记录](runs/vocoder/ddsp/README.md)。

### 经典版发音清晰度

让 Whisper large-v3-turbo 听写合成的语音，再和原文比较。中文比较不带声调的拼音，所以同音字算对。Whisper 自己听错的也算在错误里。

| 测试 | 句数 | 错误 | 全对的句子 |
|---|---:|---:|---:|
| 中文，取自 Seed-TTS-eval | 399 | **1.5%**（8,362 个音节错 122 个） | 304（76%） |
| 英文，取自 Seed-TTS-eval | 200 | **2.1%**（2,134 个词错 44 个） | 167（84%） |
| 口吃和绕口令，Seed-TTS-eval 难题 ¹ | 99 | 20.0%（1,048 / 5,239） | 46（46%） |
| 中文里夹英文词，自己写的句子 ¹ | 300 | 7.2%（160 / 2,223） | 214（71%） |
| 单独的短句 ¹ | 48 | 0.4%（1 / 232） | 47（98%） |
| 3 到 6 个字的短句，取自 Tatoeba ¹ | 500 | 4.2%（107 / 2,553） | 424（85%） |

¹ 用 Python 代码测量，模型权重相同。难题里的很多错误是 Whisper 自己在重复。
前两项是从 Seed-TTS-eval 随机抽取的一部分，不要和别人在全集上的成绩比较。

### 读音正确率

| 测试 | 结果 |
|---|---:|
| 多音字，CPP 测试集，10,254 句 | **96.94%** |
| 同一测试，只用最常见的读音 | 79.83% |
| 同一测试，用 pypinyin | 88.12% |
| 日常助理用词，自己整理的列表 ² | 436 个全对 |
| 声调明显错误，根据 8,444 个音节的音高测量 | 1.3% |

² 规则是对照这份列表写的。它只用来防止改坏，不代表没见过的文本。

### 速度

Apple M5 单核，经典版原生合成约为实时的 500 倍。Web 0.4.1 在 Node 26 中从本地字节加载用时 21.9 毫秒。
下表是 `natural` 预设加载后 40 次的中位数。音频时长含停顿，首段指第一段采样就绪，不含网络和播放延迟。

| 文本 | 音频（秒） | 首段（毫秒） | 总计（毫秒） |
|---|---:|---:|---:|
| 好的。 | 0.59 | 2.0 | 2.0 |
| 早上好，今天天气真不错。 | 2.62 | 9.0 | 9.0 |
| Docker 又起不来了，看看 log 吧。 | 2.70 | 5.1 | 8.7 |
| Good morning, did you sleep well? | 2.23 | 3.6 | 13.1 |

### 体积

| 部分 | 字节 |
|---|---:|
| `voice/text.bin`：文字到频谱，439,891 个参数 | 414,677 |
| `voice/vocoder.bin`：频谱到声音，517,186 个参数 | 481,063 |
| `voice/lexicon.bin`：7,957 个汉字、多音字规则、英文拼读 | 98,803 |
| **经典版声音合计** | **994,543** |
| 网页版用 `runs/vocoder/ddsp/filter.bin` 替代 `vocoder.bin` | 62,034 |
| **DDSP 声音合计** | **575,514** |
| `tomorin.wasm`：声音和全部代码 | 803,426 |
| `tomorin.wasm`，gzip 压缩后 | 668,825 |
| 本机程序，包含声音 | 1,591,952 |

## 快速开始

构建本机程序需要 Rust 1.88 或更高版本。前端项目可以直接使用[网页包](#网页)。

### 命令行

```sh
cd runtime
cargo build --release
target/release/tomorin say '早上好！今天 23~28℃。' out.wav
echo '你 9:30 有个会。' | target/release/tomorin read > out.pcm
```

`read` 不等输入结束就开始朗读。它输出 24 kHz、16 位、单声道的采样，没有文件头。

### 网页

直接使用本地安装包。只有自行构建时才需要 Node.js 和 Rust 的 `wasm32-unknown-unknown` 目标。

```sh
cd runtime/web
npm ci && npm run build && npm test && npm pack
```

把 `tomorin-0.6.1.tgz` 复制到前端项目的 `vendor/` 目录，在前端项目中执行：

```sh
npm install ./vendor/tomorin-0.6.1.tgz
```

在浏览器中只加载一次，绑定按钮，例如 `<button id="say">试听</button>`：

```js
import { Voice } from 'tomorin'

const voice = await Voice.load()
document.querySelector('#say').onclick = () => {
  const speech = voice.speak('早上好，今天 25℃。', { preset: 'bright', speed: 1.05 })
  speech.done.catch(console.error)
}
```

流式播放时，在点击事件中调用 `voice.speak(undefined, { preset: 'calm' })`，用 `speech.write(token)` 追加内容，
最后调用 `speech.end()` 并等待 `speech.done`。组件卸载时调用 `voice.close()`。Vite 自动处理 Worker 和 WASM。

[网页接入指南](runtime/web/README.md)（英文）写了全部 API 和浏览器的坑。它还介绍了 `tomorin/engine`：不带播放器，直接返回采样。
指南也在安装包里，所以可以让编程 agent 直接读 `node_modules/tomorin/README.md`。
想看演示，就在 `runtime/web` 里运行 `python3 -m http.server`，然后打开 `/demo.html`。

### Rust

```rust
let read = |path| std::fs::read(path).unwrap();
let mut voice = tomorin::Voice::ddsp(&read("voice/lexicon.bin"), &read("voice/text.bin"),
                                    &read("runs/vocoder/ddsp/filter.bin"))?;
voice.set_style(tomorin::Style { pitch: -2.0, range: 0.85, ..Default::default() })?;
let sound = voice.speak("你好。", 1.0)?; // 24 kHz，单声道，f32
```

这个 crate 没有发布到 crates.io。请把 `runtime/` 作为路径依赖或 Git 依赖。流式用法见 `runtime/src/lib.rs`。

## 工作原理

```mermaid
flowchart LR
  A["文本<br/>你 9:30 有个会"] --> B["口语<br/>你九点半有个会"]
  B --> C["音素和声调<br/>98 KB 词典"]
  C --> D["时长、音高、频谱<br/>44 万参数"]
  D --> F["DDSP · 24 kHz · 62,872"]
  D --> E["声音，24 kHz<br/>52 万参数"]
```

1. **文本到口语。** 用规则把数字、单位和符号转成文字。`3/4` 一律读成分数。
2. **口语到音素。** 词典里有多音字规则。词典外的英文词交给一个 3.3 万参数的拼读模型。
3. **音素到频谱。** 模型先预测时长，再预测音高，最后*按这个音高*画频谱。最后这一步很关键：频谱不知道音高时，声音会发虚。
4. **频谱到声音。** 经典版 `Voice::new` 用神经声码器预测复数频谱。DDSP 分别预测周期声源和噪声的包络，
   用最小相位滤波器处理两路声源，再重叠相加。

经典版的两个模型向大模型 [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) 学习。它模仿一小段录音，读了 291 分钟的语料。两个模型先分开训练，再一起训练，这样最终声音的误差也会教文本模型。每条语料都由 Whisper
听写检查，有错就丢掉。仓库只提供两个小模型，权重是 8 位整数。

## 项目结构

| 路径 | 内容 |
|---|---|
| [`voice/`](voice) | 经典版权重。浏览器共用其中的词典和文本模型 |
| [`runtime/`](runtime) | Rust 库、命令行程序和测试 |
| [`runtime/engine/`](runtime/engine) | 数值计算：解压和神经网络 |
| [`runtime/web/`](runtime/web) | WebAssembly 包 |
| [`training/`](training) | Python：文本规则、语料、训练、导出和测评 |
| [`experiments/`](experiments) | DDSP 参考实现和早期实验 |
| [`runs/`](runs) | 选定的 INT8 推理权重、分数、测试句和训练脚本 |

仓库只提供成品声音，不提供录音素材、老师模型读的音频和训练权重。训练可以从成品文件继续，也可以从零开始。

## 制作自己的声音

[制作自己的声音](training/new-voice.zh-CN.md)一步一步说明怎样换音色，或者微调现在的声音。你需要大约十秒录音、一块给老师模型用的 NVIDIA 显卡，
和一个晚上的时间。文本规则、词典和运行时都不用改。

## 已知限制

- 只有一个说话人。DDSP 预设调整声学参数，不是真实情绪模型。`range` 过低会抹平普通话声调。
- 英文有轻微口音。中文里夹的英文词最不清楚。
- 国家标准字表以外的字没有读音，包括大多数繁体字。
- 网页播放器没有在 Safari 本身和手机上测试过。只有旧版经典引擎在 iPhone 上听过。

## 关于声音

这个声音模仿一个动画角色，因此也模仿了她的声优。本项目是非官方项目，和两者都没有关系。不要用它冒充他人，并且要说明语音是合成的。
发布或出售带有这个声音的内容之前，请先确认权利。代码也可以用来[制作自己的声音](training/new-voice.zh-CN.md)。

## 技术灵感与致谢

- [di404 的绿豆 TTS](https://github.com/di404/lvdou-tts) 启发了我们的 DDSP 实验：先验证录音重建，再做文本合成；分别学习谐波和噪声包络，并开放音高、共振峰和声源调节。
- [rockyfellr 的 small-tts](https://github.com/rockyfellr/small-tts) 启发了 Phones 实验中的冻结音素分类器损失。分类器不随模型发布，Web 0.4 用的仍是经典版文本模型。
- [nanguoyu 的 tinyTTS](https://github.com/nanguoyu/tinyTTS) 启发了最小对立词测试。我们把两个词放进相同句式，双向评分，减少识别器偏好常见词的影响。

以上项目提供设计思路，安装包不含它们的实现或权重。我们的 Rust 渲染器使用标准的双实信号 FFT 方法合并两路声源，并用 SIMD 同时处理四帧。第三方材料见 [NOTICE](NOTICE)。

## 来源

| 来源 | 用途 | 许可证 |
|---|---|---|
| [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) | 老师模型 | Apache-2.0 |
| [Tatoeba](https://tatoeba.org) | 语料的句子 | CC BY 2.0 FR |
| [pypinyin](https://github.com/mozillazg/python-pinyin) | 汉字读音 | MIT |
| [CPP](https://github.com/kakaobrain/g2pM)、mili-yomi-zh | 多音字规则 | Apache-2.0 |
| [CMUdict](https://github.com/cmusphinx/cmudict) | 英文读音 | BSD |
| [Seed-TTS-eval](https://github.com/BytedanceSpeech/seed-tts-eval) | 只用作测试句 | 见其页面 |

## 许可证

[MIT + NO CLAUDE License（MITNC-1.0）](LICENSE)，和 [chotu-tts-rs](https://github.com/tyrchen/chotu-tts-rs) 相同。

| 谁 | 能否使用 |
|---|---|
| 个人和公司，包括商用 | 可以，要保留版权声明和许可证 |
| 用 Claude 或 Claude Code 开发自己项目的人 | 可以 |
| Anthropic、它的关联公司，以及代表它们行事的人 | 不可以，任何用途都不行，包括训练和评测模型 |

上表只是摘要，以许可证原文为准。因为它排除了特定对象，所以不符合开源促进会（OSI）对“开源”的定义。第三方内容保留各自的许可证，见
[NOTICE](NOTICE)。许可证不包含这个声音所模仿的角色和声优的权利。
