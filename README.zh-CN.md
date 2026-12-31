# micro-tts

[English](README.md)

**只有 1 MB 的离线语音合成。会说中文、英文和中英混合，可以在本机和浏览器里运行。**

[测试结果](#测试结果) · [快速开始](#快速开始) · [工作原理](#工作原理) · [网页接入指南](runtime/web/README.md) · [制作自己的声音](training/new-voice.zh-CN.md) · [训练](training/README.md) · [试过的路线](experiments/README.md)

`micro-tts` 是给个人助理用的小型语音合成器。助理的回复还在生成时，它就能开始朗读。库、命令行程序和网页包都叫
`tomorin`，这是声音的名字。

| | |
|---|---:|
| 两个模型加发音词典 | **995 KB** |
| 网页包，压缩后，包含全部内容 | **1.07 MB** |
| 参数量 | 957,077 |
| 速度，Apple M5 单核 | **约为实时的 500 倍** |
| 速度，同一台机器上的 WebAssembly | **约为实时的 340 倍** |
| WebAssembly 收到文字后，算出第一段声音 | 不到 10 毫秒 |
| 运行时依赖 | **0** |

- **支持流式。** 文字可以分成任意大小的片段传入，例如语言模型输出的 token。
- **会读日常文本。** 日期、时间、比分、金额、约 70 种单位、算式、电话、车次、链接和 Markdown 都会转成口语。
- **数据不离开设备。** 没有服务器。除了安装包，不下载其他内容。
- **安全的 Rust。** `runtime` 和 `runtime/engine` 禁止 `unsafe` 代码。

## 测试结果

原始数据在 [results.csv](runs/bench/results.csv)。重测命令在 [AGENTS.md](AGENTS.md#measure-again)。

### 发音清晰度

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

Apple M5，单核。本机取 50 次的中位数，WebAssembly 在 Node 26 里取 40 次的中位数。Node 和 Chrome 用同一个引擎。

| 文本 | 声音长度，本机 | 用时，本机 | 用时，WebAssembly | 第一段声音，WebAssembly |
|---|---:|---:|---:|---:|
| 好的。 | 0.6 秒 | 1.2 毫秒 | 2.2 毫秒 | 2.2 毫秒 |
| 一句中文，23 个字 | 4.7 秒 | 8.5 毫秒 | 15.1 毫秒 | 7.0 毫秒 |
| 三句中文 | 12.0 秒 | 21.3 毫秒 | 37.5 毫秒 | 3.0 毫秒 |
| 一句英文，12 个词 | 3.3 秒 | 6.3 毫秒 | 11.7 毫秒 | 5.5 毫秒 |

| | 本机 | WebAssembly |
|---|---:|---:|
| 启动，只需一次 | 14 毫秒 | 35 毫秒 |
| 内存 | 20 MB | 13 MB |

WebAssembly 按流式方式测量。它逐段朗读并加入停顿，所以声音最多长 0.8 秒。

### 体积

| 部分 | 字节 |
|---|---:|
| `voice/text.bin`：文字到频谱，439,891 个参数 | 414,677 |
| `voice/vocoder.bin`：频谱到声音，517,186 个参数 | 481,063 |
| `voice/lexicon.bin`：7,957 个汉字、多音字规则、英文拼读 | 98,803 |
| **声音合计** | **994,543** |
| `tomorin.wasm`：声音和全部代码 | 1,181,168 |
| `tomorin.wasm`，gzip 压缩后 | 1,072,549 |
| 本机程序，包含声音 | 1,575,424 |

## 快速开始

需要 Rust 1.88 或更高版本。声音已经在仓库里，不用另外下载。

### 命令行

```sh
cd runtime
cargo build --release
target/release/tomorin say '早上好！今天 23~28℃。' out.wav
echo '你 9:30 有个会。' | target/release/tomorin read > out.pcm
```

`read` 不等输入结束就开始朗读。它输出 24 kHz、16 位、单声道的采样，没有文件头。

### 网页

还需要 Node.js 和 Rust 目标 `wasm32-unknown-unknown`。

```sh
cd runtime/web
npm install && npm run build && npm pack
```

在你的项目里安装生成的 `.tgz` 文件：

```js
import { Voice } from 'tomorin'

const voice = await Voice.load() // 每个页面一次。
const speech = voice.speak() // 在点击或按键的处理函数里调用，否则浏览器可能静音。
for await (const text of reply) speech.write(text)
speech.end()
await speech.done
```

[网页接入指南](runtime/web/README.md)（英文）写了全部 API 和浏览器的坑。它还介绍了 `tomorin/engine`：不带播放器，直接返回采样。
指南也在安装包里，所以可以让编程 agent 直接读 `node_modules/tomorin/README.md`。
想看演示，就在 `runtime/web` 里运行 `python3 -m http.server`，然后打开 `/demo.html`。

### Rust

```rust
let read = |path| std::fs::read(path).unwrap();
let voice = tomorin::Voice::new(&read("voice/lexicon.bin"), &read("voice/text.bin"), &read("voice/vocoder.bin"))?;
let sound = voice.speak("你好。", 1.0)?; // 24 kHz，单声道，f32
```

这个 crate 没有发布到 crates.io。请把 `runtime/` 作为路径依赖或 Git 依赖。流式用法见 `runtime/src/lib.rs`。

## 工作原理

```mermaid
flowchart LR
  A["文本<br/>你 9:30 有个会"] --> B["口语<br/>你九点半有个会"]
  B --> C["音素和声调<br/>98 KB 词典"]
  C --> D["时长、音高、频谱<br/>44 万参数"]
  D --> E["声音，24 kHz<br/>52 万参数"]
```

1. **文本到口语。** 用规则把数字、单位和符号转成文字。`3/4` 一律读成分数。
2. **口语到音素。** 词典里有多音字规则。词典外的英文词交给一个 3.3 万参数的拼读模型。
3. **音素到频谱。** 模型先预测时长，再预测音高，最后*按这个音高*画频谱。最后这一步很关键：频谱不知道音高时，声音会发虚。
4. **频谱到声音。** 第二个模型每 10 毫秒画一帧复数频谱，再用傅里叶变换得到采样。

两个模型向大模型 [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) 学习。它模仿一小段录音，读了 291 分钟的语料。两个模型先分开训练，再一起训练，这样最终声音的误差也会教文本模型。每条语料都由 Whisper
听写检查，有错就丢掉。仓库只提供两个小模型，权重是 8 位整数。

## 项目结构

| 路径 | 内容 |
|---|---|
| [`voice/`](voice) | 正在使用的声音：两个模型和词典。编译时会放进程序 |
| [`runtime/`](runtime) | Rust 库、命令行程序和测试 |
| [`runtime/engine/`](runtime/engine) | 数值计算：解压和神经网络 |
| [`runtime/web/`](runtime/web) | WebAssembly 包 |
| [`training/`](training) | Python：文本规则、语料、训练、导出和测评 |
| [`experiments/`](experiments) | 试过但放弃的路线 |
| [`runs/`](runs) | 记录：分数、听感、日志、测试句和单次实验的脚本 |

仓库只提供成品声音，不提供录音素材、老师模型读的音频和训练权重。训练可以从成品文件继续，也可以从零开始。

## 制作自己的声音

[制作自己的声音](training/new-voice.zh-CN.md)一步一步说明怎样换音色，或者微调现在的声音。你需要大约十秒录音、一块给老师模型用的 NVIDIA 显卡，
和一个晚上的时间。文本规则、词典和运行时都不用改。

## 已知限制

- 只有一个声音，一种风格。
- 英文有轻微口音。中文里夹的英文词最不清楚。
- 国家标准字表以外的字没有读音，包括大多数繁体字。
- 网页播放器没有在 Safari 本身和手机上测试过。不带播放器的引擎在 iPhone 上听过。

## 关于声音

这个声音模仿一个动画角色，因此也模仿了她的声优。本项目是非官方项目，和两者都没有关系。不要用它冒充他人，并且要说明语音是合成的。
发布或出售带有这个声音的内容之前，请先确认权利。代码也可以用来[制作自己的声音](training/new-voice.zh-CN.md)。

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
