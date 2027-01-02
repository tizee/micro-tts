# DDSP inference snapshots

These are INT8 inference exports, not optimizer states or resumable training checkpoints.
The published Rust and WebAssembly voice in `voice/` is unchanged. All variants below use
`voice/lexicon.bin` from the same revision. Do not load a DDSP filter as a neural vocoder.

Paths below are relative to the repository root. `D` stands for `runs/vocoder/ddsp`.
Sizes include the dictionary once, not the runtime. Error counts use the same 399 Mandarin,
200 English and 300 mixed sentences. The last column is Whisper / FireRedASR2; the other
two are Whisper. Lower is better. These scores do not measure timbre.

| Variant | Text | Waveform | Bytes | Mandarin | English | Mixed |
|---|---|---|---:|---:|---:|---:|
| Published | voice/text.bin | voice/vocoder.bin | 994543 | 129 | 44 | 160 / 124 |
| Phones | runs/joint/phones/text.bin | runs/joint/phones/vocoder.bin | 994222 | 103 | 36 | 125 / 94 |
| DDSP | voice/text.bin | D/filter.bin | 575514 | 138 | 45 | 156 / 128 |
| DDSP + phones | runs/joint/phones/text.bin | D/filter.bin | 575478 | 111 | 32 | 149 / 94 |
| Joint | D/joint/text.bin | D/joint/filter.bin | 574181 | 104 | 45 | 151 / 101 |
| Control | D/control/text.bin | D/control/filter.bin | 573946 | 100 | 38 | 137 / 86 |

## Training and interpretation

- `runs/bench/run/phones.py` learns frame labels on 5,443 aligned teacher clips. The last 60
  are held out. `runs/bench/run/joint.py --help` describes the training entry point. The
  frozen classifier contributes a loss on predicted mel spectra, not inference weights.
- `experiments/ddsp.py` learns harmonic and noise envelopes from mel spectra and pitch.
  A fixed source-filter synthesizer renders 24 kHz audio. The initial filter trained for 15 minutes.
- `experiments/ddsp_joint.py` starts both arms from the floating-point counterparts of DDSP + phones.
  Both train for 15 minutes with half real and half predicted spectra. Only Joint sends waveform
  gradients back through the predicted spectra. Control had fewer recognition errors than Joint
  on all four measures, but no paired difference reached p < 0.05. DDSP + phones retained the
  lowest English error count. Keep these distinctions when selecting a baseline.

## Listen locally

From the repository root with the [training environment](../../../training/README.md):

```sh
D=runs/vocoder/ddsp
PYTHONPATH=training .venv/bin/python experiments/ddsp_listen.py serve \
  --text-model "$D/control/text.bin" --filter-model "$D/control/filter.bin"
```

Open http://127.0.0.1:8138/ and choose a sentence and preset. Use the two paths from another
DDSP row to switch variants. The phone classifier, training recordings and GPU are not needed.

## Spoken diction control (2027-01-02)

The singing listener reported blurred words. To separate singing from rendering, we ran `runtime/examples/stages.rs` at speed 1 with the same six spoken lines in Classic and DDSP: three Mandarin (two from the singing comparison and one sibilant contrast) and three English (stops, rhotics and sibilants). The phone sequences, mel bytes and pitch bytes matched for every pair; so did sample counts. This isolates the renderers, not the full apps: the example bypasses Classic's extra breath and final gain. Paired listening files were RMS matched with peak headroom and randomized. The listener found ordinary speech clear. No renderer preference was recorded. The diction complaint concerned singing, not speech.

For each line, group 10 ms waveform windows centered on frame times by predicted pitch (zero versus positive). Drop the first and last two frames and frames whose neighbors change voicing. The unvoiced/voiced RMS ratio differed by at most 0.4 dB between renderers at one decimal precision. This includes silence; it cannot measure articulation, spectral detail or timing of individual consonants. There is no evidence here for raising all noise gain. Listen for specific confusions before changing either model.

Architecture only: Mili-TTS 0.3.7 and chibi-tts (3434ee5) both describe separate duration and frame-level pitch, voicing and energy prediction followed by source-filter synthesis. Our acoustic model supplies mel and pitch to DDSP. Neither reference checkout contained the voice weights for this comparison; chibi-tts targets Japanese. No cross-model listening result is implied.
