# What was tried

Ways to a small voice that were left, in this order. Nothing here is needed for the voice in use. The words in the last
column are notes of one listener after blind tests. The scripts write to `runs/`, where the notes are too.

| Way | Files | What the listener heard |
|---|---|---|
| Large model that copies a voice, Qwen3-TTS | `voice.py`, `fast.py`, `blind.py`, `samples.py` | One sentence came close. Others began right and lost the voice, or sounded too mature |
| Bank of recorded phrases, 4-bit | `tiny.py`, `build_voice.py`, `render_units.py` | Unlike the voice, and broken at the joints, "like a joke video" |
| Classic vocoder WORLD, hand-made pulses | `continuous.py`, `excitation.py` | Noise, bubbles and an electronic sound. The phase was wrong, so the network of today predicts it |
| Voice conversion, RVC | `rvc_compare.py`, `first_corpus.py` | Closest and clear with a good source. Its retrieval index made it rough |
| GPT-SoVITS | `gsv_compare.py`, `gsv_dataset.py`, `gsv_finetune.py` | Natural and clear, with small bubbles or puffs of air |
| VoxCPM2 without tuning | `vox_compare.py`, `restore.py` | Closest to the real recording. **It became the teacher** |

The small networks had wrong turns too:

| Version | Change | Result |
|---|---|---|
| v1 | Mandarin only | Timbre right, a trembling buzz in pauses. Noise in the breath removed it |
| bi1 | English added | Understandable, but breathy and timid |
| bi-pitch | Spectrum drawn from a known pitch | Not breathy any more |
| **round three** | New dictionary | **In use** |
| round four | Teacher tuned on real speech | More like the voice in numbers, but dull to the ear. Rejected |

Some scripts need code from `training/`: run them from the root with `PYTHONPATH=training`.
