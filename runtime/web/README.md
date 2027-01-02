# tomorin for the web

Mandarin and English speech in the browser, with one DDSP voice and 12 presets. No inference server or runtime dependencies. The WASM includes the weights.
This file is all that a person or a coding agent needs to add the voice to an app.

## Singing

Tomorin sings from lyrics and a score. It does not convert a recorded vocal performance. In listening tests, the words were clear in speech but harder to distinguish in song. The listener found the singing less natural than covers made by applying a dedicated singing voice conversion model to a human vocal recording.

After loading, start a complete phrase in a click handler:

```js
const song = { lyrics: '微风吹过山谷', notes: '1 3 5 4 2 1-', key: 'C4', bpm: 96 }
const playback = voice.sing(song)
await playback.done // Rejects on invalid input. playback.stop() ends playback early.
```

Like speech, this stops previous playback. No streaming writes. For raw 24 kHz mono samples use
`engine.sing(song)` after `open(bytes)`; it returns a Float32Array and leaves pending speech alone.

- Use one note per Mandarin syllable or English vowel. Punctuation adds no beats. Lyrics: up to 512 UTF-8 bytes and 384 phones.
- Space-separated major scale degrees 1–7, one beat each. Each trailing hyphen adds one beat. Key: A–G plus octave 2–5 (default C4).
- Alternatively use absolute pitches: `notes: [{ midi: 60, beats: 0.5 }, { midi: 64, beats: 1 }]`. Fractional beats are allowed; key is ignored.
- MIDI 40–79, 1–64 notes, at least 100 ms each, up to 30 seconds total on a 10 ms clock. Default bpm: 96.
- Optional `preset` affects timbre and layering only. `vibrato` is delayed depth in semitones (0–1.5, default 0.25).
- Experimental: no rests or multiple notes per syllable. Try short phrases before long holds.

## Install

Copy `tomorin-0.6.1.tgz` into your project, so that the install also works on other machines:

```sh
npm install ./vendor/tomorin-0.6.1.tgz
```

Do not link the source folder: the Vite development server refuses files outside the project (HTTP 403).
Vite finds the worker and WASM without a plugin. Use the tarball, not a registry package of the same name.

## Play one sentence

```html
<button id="say" disabled>试听</button>
```

```js
import { Voice, presets } from 'tomorin'

const button = document.querySelector('#say')
const voice = await Voice.load() // Run once on the client; enable the button when ready.
button.disabled = false
button.onclick = () => {
  const speech = voice.speak('今天 25℃，一起去散步吧。', { preset: 'bright', speed: 1.05 })
  speech.done.catch(console.error)
}
// On unmount, call voice.close(). Use presets to populate a selector.
```

### Mandarin / English timing (0.5.1)

```js
const speech = voice.speak('请用 Slack 打开这个文件。') // smoothSwitch is on by default
await speech.done
```

Use `{ smoothSwitch: false }` to restore 0.5.0 timing. The default adjusts the last phone before a direct language change, without inserting
silence. At normal speed it adds 10 ms to outgoing Mandarin tones 2–5 and 30 ms to English stops P/T/K/B/D/G
before Mandarin. The time adjustment scales with speed. Pauses and monolingual phrases are unaffected. Use the
returned marks, not timings from another rendering. For `tomorin/engine`, pass the option to every `next()`.
Upgrade `engine.js` and the WASM binary together. The 0.4.x measurements below predate this feature.

### Voice controls

`voice.speak(text, options)` snapshots the settings for the entire utterance. Pass `undefined` for streamed text.
The engine accepts the same options on **each** `next(options)` call. Types: `SpeakOptions`, `Preset`.
Use `presets` for all names: `natural` (default), `soft`, `bright`, `calm`, `sleepy`, `nervous`, `child`, `deep`,
`dramatic`, `robot`, `vibrato`, `chorus`. These are acoustic effects, not separate speakers or learned emotions.
Explicit values override the preset. Start with `natural` when checking pronunciation.

| Option | Range | Default | Effect |
|---|---|---:|---|
| `speed` | 0.5–2 | 1 | Speaking rate |
| `pitch` | −8 to 8 | 0 | Shift in semitones |
| `range` | 0–1.8 | 1 | Pitch variation; 0 flattens Mandarin tones |
| `tract` | 0.8–1.25 | 1 | Formant frequency multiplier; higher is brighter |
| `cord` | 0–1.5 | 1 | Periodic source gain |
| `air` | 0–2 | 1 | Noise gain; do not mute both sources |
| `shake` | 0–1.5 | 0 | Vibrato depth in semitones |
| `voices` | 1–4, integer | 1 | Staggered voices; each adds 18 ms and more CPU work |

Invalid presets and control values reject `speech.done`; the low-level engine throws synchronously.
When upgrading from 0.3, replace the JS and WASM together, including any service worker caches.
The classic weights are **not** downloaded. Existing `speed` and `next(number)` calls still work.

## Speak a reply while it arrives

```js
import { Voice } from 'tomorin'

let loading
export function loadVoice() {
  loading ??= Voice.load().catch((error) => {
    loading = undefined // Allow another try.
    throw error
  })
  return loading
}

// `reply` is any async iterable of strings, such as the tokens of a language model.
export async function speakReply(voice, reply) {
  const speech = voice.speak(undefined, { preset: 'calm' })
  try {
    for await (const text of reply) speech.write(text)
    speech.end()
  } catch (error) {
    speech.stop()
    throw error
  }
  await speech.done
}
```

1. Call `loadVoice()` early, for example when the user turns speech on. It takes one model download.
2. Call `speakReply()` from the click or key handler that sends the message, not after waiting for the first token.
   Browsers may mute sound that does not follow an action of the user.
3. Call `voice.stop()` when the user interrupts, sends a new message, turns speech off or leaves the view.

## API

This is the player. For an own player see [Make sound without the player](#make-sound-without-the-player).

| Call | Effect |
|---|---|
| `await Voice.load()` | Fetches and unpacks the voice. Keep one per page: it owns one worker |
| `voice.speak()` | Starts a speech that waits for text. Stops the one before |
| `voice.speak(text, { speed })` | Says a whole text. `speed` is 0.5 to 2, normally 1 |
| `speech.write(text)` | Adds text of any size, even half a word. Does nothing after `stop()` |
| `speech.end()` | The text is complete. **Without it, the last sentence may stay silent and `done` never settles** |
| `speech.stop()`, `voice.stop()` | Silence at once |
| `speech.done` | Settles when everything was heard, and also after `stop()`. Rejects on an error |
| `voice.pause()`, `voice.resume()` | Hold and continue |
| `voice.close()` | Frees everything. This voice cannot speak again |

Types are in `tomorin.d.ts`.

## Make sound without the player

`tomorin/engine` has no download, no worker and no player. Use it when the app stores `tomorin.wasm` itself, or wants a
file for an `<audio>` element, which also plays on a locked phone. It blocks while it speaks, so call it in a worker:

```js
import { open, RATE } from 'tomorin/engine'
import url from 'tomorin/tomorin.wasm?url' // Vite; elsewhere supply your own ArrayBuffer.

const response = await fetch(url)
if (!response.ok) throw new Error(`tomorin.wasm: HTTP ${response.status}`)
const voice = await open(await response.arrayBuffer())
const samples = []
voice.clear()
voice.write('早上好。')
voice.end()
for (let piece; (piece = voice.next({ preset: 'soft' })); ) samples.push(piece.sound) // Float32Array, RATE samples for each second.
```

| Call | Effect |
|---|---|
| `await open(bytes)` | Unpacks the voice. Keep one and reuse it |
| `voice.write(text)`, `voice.end()` | As above. Without `end()` the last sentence may stay silent |
| `voice.next(options)` | Says the next piece: `{ sound, skipped, marks }`. Undefined when no piece is ready |
| `voice.clear()` | Forgets all text, before a new reading |

Since 0.4.1 a piece includes the previous boundary's pause at the start, not a pause at the end.
`marks[].at` includes this gap. Concatenate pieces as-is. `clear()` drops any pending gap. The built-in player
counts time already spent waiting for the next token toward this pause.

What an app learned that plays the sound with an `<audio>` element:

- **Make one WAV file of all pieces.** The player of the system then holds, goes back and changes the speed with the same pitch.
  Use `RATE` as the sample rate, not the device rate.
- **Safari lets a player begin only in a tap**, and the sound is not ready then. Play a short silent file with `loop = true` in the
  tap, and give the same element the real file later. Without `loop` the silence ends too early.
- **To mark the words while they are heard**, use `marks`. Each has the place in the text, counted from `clear()`, and the second in this
  piece at which it begins to sound; add the length of the pieces before. The voice decides these times itself before it makes the
  sound, so they are exact and need no recognition afterwards. A number or a word is one mark, however long it is said.
  Follow `audio.currentTime` in `requestAnimationFrame`: `timeupdate` comes only some four times a second.
- **Wait between two pieces** (`setTimeout`), so that the worker hears a wish to stop.
- **Limit the memory.** Sound takes 2.9 MB for each minute, so free a file when it was heard, and write a long one to the device
  (`createSyncAccessHandle` in the worker) instead of collecting it.
- **Limit one sentence** to about 100 characters. Long sentences temporarily grow WASM memory. Close an idle worker to release it.

## What to send

Send the words that a person should hear, in the order in which they are shown.

- **Leave out** hidden reasoning, tool calls, JSON and code blocks. The voice would read them aloud.
- Send Markdown as it is: bold marks, headings, list marks and `[words](address)` are handled. A bare link is read as "链接" or "link".
- Do not cut the text into sentences yourself, and do not trim the pieces: spaces and line breaks decide where a pause goes.
- Numbers, times, money, units, phone numbers, train numbers and codes are read the way people say them.
- `3/4` is always a fraction. Write `3月4日` for the date.
- Characters without a reading, such as emoji, are left out and listed in the console. They do not stop the speech.

## Where it runs

- The import is safe on a server, but `Voice.load()` needs a browser. In Next.js, call it in an effect or an event handler.
- A Content-Security-Policy needs `script-src 'self' 'wasm-unsafe-eval'`, and `worker-src 'self'` if workers are limited.
- The browser needs WebAssembly SIMD.
- Test the DDSP build on your target devices. The following phone notes concern the earlier classic build.
- `tomorin/engine` with an `<audio>` element was also heard on a real iPhone, in an app on the home screen (2026-12-30): pleasant, quick
  to begin, goes on when the phone is locked, and can be held there. With the silent switch on there is no sound.
- A worker that begins from a `blob:` needs `worker-src blob:`, and a WAV file in memory needs `media-src blob:`.

## Check the integration

- [ ] A streamed reply starts to sound before it is complete.
- [ ] The last sentence is heard, also without a full stop at the end.
- [ ] A new message silences the old reply at once.
- [ ] A failed or cancelled reply stops the speech and leaves no unhandled rejection.
- [ ] The second reply does not fetch `tomorin.wasm` again.
- [ ] It works in the production build, not only in development.

## Web 0.5.1 · DDSP

On 300 mixed sentences, FireRedASR2-AED scored 123 / 2,223 errors (5.5%, 224 perfect sentences) with the new default,
versus 137 / 2,223 (216 perfect) with it off. The difference was not statistically significant (paired sign test p = 0.093).

## Web 0.4.1 · DDSP

The engine inserts pauses only between audible pieces. At default speed, all 1,498 `natural` outputs matched 0.4.0
sample for sample except for the removed 550 ms of trailing zeros. Mixed speech scored **6.2%** with FireRedASR2-AED
(137 / 2,223; 216 / 300 perfect), down from 7.2%. Silence affected recognition, not pronunciation. The table below
is the **0.4.0 baseline**, not a new Whisper measurement.

## Web 0.4.0 · DDSP

Measured with `tomorin.wasm` from the npm package and the `natural` preset, one input per sentence, including the
engine's cuts and pauses. Whisper large-v3-turbo on the PC scored Mandarin by toneless pinyin and English by word.
Recognition mistakes count too.

| Test | Error rate | Errors / units | Perfect / sentences |
|---|---:|---:|---:|
| Mandarin | 1.7% | 142 / 8,362 | 292 / 399 |
| English | 2.2% | 46 / 2,134 | 170 / 200 |
| Mixed | 8.1% | 181 / 2,223 | 206 / 300 |
| Short Mandarin | 4.3% | 110 / 2,553 | 426 / 500 |
| Hard cases | 21.8% | 1,141 / 5,239 | 44 / 99 |

FireRedASR2-AED on the same mixed audio: **7.2%** (160 / 2,223), 207 / 300 sentences perfect.
The Python DDSP prototype scored 7.0% with Whisper and 5.8% with FireRed on mixed text. Segmentation and noise differ,
so this comparison does not isolate the vocoder. As in the classic benchmark, Mandarin ID 354 and hard ID 081 are
excluded (zero-based). These are intelligibility checks, not ratings of timbre.

## Technical credits

- [di404 / 绿豆 TTS](https://github.com/di404/lvdou-tts) inspired our DDSP experiments: test voice reconstruction
  before text synthesis, learn separate harmonic and noise envelopes, and expose pitch, formant and source controls.
- [rockyfellr / small-tts](https://github.com/rockyfellr/small-tts) inspired the frozen phone classifier used as a
  training loss in the Phones experiments. The classifier is not shipped, and the Web 0.4 voice uses the classic text model.
- [nanguoyu / tinyTTS](https://github.com/nanguoyu/tinyTTS) inspired the minimal-pair tests. We score both words in the
  same sentence frame to reduce the recognizer's preference for the more common word.

These are design influences, not bundled implementations or weights. Our Rust renderer uses the standard two-real-signals
FFT identity to process both sources together and batches four frames for SIMD. See `NOTICE` for third-party material.

## License

MIT + NO CLAUDE License (MITNC-1.0), see `LICENSE`. You may use the package in your own project, with any tool, also with Claude
Code. Anthropic and its affiliates may not use it. Pass on `LICENSE` and `NOTICE` with the package. The license does not cover the
rights of the character and the actress that the voice imitates.

## Build it from source

```sh
npm ci && npm run build && npm test && npm pack   # needs the Rust target wasm32-unknown-unknown
```

`demo.html` shows it without a bundler: `python3 -m http.server`, then open `/demo.html`.
