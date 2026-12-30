# tomorin for the web

Mandarin and English speech in the browser, in one voice. No server, no dependencies, 1.06 MB to download.
This file is all that a person or a coding agent needs to add the voice to an app.

## Install

Copy `tomorin-0.3.0.tgz` into your project, so that the install also works on other machines:

```sh
npm install ./vendor/tomorin-0.2.0.tgz
```

Do not link the source folder: the Vite development server refuses files outside the project (HTTP 403).
Vite and webpack 5 find the worker and the `.wasm` file by themselves, without a plugin or configuration.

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
  const speech = voice.speak()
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

1. Call `loadVoice()` early, for example when the user turns speech on. It takes one download and about 40 ms.
2. Call `speakReply()` from the click or key handler that sends the message, not after waiting for the first token.
   Browsers may mute sound that does not follow an action of the user.
3. Call `voice.stop()` when the user interrupts, sends a new message, turns speech off or leaves the view.

## API

This is the player. For an own player see [Make sound without the player](#make-sound-without-the-player).

| Call | Effect |
|---|---|
| `await Voice.load()` | Fetches and unpacks the voice. Keep one per page: it holds a worker and about 13 MB |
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

const voice = await open(bytes) // The bytes of tomorin.wasm.
voice.clear()
voice.write(text)
voice.end()
for (let piece; (piece = voice.next()); ) samples.push(piece.sound) // Float32Array, RATE samples for each second.
```

| Call | Effect |
|---|---|
| `await open(bytes)` | Unpacks the voice. Keep one: it holds about 13 MB |
| `voice.write(text)`, `voice.end()` | As above. Without `end()` the last sentence may stay silent |
| `voice.next(speed)` | Says the next piece: `{ sound, skipped, marks }`. Undefined when no piece is ready |
| `voice.clear()` | Forgets all text, before a new reading |

What an app learned that plays the sound with an `<audio>` element:

- **Make one WAV file of all pieces.** The player of the system then holds, goes back and changes the speed with the same pitch.
  17 minutes of speech took 4.5 seconds on an M5.
- **Safari lets a player begin only in a tap**, and the sound is not ready then. Play a short silent file with `loop = true` in the
  tap, and give the same element the real file later. Without `loop` the silence ends too early.
- **To mark the words while they are heard**, use `marks`. Each has the place in the text, counted from `clear()`, and the second in this
  piece at which it begins to sound; add the length of the pieces before. The voice decides these times itself before it makes the
  sound, so they are exact and need no recognition afterwards. A number or a word is one mark, however long it is said.
  Follow `audio.currentTime` in `requestAnimationFrame`: `timeupdate` comes only some four times a second.
- **Wait between two pieces** (`setTimeout`), so that the worker hears a wish to stop.
- **Limit the memory.** Sound takes 2.9 MB for each minute, so free a file when it was heard, and write a long one to the device
  (`createSyncAccessHandle` in the worker) instead of collecting it.
- **Limit one sentence** to about 100 characters. The engine starts with 9 MB, but one sentence of 400 characters without a mark took
  79 MB, and WebAssembly never gives memory back. End the worker when it has nothing to do; a new one starts in some 40 ms.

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
- `Voice` was tested in Chrome and in the WebKit build of Playwright, not in Safari itself or on phones.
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

## License

MIT + NO CLAUDE License (MITNC-1.0), see `LICENSE`. You may use the package in your own project, with any tool, also with Claude
Code. Anthropic and its affiliates may not use it. Pass on `LICENSE` and `NOTICE` with the package. The license does not cover the
rights of the character and the actress that the voice imitates.

## Build it from source

```sh
npm install && npm run build && npm pack   # needs the Rust target wasm32-unknown-unknown
```

`demo.html` shows it without a bundler: `python3 -m http.server`, then open `/demo.html`.
