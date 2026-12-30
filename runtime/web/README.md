# tomorin for the web

Mandarin and English speech in the browser. No server, no dependencies, 1.1 MB to download.

```sh
npm install && npm run build && npm pack   # needs the Rust target wasm32-unknown-unknown
npm install path/to/tomorin-0.1.0.tgz
```

```js
import { Voice } from 'tomorin'

const voice = await Voice.load() // Once per page.

async function answer(reply) {
  const speech = voice.speak() // Call it in the click or key handler, before the first await.
  for await (const text of reply) speech.write(text)
  speech.end()
  await speech.done
}
```

- `voice.speak('text', { speed: 1.2 })` reads a whole text. `speed` is 0.5 to 2.
- `voice.speak()` stops what is still playing. `voice.stop()`, `voice.pause()` and `voice.resume()` do what they say.
- `speech.done` also settles after `stop()`. It rejects if something went wrong.
- Characters without a reading, such as emoji, are left out and listed in the console.
- A strict Content-Security-Policy needs `script-src 'wasm-unsafe-eval'` and `worker-src 'self'`.
- Install the packed file. Vite refuses to serve a linked folder outside the project.

`demo.html` shows it: `python3 -m http.server`, then open `/demo.html`.
