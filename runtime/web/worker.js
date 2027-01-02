// Runs the voice away from the page. It says one piece for every `next`, so a long text never fills the memory.

import { open, RATE } from './engine.js'

let voice
let id // The current speech.
let options, song, ended, asked

async function load() {
  const response = await fetch(new URL('./tomorin.wasm', import.meta.url))
  if (!response.ok) throw new Error(`tomorin.wasm: HTTP ${response.status}`)
  // Not the streaming form: it needs a server that knows the type of .wasm files.
  voice = await open(await response.arrayBuffer())
}

function answer() {
  if (!asked) return
  const piece = song ? { sound: voice.sing(song) } : voice.next(options)
  song = undefined
  if (!piece && !ended) return // More text will come.
  asked = false
  if (!piece) return postMessage({ id, finished: true })
  postMessage({ id, rate: RATE, ...piece }, [piece.sound.buffer])
}

const actions = {
  speak(message) {
    voice.clear()
    ;({ id, options, song } = message)
    asked = false
    ended = !!song
  },
  write({ text }) {
    voice.write(text)
  },
  end() {
    voice.end()
    ended = true
  },
  next() {
    asked = true
  },
  stop() {
    song = undefined
    voice.clear()
    asked = false
  },
}

const ready = load().then(
  () => postMessage({ ready: true }),
  (error) => {
    postMessage({ failed: String(error) })
    throw error
  },
)

onmessage = async ({ data }) => {
  await ready
  if (data.type !== 'speak' && data.id !== id) return // Left over from a stopped speech.
  try {
    actions[data.type](data)
    answer()
  } catch (error) {
    asked = false
    song = undefined
    postMessage({ id, error: String(error) }) // The page does not see errors in here by itself.
  }
}
