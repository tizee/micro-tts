// Runs the voice away from the page. It says one piece for every `next`, so a long text never fills the memory.

const RATE = 24000
let wasm
let id // The current speech.
let speed, ended, asked

async function load() {
  const response = await fetch(new URL('./tomorin.wasm', import.meta.url))
  if (!response.ok) throw new Error(`tomorin.wasm: HTTP ${response.status}`)
  // Not the streaming form: it needs a server that knows the type of .wasm files.
  wasm = (await WebAssembly.instantiate(await response.arrayBuffer())).instance.exports
  if (!wasm.load()) throw new Error(note())
}

function note() {
  return new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, wasm.note(), wasm.note_size()))
}

function answer() {
  if (!asked) return
  const size = wasm.next(speed)
  if (size === 0 && !ended) return // More text will come.
  asked = false
  if (size < 0) return postMessage({ id, error: note() })
  if (size === 0) return postMessage({ id, finished: true })
  const sound = new Float32Array(wasm.memory.buffer, wasm.sound(), size).slice()
  postMessage({ id, sound, rate: RATE, skipped: note() }, [sound.buffer])
}

const actions = {
  speak(message) {
    wasm.clear()
    ;({ id, speed } = message)
    ended = asked = false
  },
  write({ text }) {
    const bytes = new TextEncoder().encode(text)
    const start = wasm.room(bytes.length)
    new Uint8Array(wasm.memory.buffer, start, bytes.length).set(bytes)
    wasm.add()
  },
  end() {
    wasm.end()
    ended = true
  },
  next() {
    asked = true
  },
  stop() {
    wasm.clear()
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
    postMessage({ id, error: String(error) }) // The page does not see errors in here by itself.
  }
}
