// The voice without a player, a worker or a download: bytes of tomorin.wasm in, samples out. For apps that store the
// file or make the sound in their own way. It blocks while it speaks, so use it in a worker.

export const RATE = 24000

/** Unpack the voice from the bytes of tomorin.wasm. */
export async function open(bytes) {
  const wasm = (await WebAssembly.instantiate(bytes)).instance.exports
  const note = () => new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, wasm.note(), wasm.note_size()))
  if (!wasm.load()) throw new Error(note())
  return {
    /** Forget all text, for a new reading. */
    clear: () => wasm.clear(),
    /** Add text of any size, such as one token. */
    write(text) {
      const bytes = new TextEncoder().encode(text)
      const start = wasm.room(bytes.length)
      new Uint8Array(wasm.memory.buffer, start, bytes.length).set(bytes)
      wasm.add()
    },
    /** The text is complete. */
    end: () => wasm.end(),
    /** Say the next piece. Undefined when no piece is ready. */
    next(speed = 1) {
      const size = wasm.next(speed)
      if (size < 0) throw new Error(note())
      if (size === 0) return undefined
      const pairs = new Uint32Array(wasm.memory.buffer, wasm.marks(), wasm.marks_size())
      const marks = []
      for (let i = 0; i < pairs.length; i += 2) marks.push({ text: pairs[i], at: pairs[i + 1] / RATE })
      return { sound: new Float32Array(wasm.memory.buffer, wasm.sound(), size).slice(), skipped: note(), marks }
    },
  }
}
