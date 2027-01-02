// The voice without a player, a worker or a download: bytes of tomorin.wasm in, samples out. For apps that store the
// file or make the sound in their own way. It blocks while it speaks, so use it in a worker.

export const RATE = 24000

const styles = {
  natural: {},
  soft: { pitch: -1, speed: 0.91, cord: 0.42, air: 1.55, range: 0.85 },
  bright: { pitch: 2, speed: 1.12, range: 1.25, tract: 1.04 },
  calm: { pitch: -3, range: 0.8, speed: 0.94, tract: 0.93 },
  sleepy: { pitch: -2, speed: 0.78, range: 0.65, air: 1.2 },
  nervous: { pitch: 1.5, speed: 1.09, shake: 0.55, range: 1.2 },
  child: { pitch: 4, tract: 1.16, speed: 1.1 },
  deep: { pitch: -7, tract: 0.85, speed: 0.92 },
  dramatic: { range: 1.6, pitch: 1, speed: 0.96 },
  robot: { range: 0, air: 0.85 },
  vibrato: { shake: 1, speed: 0.93 },
  chorus: { voices: 3, range: 1.1 },
}
export const presets = Object.freeze(Object.keys(styles))

function settings(options) {
  if (typeof options === 'number') options = { speed: options }
  const { preset = 'natural', smoothSwitch = true } = options
  if (typeof smoothSwitch !== 'boolean') throw new TypeError('smoothSwitch must be boolean')
  if (!presets.includes(preset)) throw new RangeError('Unknown tomorin preset')
  const { speed = 1, pitch = 0, range = 1, tract = 1, cord = 1, air = 1, shake = 0, voices = 1 } = { ...styles[preset], ...options }
  const style = [pitch, range, tract, cord, air, shake, voices]
  if (!Number.isFinite(speed) || speed < 0.5 || speed > 2) throw new RangeError('speed must be between 0.5 and 2')
  if (!style.every(Number.isFinite) || !Number.isInteger(voices) || voices < 1 || voices > 4) {
    throw new RangeError('Invalid tomorin controls')
  }
  return { speed, style, smoothSwitch }
}

function score({ lyrics, notes, bpm = 96, key = 'C4', vibrato = 0.25 }) {
  if (typeof lyrics !== 'string' || !lyrics.trim() || lyrics.length > 512) throw new RangeError('Invalid lyrics')
  if (!Number.isFinite(bpm) || bpm <= 0 || !Number.isFinite(vibrato) || vibrato < 0 || vibrato > 1.5) {
    throw new RangeError('Invalid bpm or vibrato')
  }
  if (typeof notes === 'string') {
    if (notes.length > 1024 || typeof key !== 'string' || !/^[A-G][2-5]$/.test(key)) throw new RangeError('Invalid notation or key')
    const tonic = 12 * (Number(key[1]) + 1) + [0, 2, 4, 5, 7, 9, 11]['CDEFGAB'.indexOf(key[0])]
    notes = notes.trim().split(/\s+/).map(token => {
      if (!/^[1-7]-*$/.test(token)) throw new RangeError('Expected scale degrees 1..7 with optional holds (-)')
      return { midi: tonic + [0, 2, 4, 5, 7, 9, 11][Number(token[0]) - 1], beats: token.length }
    })
  }
  if (!Array.isArray(notes) || !notes.length || notes.length > 64) throw new RangeError('Expected 1..64 notes')
  const text = new TextEncoder().encode(lyrics)
  const bytes = new Uint8Array(3 * notes.length + text.length)
  bytes.set(text, 3 * notes.length)
  let beats = 0
  for (const [i, note] of notes.entries()) {
    if (!Number.isInteger(note.midi) || note.midi < 40 || note.midi > 79 || !Number.isFinite(note.beats) || note.beats <= 0) {
      throw new RangeError('Expected MIDI 40..79 and positive beats')
    }
    beats += note.beats
    const end = Math.round(beats * 6000 / bpm)
    if (end > 3000) throw new RangeError('Phrase exceeds 30 seconds')
    bytes.set([note.midi, end & 255, end >> 8], 3 * i)
  }
  return { bytes, count: notes.length, vibrato }
}

/** Unpack the voice from the bytes of tomorin.wasm. */
export async function open(bytes) {
  const wasm = (await WebAssembly.instantiate(bytes)).instance.exports
  const note = () => new TextDecoder().decode(new Uint8Array(wasm.memory.buffer, wasm.note(), wasm.note_size()))
  if (!wasm.style || !wasm.smooth_switch || !wasm.sing) throw new Error('Use the DDSP tomorin.wasm shipped with this engine')
  if (!wasm.load()) throw new Error(note())
  const send = bytes => {
    const start = wasm.room(bytes.length)
    new Uint8Array(wasm.memory.buffer, start, bytes.length).set(bytes)
  }
  return {
    sing(song) {
      const { bytes, count, vibrato } = score(song)
      const { style } = settings({ preset: song.preset })
      wasm.style(...style)
      send(bytes)
      const size = wasm.sing(count, vibrato)
      if (size < 0) throw new Error(note())
      return new Float32Array(wasm.memory.buffer, wasm.sound(), size).slice()
    },
    /** Forget all text, for a new reading. */
    clear: () => wasm.clear(),
    /** Add text of any size, such as one token. */
    write(text) {
      send(new TextEncoder().encode(text))
      wasm.add()
    },
    /** The text is complete. */
    end: () => wasm.end(),
    /** Say the next piece. Undefined when no piece is ready. */
    next(options = {}) {
      const { speed, style, smoothSwitch } = settings(options)
      wasm.smooth_switch(smoothSwitch)
      if (!wasm.style(...style)) throw new RangeError('Invalid tomorin controls or both sources muted')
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
