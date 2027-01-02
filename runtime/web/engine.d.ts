/** Samples for each second. */
export const RATE: 24000
export const presets: readonly ['natural', 'soft', 'bright', 'calm', 'sleepy', 'nervous', 'child', 'deep', 'dramatic', 'robot', 'vibrato', 'chorus']
export type Preset = typeof presets[number]

/** Explicit settings override the selected preset. */
export interface SpeakOptions {
  preset?: Preset
  /** Adjust timing at direct Mandarin/English transitions. Default: true. */
  smoothSwitch?: boolean
  /** Speed multiplier, 0.5 to 2. */
  speed?: number
  /** Semitones, -8 to 8. */
  pitch?: number
  /** Pitch excursion multiplier, 0 to 1.8. */
  range?: number
  /** Formant multiplier, 0.8 to 1.25. */
  tract?: number
  /** Periodic source gain, 0 to 1.5. */
  cord?: number
  /** Noise source gain, 0 to 2. */
  air?: number
  /** Vibrato depth in semitones, 0 to 1.5. */
  shake?: number
  voices?: 1 | 2 | 3 | 4
}

/** Unpack the voice from the bytes of tomorin.wasm. It blocks while it speaks, so use it in a worker. */
export function open(bytes: BufferSource): Promise<Engine>

export interface Song {
  lyrics: string
  /** Space-separated major scale degrees with optional holds, or absolute MIDI notes. */
  notes: string | readonly { midi: number; beats: number }[]
  bpm?: number
  /** Tonic for numbered notation only. Default C4. */
  key?: string
  preset?: Preset
  /** Delayed vibrato depth in semitones, 0 to 1.5. Default 0.25. */
  vibrato?: number
}

export interface Engine {
  sing(song: Song): Float32Array<ArrayBuffer>
  /** Forget all text, for a new reading. */
  clear(): void
  /** Add text of any size, such as one token. */
  write(text: string): void
  /** The text is complete. */
  end(): void
  /** Say the next piece. Undefined when no piece is ready. `speed` is 0.5 to 2. */
  next(options?: number | SpeakOptions): Piece | undefined
}

export interface Piece {
  /** Includes any preceding gap. No extra pause follows the last piece. */
  sound: Float32Array<ArrayBuffer>
  /** Characters left out. */
  skipped: string
  /** One for every Chinese character, word and number that is said, in order. */
  marks: Mark[]
}

export interface Mark {
  /** Where it stands in all text since `clear`, as an index of the string. */
  text: number
  /** When it begins, in seconds from the start of this piece. */
  at: number
}
