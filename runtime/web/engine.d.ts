/** Samples for each second. */
export const RATE: 24000

/** Unpack the voice from the bytes of tomorin.wasm. It blocks while it speaks, so use it in a worker. */
export function open(bytes: BufferSource): Promise<Engine>

export interface Engine {
  /** Forget all text, for a new reading. */
  clear(): void
  /** Add text of any size, such as one token. */
  write(text: string): void
  /** The text is complete. */
  end(): void
  /** Say the next piece. Undefined when no piece is ready. `speed` is 0.5 to 2. */
  next(speed?: number): { sound: Float32Array<ArrayBuffer>; skipped: string } | undefined
}
