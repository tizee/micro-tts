import type { SpeakOptions } from './engine.js'
export { presets, type Preset, type SpeakOptions } from './engine.js'

export class Voice {
  private constructor()
  /** Fetch and unpack the voice, once per page. */
  static load(): Promise<Voice>
  /** Start to speak, and stop what is still playing. Without `text`, use `write` and `end`. `speed` is 0.5 to 2. */
  speak(text?: string, options?: SpeakOptions): Speech
  stop(): void
  pause(): Promise<void> | undefined
  resume(): Promise<void> | undefined
  /** Free the memory. The voice cannot speak any more. */
  close(): Promise<void> | undefined
}

export interface Speech {
  /** Add text of any size, such as one token. */
  write(text: string): void
  /** The text is complete. */
  end(): void
  stop(): void
  /** Settles when everything was heard, or after `stop`. */
  readonly done: Promise<void>
}
