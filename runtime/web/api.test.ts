import type { Song, Voice } from 'tomorin'
import type { Engine } from 'tomorin/engine'

declare const voice: Voice
declare const engine: Engine
const song: Song = { lyrics: '微风', notes: '1 3-', key: 'D4', preset: 'soft' }
const playback = voice.sing(song)
playback.stop()
const done: Promise<void> = playback.done
const samples: Float32Array = engine.sing({ lyrics: '风', notes: [{ midi: 62, beats: 1.5 }] })
// @ts-expect-error A complete song is not a writable text stream.
playback.write('山')
void done
void samples
