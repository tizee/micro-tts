// Median time of tomorin/engine in Node, for every text on the command line: node speed.mjs '你好。'
import { readFileSync } from 'node:fs'
import { open, RATE } from './engine.js'

const median = (times) => times.sort((a, b) => a - b)[times.length >> 1].toFixed(1)
const bytes = readFileSync(new URL('tomorin.wasm', import.meta.url))
const starts = []
let voice
for (let i = 0; i < 15; i++) {
  const start = performance.now()
  voice = await open(bytes)
  starts.push(performance.now() - start)
}
console.log(`load ${median(starts)} ms`)
for (const text of process.argv.slice(2)) {
  const first = []
  const all = []
  let samples
  for (let i = 0; i < 40; i++) {
    samples = 0
    voice.clear()
    const start = performance.now()
    voice.write(text)
    voice.end()
    for (let piece; (piece = voice.next()); samples += piece.sound.length) {
      if (samples === 0) first.push(performance.now() - start)
    }
    all.push(performance.now() - start)
  }
  console.log(`${(samples / RATE).toFixed(2)} s of sound: first piece ${median(first)} ms, together ${median(all)} ms`)
}
