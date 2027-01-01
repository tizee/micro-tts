// node runs/bench/run/web_exam.mjs TAG [unpacked npm package directory], from the repository root.
import { mkdirSync, readFileSync, writeFileSync } from 'node:fs'
import { resolve } from 'node:path'
import { pathToFileURL } from 'node:url'

const [, , tag, dir = 'runtime/web'] = process.argv
if (!tag || !/^[a-z0-9_-]+$/i.test(tag)) throw new Error('Expected a run name')
const { open, RATE } = await import(pathToFileURL(resolve(dir, 'engine.js')))
const voice = await open(readFileSync(resolve(dir, 'tomorin.wasm')))

function wav(parts) {
  const bytes = parts.reduce((size, sound) => size + sound.length * 2, 0)
  if (!bytes) throw new Error('Empty speech')
  const data = Buffer.alloc(44 + bytes)
  data.write('RIFF')
  data.writeUInt32LE(bytes + 36, 4)
  data.write('WAVEfmt ', 8)
  data.writeUInt32LE(16, 16)
  data.writeUInt16LE(1, 20)
  data.writeUInt16LE(1, 22)
  data.writeUInt32LE(RATE, 24)
  data.writeUInt32LE(2 * RATE, 28)
  data.writeUInt16LE(2, 32)
  data.writeUInt16LE(16, 34)
  data.write('data', 36)
  data.writeUInt32LE(bytes, 40)
  let offset = 44
  for (const sound of parts) {
    for (const x of sound) {
      if (!Number.isFinite(x)) throw new Error('Invalid audio')
      offset = data.writeInt16LE(Math.round(x * 32767), offset)
    }
  }
  return data
}

// Match the classic benchmark's two exclusions rather than scoring partial readings.
for (const [name, exclude] of [['zh400', 354], ['en200'], ['mix300'], ['short500'], ['hard100', 81]]) {
  const folder = `runs/seed/${tag}-${name}`
  mkdirSync(folder)
  const lines = readFileSync(`runs/seed/${name}.txt`, 'utf8').trimEnd().split(/\r?\n/)
  let count = 0
  for (const [i, text] of lines.entries()) {
    if (i === exclude) continue
    voice.clear()
    voice.write(text)
    voice.end()
    const parts = []
    for (let piece; (piece = voice.next({ preset: 'natural' })); ) {
      if (piece.skipped) throw new Error(`${name} ${i}: skipped ${piece.skipped}`)
      parts.push(piece.sound)
    }
    const base = `${folder}/${String(i).padStart(3, '0')}`
    writeFileSync(`${base}.wav`, wav(parts))
    writeFileSync(`${base}.txt`, text)
    count++
  }
  console.log(folder, count)
}
