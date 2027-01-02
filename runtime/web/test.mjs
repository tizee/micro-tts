import assert from 'node:assert/strict'
import { readFileSync } from 'node:fs'
import { test } from 'node:test'
import { open, presets } from './engine.js'
import { examples } from './examples.js'

const voice = await open(readFileSync(new URL('./tomorin.wasm', import.meta.url)))
function render(text, options, split = false) {
  voice.clear()
  for (const chunk of split ? text : [text]) voice.write(chunk)
  voice.end()
  const pieces = []
  for (let part; (part = voice.next(options)); ) pieces.push(part)
  return pieces
}

test('preset changes do not leak across streams', () => {
  const text = '今天 25℃。Check the weather.'
  const baseline = render(text, 1)
  assert.equal(presets.length, 12)
  for (const preset of presets) {
    const parts = render(text, { preset }, true)
    assert(parts.length > 0)
    for (const { sound, marks } of parts) {
      assert(sound.every(v => Math.abs(v) <= 0.951))
      assert(sound.some(v => Math.abs(v) > 0.01))
      assert(marks.length > 0)
    }
    if (preset !== 'natural') assert.notDeepEqual(parts, baseline)
  }
  assert.deepEqual(render(text), baseline)
  assert.deepEqual(render(text, { preset: 'bright', speed: 1 }, true), render(text, { pitch: 2, range: 1.25, tract: 1.04 }))
})

test('reject invalid settings without consuming text', () => {
  voice.clear()
  voice.write('你好。')
  voice.end()
  for (const options of [{ preset: 'unknown' }, { cord: 0, air: 0 }, { pitch: NaN }, { tract: 2 }, { voices: 1.5 }, 0]) {
    assert.throws(() => voice.next(options), RangeError)
  }
  assert(voice.next()?.sound.length)
})

test('all demo sentences produce sound and stable marks when split', () => {
  for (const text of Object.values(examples).flat()) {
    const pieces = render(text)
    assert(pieces.length > 0, text)
    assert.deepEqual(render(text, {}, true), pieces, text)
  }
})

test('only audible pieces consume a gap, even before end() and across speed changes', () => {
  const [first] = render('你好。')
  const [last] = render('Check the log.', 1.5)
  assert(first.sound.slice(-13200).some(x => x !== 0))
  voice.clear()
  voice.write('你好。')
  assert.deepEqual(voice.next(), first)
  voice.write('！\n')
  assert.equal(voice.next(), undefined)
  voice.write('Check the log.')
  voice.end()
  const second = voice.next(1.5)
  const gap = 13200
  assert.deepEqual(second.sound.slice(0, gap), new Float32Array(gap))
  assert.deepEqual(second.sound.slice(gap), last.sound)
  assert.deepEqual(second.marks, last.marks.map(({ text, at }) => ({ text: text + 5, at: (Math.round(at * 24000) + gap) / 24000 })))
  assert.equal(voice.next(), undefined)
  assert.deepEqual(render('你好。'), [first])
})

test('a comma keeps its shorter pause between spoken pieces', () => {
  const [first, second] = render('今天下午三点开会，记得来。')
  const [alone] = render('记得来。')
  assert(first.sound.length > 0)
  assert.deepEqual(second.sound.slice(0, 6480), new Float32Array(6480))
  assert.deepEqual(second.sound.slice(6480), alone.sound)
})

test('smoothSwitch only changes adjacent languages and preserves stream marks', () => {
  const options = { smoothSwitch: true }
  for (const line of ['今天去公园。', 'Please check the build.', '等，check，完成。', 'Chrome 好。']) {
    assert.deepEqual(render(line, { smoothSwitch: false }), render(line))
  }
  const text = '请用 Slack 打开。'
  const [before] = render(text, { smoothSwitch: false })
  const [after] = render(text, options, true)
  assert.equal(after.sound.length - before.sound.length, 4 * 240)
  assert.deepEqual(after.marks.map(m => m.text), before.marks.map(m => m.text))
  assert.equal(Math.round((after.marks.at(-1).at - before.marks.at(-1).at) * 24000), 4 * 240)
  assert.deepEqual(render(text, options), [after])
  assert.deepEqual(render(text, { smoothSwitch: false }), [before])
  assert.deepEqual(render(text), [after])
  assert.throws(() => voice.next({ smoothSwitch: 'false' }), TypeError)
})

test('singing follows the cumulative clock and does not consume pending speech', () => {
  const song = { lyrics: '微风吹过山谷', notes: '1 3 5 4 2 1-', bpm: 97 }
  const baseline = render('你好。', {})
  voice.clear()
  voice.write('你好。')
  const samples = voice.sing(song)
  assert.equal(samples.length, Math.round(7 * 6000 / 97) * 240)
  assert.ok(samples.every(x => Number.isFinite(x) && Math.abs(x) <= 1))
  assert.ok(samples.some(x => Math.abs(x) > 0.1))
  const notes = [60, 64, 67, 65, 62, 60].map((midi, i) => ({ midi, beats: i === 5 ? 2 : 1 }))
  assert.deepEqual(voice.sing({ ...song, notes }), samples)
  assert.equal(voice.sing({ lyrics: '你好 hello', notes: '1 2 3 4', preset: 'chorus', bpm: 120 }).length, 48000)
  voice.end()
  assert.deepEqual(voice.next(), baseline[0])
})

test('long vowel holds the requested pitch in the second second', () => {
  for (const [key, hz] of [['A3', 220], ['C4', 261.63], ['E4', 329.63]]) {
    const sound = voice.sing({ lyrics: '啊', notes: '1-', key, bpm: 60, vibrato: 0 })
    const power = frequency => {
      let re = 0, im = 0
      for (let i = 24000; i < 45600; i++) {
        const angle = 2 * Math.PI * frequency * i / 24000
        re += sound[i] * Math.cos(angle)
        im += sound[i] * Math.sin(angle)
      }
      return re * re + im * im
    }
    assert.ok(power(hz) > 10 * Math.max(power(hz - 5), power(hz + 5)), key)
  }
})

test('invalid scores fail without poisoning the next song', () => {
  const song = { lyrics: '风', notes: '1' }
  for (const bad of [{ notes: '1 2' }, { notes: '0' }, { bpm: Infinity }, { bpm: 800 }, { bpm: 1 },
    { key: 'Cb' }, { vibrato: NaN }, { notes: [{ midi: 300, beats: 1 }] }, { lyrics: '' }, { notes: Array(65) }]) {
    assert.throws(() => voice.sing({ ...song, ...bad }))
  }
  assert.equal(voice.sing({ ...song, bpm: 120 }).length, 12000)
})

test('sustained vowels avoid large internal swells and level gaps', () => {
  const samples = voice.sing({ lyrics: '微风吹过山谷', notes: '1 3 5 4 2 1-', bpm: 96 })
  const level = (a, b) => {
    const window = samples.subarray(a * 240, b * 240)
    return 10 * Math.log10(window.reduce((sum, x) => sum + x * x, 0) / window.length)
  }
  const ends = [0, 63, 125, 188, 250, 313, 438]
  const levels = []
  for (let i = 1; i < ends.length; i++) {
    const begin = ends[i - 1] + 14, end = ends[i] - 14
    const windows = []
    for (let t = begin; t + 4 <= end; t++) windows.push(level(t, t + 4))
    assert.ok(Math.max(...windows) - Math.min(...windows) < 7, `unstable note ${i}`)
    levels.push(level(begin, end))
  }
  assert.ok(Math.max(...levels) - Math.min(...levels) < 8)
})
