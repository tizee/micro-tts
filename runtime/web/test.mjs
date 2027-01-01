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
