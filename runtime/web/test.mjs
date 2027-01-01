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
