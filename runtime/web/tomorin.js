// Speech in the browser, without a server.
//
//   const voice = await Voice.load()
//   const speech = voice.speak()          // In the click or key handler: browsers mute sound that nobody asked for.
//   for await (const text of reply) speech.write(text)
//   speech.end()
//   await speech.done

export { presets } from './engine.js'

const AHEAD = 10 // Seconds of sound to keep ready.

export class Voice {
  #worker
  #context
  #speech
  #count = 0

  /** Fetch and unpack the voice, once per page. */
  static load() {
    return new Promise((resolve, reject) => {
      const worker = new Worker(new URL('./worker.js', import.meta.url), { type: 'module' })
      worker.onerror = (event) => reject(new Error(event.message || 'worker.js did not load'))
      worker.onmessage = ({ data }) => (data.ready ? resolve(new Voice(worker)) : reject(new Error(data.failed)))
    })
  }

  /** Use `Voice.load()`. */
  constructor(worker) {
    this.#worker = worker
    worker.onmessage = ({ data }) => this.#speech?.receive(data)
    worker.onerror = (event) => this.#speech?.fail(new Error(event.message))
  }

  /** Start to speak, and stop what is still playing. Without `text`, use `write` and `end`. */
  speak(text, options = {}) {
    const speech = this.#start({ options })
    if (text !== undefined) {
      speech.write(text)
      speech.end()
    }
    return speech
  }

  sing(song) {
    if (!song || typeof song !== 'object') throw new TypeError('Expected a song')
    return this.#start({ song })
  }

  #start(request) {
    this.stop()
    this.#context ??= new AudioContext({ sampleRate: 24000 })
    this.#context.resume()
    const id = ++this.#count
    const post = (type, more) => this.#worker.postMessage({ type, id, ...more })
    this.#speech = new Speech(id, this.#context, post, request)
    return this.#speech
  }

  stop() {
    this.#speech?.stop()
  }

  pause() {
    return this.#context?.suspend()
  }

  resume() {
    return this.#context?.resume()
  }

  /** Free the memory. The voice cannot speak any more. */
  close() {
    this.stop()
    this.#worker.terminate()
    return this.#context?.close()
  }
}

class Speech {
  #id
  #context
  #post
  #playing = new Set()
  #until = 0 // When the last sound ends, on the clock of the context.
  #asked = false
  #finished = false
  #over = false
  #settle

  constructor(id, context, post, request) {
    this.#id = id
    this.#context = context
    this.#post = post
    /** Settles when everything was heard, or after `stop`. */
    this.done = new Promise((resolve, reject) => (this.#settle = { resolve, reject }))
    post('speak', request)
    this.#ask()
  }

  /** Add text of any size, such as one token. */
  write(text) {
    if (!this.#over) this.#post('write', { text })
  }

  /** The text is complete. */
  end() {
    if (!this.#over) this.#post('end')
  }

  stop() {
    if (this.#over) return
    this.#post('stop')
    this.#close()
    this.#settle.resolve()
  }

  fail(error) {
    if (this.#over) return
    this.#close()
    this.#settle.reject(error)
  }

  receive({ id, sound, rate, skipped, finished, error }) {
    if (id !== this.#id || this.#over) return
    if (error) return this.fail(new Error(error))
    this.#asked = false
    if (skipped) console.info(`tomorin left out ${JSON.stringify(skipped)}`)
    if (finished) this.#finished = true
    else this.#play(sound, rate)
    this.#ask()
  }

  #play(sound, rate) {
    const buffer = this.#context.createBuffer(1, sound.length, rate)
    buffer.copyToChannel(sound, 0)
    const source = this.#context.createBufferSource()
    source.buffer = buffer
    source.connect(this.#context.destination)
    const start = Math.max(this.#until, this.#context.currentTime + 0.02)
    // A late token may have already spent some or all of the inter-piece pause.
    const elapsed = this.#until ? Math.floor((start - this.#until) * rate) : 0
    let skip = 0
    while (skip < elapsed && sound[skip] === 0) skip++
    source.start(start, skip / rate)
    this.#until = start + (sound.length - skip) / rate
    this.#playing.add(source)
    source.onended = () => {
      this.#playing.delete(source)
      this.#ask()
    }
  }

  #ask() {
    if (this.#over || this.#asked) return
    if (this.#finished) {
      if (this.#playing.size) return
      this.#over = true
      this.#settle.resolve()
    } else if (this.#playing.size < 2 || this.#until - this.#context.currentTime < AHEAD) {
      this.#asked = true
      this.#post('next')
    }
  }

  #close() {
    this.#over = true
    for (const source of this.#playing) {
      source.onended = null
      source.stop()
    }
    this.#playing.clear()
  }
}
