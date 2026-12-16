'use strict'
// VFR samples from four independent clocks can be 1 ms apart. A paused native
// video may show an adjacent frame. Decode the exact sample for inspection.
class Inspector {
  constructor(canvas) {
    this.canvas = canvas
    this.generation = 0
  }

  clear() {
    this.generation++
    this.canvas.hidden = true
    delete this.canvas.dataset.frame
    if (this.decoder?.state === 'configured') this.decoder.close()
    this.decoder = null
  }

  async render(id, position) {
    this.clear()
    const version = this.generation
    const table = window.H264?.[id]
    if (!table || !window.VideoDecoder || location.protocol === 'file:') return
    try {
      if (id !== this.id) {
        this.id = id
        this.pending = fetch('media/' + id + '.mp4').then(r => {
          if (!r.ok) throw new Error('Video unavailable')
          return r.arrayBuffer()
        })
      }
      const source = await this.pending
      if (version !== this.generation) return
      const {samples} = table
      const canvas = this.canvas
      const decoder = new VideoDecoder({
        error: error => {
          if (version === this.generation) console.warn(error.message)
        },
        output: frame => {
          try {
            if (version !== this.generation || frame.timestamp !== samples[position][0]) return
            canvas.width = frame.displayWidth
            canvas.height = frame.displayHeight
            canvas.getContext('2d').drawImage(frame, 0, 0)
            canvas.dataset.frame = String(position)
            canvas.hidden = false
          } finally { frame.close() }
        }
      })
      this.decoder = decoder
      decoder.configure({
        codec: table.codec,
        description: Uint8Array.from(atob(table.config), c => c.charCodeAt(0)),
        hardwareAcceleration: 'prefer-software',
      })
      let first = position
      while (first > 0 && !samples[first][3]) first--
      for (let i = first; i <= position; i++) {
        const [timestamp, offset, size, key] = samples[i]
        decoder.decode(new EncodedVideoChunk({
          type: key ? 'key' : 'delta', timestamp,
          data: new Uint8Array(source, offset, size),
        }))
      }
      await decoder.flush()
    } catch (error) {
      if (version === this.generation) {
        this.id = null
        console.warn('Using native video seek.', error.message)
      }
    } finally {
      if (version === this.generation && this.decoder?.state === 'configured') this.decoder.close()
    }
  }
}
