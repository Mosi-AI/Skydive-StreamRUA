'use strict'
// A camera replay of the original 3D states. The H.264 atlas packs premultiplied
// RGB and its coverage plane side by side. Both halves have the same timestamp.
function stagePlayer(canvas, video) {
  function software() {
    const copy = document.createElement('canvas')
    const ctx = copy.getContext('2d', {willReadFrequently:true})
    const destination = canvas.getContext('2d')
    return () => {
      const w = video.videoWidth / 2, h = video.videoHeight
      if (w !== canvas.width || h !== canvas.height) {
        copy.width = w * 2
        canvas.width = w
        canvas.height = copy.height = h
      }
      ctx.drawImage(video, 0, 0)
      const rgb = ctx.getImageData(0, 0, w, h)
      const mask = ctx.getImageData(w, 0, w, h).data
      const values = rgb.data
      for (let i = 0; i < mask.length; i += 4) {
        const a = mask[i]
        if (a < 8) values[i+3] = 0
        else if (a < 248) {
          values[i] *= 255 / a
          values[i+1] *= 255 / a
          values[i+2] *= 255 / a
          values[i+3] = a
        }
      }
      destination.putImageData(rgb, 0, 0)
    }
  }
  const gl = canvas.getContext('webgl', {
    alpha:true, premultipliedAlpha:true, antialias:false, preserveDrawingBuffer:true,
  })
  if (!gl) return software()
  const program = gl.createProgram()
  function shader(type, code) {
    const handle = gl.createShader(type)
    gl.shaderSource(handle, code)
    gl.compileShader(handle)
    if (!gl.getShaderParameter(handle, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(handle))
    gl.attachShader(program, handle)
    gl.deleteShader(handle)
  }
  shader(gl.VERTEX_SHADER, `
    attribute vec2 point;
    varying vec2 uv;
    void main(){
      uv = vec2((1.0 + point.x) * .25, (1.0 - point.y) * .5);
      gl_Position = vec4(point,0.,1.);
    }`)
  shader(gl.FRAGMENT_SHADER, `
    precision highp float;
    uniform sampler2D atlas;
    varying vec2 uv;
    void main(){
      vec3 rgb = texture2D(atlas, uv).rgb;
      float a = texture2D(atlas, uv + vec2(.5, 0.)).r;
      gl_FragColor = vec4(min(rgb,vec3(a)),a);
    }`)
  gl.linkProgram(program)
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error('Video program failed')
  gl.useProgram(program)
  const pos = gl.getAttribLocation(program,'point')
  gl.bindBuffer(gl.ARRAY_BUFFER,gl.createBuffer())
  gl.bufferData(gl.ARRAY_BUFFER,new Float32Array([-1,-1,3,-1,-1,3]),gl.STATIC_DRAW)
  gl.enableVertexAttribArray(pos)
  gl.vertexAttribPointer(pos,2,gl.FLOAT,false,0,0)
  gl.bindTexture(gl.TEXTURE_2D,gl.createTexture())
  for (const k of [gl.TEXTURE_WRAP_S,gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D,k,gl.CLAMP_TO_EDGE)
  for (const k of [gl.TEXTURE_MIN_FILTER,gl.TEXTURE_MAG_FILTER]) gl.texParameteri(gl.TEXTURE_2D,k,gl.LINEAR)
  return () => {
    if(gl.isContextLost())throw Error('Video context lost')
    if (video.videoWidth / 2 !== canvas.width || video.videoHeight !== canvas.height) {
      canvas.width = video.videoWidth / 2
      canvas.height = video.videoHeight
      gl.viewport(0,0,canvas.width,canvas.height)
    }
    gl.texImage2D(gl.TEXTURE_2D,0,gl.RGBA,gl.RGBA,gl.UNSIGNED_BYTE,video)
    gl.drawArrays(gl.TRIANGLES,0,3)
  }
}
