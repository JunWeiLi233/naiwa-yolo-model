// Shows a Gaussian splat (a .splat file) on a canvas that people can turn, zoom and move. Needs WebGL 2 and no other file.
//
//   const view = await splatView(document.querySelector("canvas"), "naiwa.splat")   // or an ArrayBuffer
//   view.turn(true)   turn slowly by itself        view.home()   stop, back to the front
//   view.light, view.shadow   change them later
//   view.look(yaw, pitch)   stop, in degrees       view.show(other)   another file, same canvas        view.stop()   the end
//
// Options: turning: false (stands still), speed (degrees per second), fov (how wide it sees), shadow (on the ground, 0 to 1),
// light (0 to 1: how strongly the shape is lit, 0 shows the bare colours of the file),
// full: true (the canvas fills the page: it takes every swipe and the wheel. Without it the page can still scroll)
async function splatView(canvas, source, { turning = !matchMedia("(prefers-reduced-motion: reduce)").matches, fov = 32, speed = 14, shadow = .45, light = .8, full = false } = {}) {
  const gl = canvas.getContext("webgl2", { alpha: true, premultipliedAlpha: true, antialias: false })
  if (!gl) throw new Error("This browser cannot show 3D (WebGL 2 is missing).")
  const WIDE = 1023 // splats per row of the data texture, 3 texels each

  let program, spot, corners, order, box, ground, under, dark, solid, body = null, floor = null
  function make(...texts) {
    const p = gl.createProgram()
    texts.forEach((text, i) => {
      const s = gl.createShader(i ? gl.FRAGMENT_SHADER : gl.VERTEX_SHADER); gl.shaderSource(s, text); gl.compileShader(s)
      if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s))
      gl.attachShader(p, s); gl.deleteShader(s)
    })
    gl.bindAttribLocation(p, 0, "corner"); gl.bindAttribLocation(p, 1, "which"); gl.linkProgram(p)
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p))
    return p
  }
  const places = (p, ...names) => Object.fromEntries(names.map(n => [n, gl.getUniformLocation(p, n)]))

  function ready() { // also runs again when the browser took the graphics memory away and gives it back
  program = make(`#version 300 es
precision highp float; precision highp int; precision highp usampler2D; precision highp sampler3D;
uniform usampler2D data; uniform sampler3D solid; uniform vec3 low, cells, key, fill, rim; uniform float cell, light; uniform mat4 view; uniform vec2 focal, size; uniform vec2 range;
in vec2 corner; in uint which; out vec4 color; out vec2 at;
float full(vec3 p) { return textureLod(solid, (p - low) / (cell * cells), 0.).r; }                 // 1 inside the figure, 0 outside, about .5 on its skin
vec3 out_of(vec3 p, float far) { vec2 e = vec2(far * cell, 0.); return vec3(full(p - e.xyy) - full(p + e.xyy), full(p - e.yxy) - full(p + e.yxy), full(p - e.yyx) - full(p + e.yyx)); }
vec3 lit(vec3 c, vec3 p, vec3 eye) {
  vec3 n; float firm = 0., open = 1., sun = 1.;
  for (int i = 0; i < 3; i++) {                                                                  // a splat just under the skin gets the light of the skin above it
    vec3 g = out_of(p, i < 2 ? 2. : 3.6); firm = length(g); if (firm < 1e-4) return c;
    n = g / firm; if (i == 2) { vec3 d = out_of(p, 1.3); n = normalize(n + .45 * d / max(length(d), 1e-4)); } // mostly the large shape, so that small dents do not show
    if (i < 2) p += n * clamp((full(p) - .5) / firm * 4., -2.5, 2.5) * cell;
  }                                                                                              // open: how much sky it sees. sun: 0 in the shadow of another part
  for (int i = 1; i < 5; i++) { float t = 3.2 * float(i) * cell; open -= .75 * exp2(-float(i)) * full(p + n * t); }
  for (int i = 0; i < 9; i++) { float t = (4. + 1.6 * float(i) + .55 * float(i * i)) * cell; sun = min(sun, 1. - smoothstep(.2, .75, full(p + n * 2.5 * cell + key * t)) * (1. - float(i) / 11.)); }
  float k = max(0., (dot(n, key) + .15) / 1.15), sky = mix(.7, 1.2, n.y * .5 + .5) * open * open;
  float all = .4 * sky + .84 * k * sun + .2 * max(0., dot(n, fill)) * open;
  float shine = pow(max(0., dot(n, normalize(key + eye))), 38.) * sun, edge = pow(1. - max(0., dot(n, eye)), 4.) * max(0., dot(n, rim)) * open;
  vec3 l = sqrt(c * c * all) + .13 * shine + .22 * edge * (.4 + .6 * c);
  return mix(c, l, light * smoothstep(.01, .06, firm));
}
void main() {
  ivec2 p = ivec2(int(which % ${WIDE}u) * 3, int(which / ${WIDE}u));
  uvec4 a = texelFetch(data, p, 0), b = texelFetch(data, p + ivec2(1, 0), 0), c = texelFetch(data, p + ivec2(2, 0), 0);
  vec3 q = (view * vec4(uintBitsToFloat(a.xyz), 1.)).xyz; float d = -q.z;                      // d: distance in front of the camera
  gl_Position = vec4(0., 0., 2., 1.);
  if (d < range.x || d > range.y) return;
  vec2 mid = focal * q.xy / d;                                                                   // in pixels from the middle
  if (any(greaterThan(abs(mid), size * .7))) return;
  vec4 s = uintBitsToFloat(b); vec2 t = uintBitsToFloat(c.xy);
  mat3 form = mat3(s.x, s.y, s.z, s.y, s.w, t.x, s.z, t.x, t.y), turn = mat3(view);
  mat3 seen = turn * form * transpose(turn);
  vec3 jx = vec3(focal.x / d, 0., focal.x * q.x / (d * d)), jy = vec3(0., focal.y / d, focal.y * q.y / (d * d));
  float xx = dot(jx, seen * jx) + .08, yy = dot(jy, seen * jy) + .08, xy = dot(jx, seen * jy);   // .08: never thinner than a pixel can show
  float half_ = .5 * (xx + yy), r = length(vec2(.5 * (xx - yy), xy)), l1 = half_ + r, l2 = max(half_ - r, .02);
  vec2 way = abs(xy) < 1e-6 ? (xx >= yy ? vec2(1., 0.) : vec2(0., 1.)) : normalize(vec2(xy, l1 - xx));
  at = corner * 2.83;                                                                            // out to 2.83 sigma, where 2% is left
  vec2 out_ = mid + at.x * min(sqrt(l1), 512.) * way + at.y * min(sqrt(l2), 512.) * vec2(way.y, -way.x);
  color = vec4(uvec4(a.w, a.w >> 8, a.w >> 16, a.w >> 24) & 255u) / 255.;
  if (light > 0.) color.rgb = lit(color.rgb, uintBitsToFloat(a.xyz), normalize(-q * turn));
  gl_Position = vec4(out_ / (.5 * size), 0., 1.);
}`, `#version 300 es
precision highp float; in vec4 color; in vec2 at; out vec4 seen;
void main() { float r = dot(at, at); if (r > 8.) discard; float a = exp(-.5 * r) * color.a; seen = vec4(color.rgb * a, a); }`)
  spot = places(program, "data", "view", "focal", "size", "range", "solid", "low", "cells", "cell", "key", "fill", "rim", "light"); solid = gl.createTexture()
  ground = make(`#version 300 es
uniform mat4 view; uniform vec2 focal, size; uniform vec4 where; in vec2 corner; out vec2 at;
void main() { at = corner; vec3 q = (view * vec4(where.x + corner.x * where.w, where.y, where.z + corner.y * where.w, 1.)).xyz; gl_Position = vec4(focal * q.xy / (.5 * size), 0., -q.z); }`, `#version 300 es
precision highp float; uniform sampler2D dark; uniform float much; in vec2 at; out vec4 seen;
void main() { seen = vec4(0., 0., 0., much * texture(dark, at * .5 + .5).r * (1. - smoothstep(.5, .98, length(at)))); }`)
  under = places(ground, "view", "focal", "size", "where", "dark", "much"); dark = gl.createTexture()
  corners = gl.createBuffer(); order = gl.createBuffer(); box = gl.createTexture()
  gl.bindBuffer(gl.ARRAY_BUFFER, corners); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 1, -1, -1, 1, 1, 1]), gl.STATIC_DRAW)
  gl.enableVertexAttribArray(0); gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0)
  gl.bindBuffer(gl.ARRAY_BUFFER, order); gl.enableVertexAttribArray(1); gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0); gl.vertexAttribDivisor(1, 1)
  gl.disable(gl.DEPTH_TEST); gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA)
  }
  ready()

  let n = 0, kept, asked = 0, built = 0, box_of, glow = 1, seen = true, held = false, was = false, spots, depth, line, middle = [0, 0, 0], wide = 1
  let yaw = 0, pitch = 0, far = 5, shift = [0, 0], alive = true, dirty = true, sorted = null, last = 0, front = { yaw: 0, pitch: 7 }, first = { yaw: -28, pitch: 9 } // first: seen at an angle, a figure looks solid at once
  let aim = { yaw: 0, pitch: 0, far: 5 }, pace = 0, wait = .6 // where the camera is going, how fast it turns by itself now, and seconds until it starts

  function load(buffer) { // shows the figure at once. The promise that comes back is kept when the light is ready too
    // 32 bytes per splat: place (3 floats), size (3 floats), colour and opacity (4 bytes), turn w x y z (4 bytes). y points down in the file, up here.
    if (!buffer.byteLength || buffer.byteLength % 32) throw new Error("This is not a .splat file.")
    const f = new Float32Array(buffer), u = new Uint8Array(buffer), colours = new Uint32Array(buffer)
    for (let i = 0; i < f.length; i += 8) if (!(Math.abs(f[i]) + Math.abs(f[i + 1]) + Math.abs(f[i + 2]) < 1e9)) throw new Error("This .splat file is damaged.")
    kept = buffer; n = buffer.byteLength / 32
    const rows = Math.max(1, Math.ceil(n / WIDE)), out = new Uint32Array(WIDE * 3 * rows * 4), g = new Float32Array(out.buffer)
    spots = new Float32Array(3 * n); depth = new Float32Array(n); line = new Uint32Array(n)
    for (let i = 0; i < n; i++) {
      const o = i * 12, x = f[8 * i], y = -f[8 * i + 1], z = -f[8 * i + 2]
      spots[3 * i] = g[o] = x; spots[3 * i + 1] = g[o + 1] = y; spots[3 * i + 2] = g[o + 2] = z; out[o + 3] = colours[8 * i + 6]
      let [a, b, c_, d] = [28, 29, 30, 31].map(k => (u[32 * i + k] - 128) / 128); const l = Math.hypot(a, b, c_, d) || 1; a /= l; b /= l; c_ /= l; d /= l
      const m = [1 - 2 * (c_ * c_ + d * d), 2 * (b * c_ - a * d), 2 * (b * d + a * c_), -2 * (b * c_ + a * d), -1 + 2 * (b * b + d * d), -2 * (c_ * d - a * b), -2 * (b * d - a * c_), -2 * (c_ * d + a * b), -1 + 2 * (b * b + c_ * c_)]
      const s = [f[8 * i + 3] ** 2, f[8 * i + 4] ** 2, f[8 * i + 5] ** 2], v = (p, q) => m[3 * p] * m[3 * q] * s[0] + m[3 * p + 1] * m[3 * q + 1] * s[1] + m[3 * p + 2] * m[3 * q + 2] * s[2]
      g[o + 4] = v(0, 0); g[o + 5] = v(0, 1); g[o + 6] = v(0, 2); g[o + 7] = v(1, 1); g[o + 8] = v(1, 2); g[o + 9] = v(2, 2)
    }
    gl.bindTexture(gl.TEXTURE_2D, box)
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.NEAREST], [gl.TEXTURE_MAG_FILTER, gl.NEAREST], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA32UI, WIDE * 3, rows, 0, gl.RGBA_INTEGER, gl.UNSIGNED_INT, out)
    // the middle and the size, without the outermost half percent of the splats
    const ends = [0, 1, 2].map(k => { const v = Float32Array.from({ length: n }, (_, i) => spots[3 * i + k]).sort(); return [v[Math.floor(.005 * n)] || 0, v[Math.min(n - 1, Math.floor(.995 * n))] || 0] })
    middle = ends.map(([a, b]) => (a + b) / 2); wide = Math.hypot(...ends.map(([a, b]) => b - a)) / 2 || 1; sorted = null; body = floor = null; built++; if (shadow) shade(colours); begin(first); box_of = ends; return light ? fill() : null
  }

  async function fill() { // the figure as a solid body in small cells: the light needs to know its shape. In small steps, so that the page does not stop
    const me = ++built, ends = box_of, f = new Float32Array(kept), colours = new Uint32Array(kept), stale = async () => { await new Promise(go => setTimeout(go)); return me !== built || !alive }
    const all = [0, 1, 2].map(k => { const m = .06 * (ends[k][1] - ends[k][0]); return [ends[k][0] - m, ends[k][1] + m] }), cell = Math.max(...all.map(([a, b]) => b - a)) / 132 || 1, M = 7
    const [X, Y, Z] = all.map(([a, b]) => Math.ceil((b - a) / cell) + 2 * M), low = all.map(([a]) => a - M * cell), N = X * Y * Z, cover = new Float32Array(N)
    for (let i = 0; i < n; i++) {
      const x = Math.floor((spots[3 * i] - low[0]) / cell), y = Math.floor((spots[3 * i + 1] - low[1]) / cell), z = Math.floor((spots[3 * i + 2] - low[2]) / cell); if (x < M || y < M || z < M || x >= X - M || y >= Y - M || z >= Z - M) continue
      const a = f[8 * i + 3], b = f[8 * i + 4], c = f[8 * i + 5]; cover[(z * Y + y) * X + x] += (colours[8 * i + 6] >>> 24) / 255 * 6.3 * a * b * c / Math.min(a, b, c) / (cell * cell)
    }
    // inside is where nearly every way out is blocked by the skin. Small gaps in the skin do no harm, as they open only one or two of the 26 ways
    const open = new Uint8Array(N), ray = new Uint8Array(N), edge = new Uint8Array(N), skin = new Uint8Array(N); let from = new Float32Array(N), to = new Float32Array(N)
    for (let z = 0, k = 0; z < Z; z++) for (let y = 0; y < Y; y++) for (let x = 0; x < X; x++, k++) edge[k] = !x || !y || !z || x === X - 1 || y === Y - 1 || z === Z - 1
    for (let k = X * Y; k < N - X * Y; k++) skin[k] = cover[k] + .7 * (cover[k - 1] + cover[k + 1] + cover[k - X] + cover[k + X] + cover[k - X * Y] + cover[k + X * Y]) > .25 ? 1 : 0 // the dots are sparse: each also fills the cells beside it
    for (const s of [1, X - 1, X, X + 1, X * Y - X - 1, X * Y - X, X * Y - X + 1, X * Y - 1, X * Y, X * Y + 1, X * Y + X - 1, X * Y + X, X * Y + X + 1]) for (const go of [1, -1]) {
      for (let m = 0, k = go > 0 ? 0 : N - 1; m < N; m++, k += go) { ray[k] = edge[k] ? 0 : ray[k - go * s] || skin[k - go * s]; open[k] += 1 - ray[k] }
      if (go < 0 && await stale()) return
    }
    for (let k = 0; k < N; k++) from[k] = open[k] < 5 ? 1 : 0
    for (let round = 0; round < 5; round++) { if (await stale()) return; for (const s of [1, X, X * Y]) { for (let k = 2 * s; k < N - 2 * s; k++) to[k] = (from[k - 2 * s] + from[k + 2 * s] + 4 * (from[k - s] + from[k + s]) + 6 * from[k]) / 16; [from, to] = [to, from] } }
    gl.bindTexture(gl.TEXTURE_3D, solid); gl.pixelStorei(gl.UNPACK_ALIGNMENT, 4)
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_R, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_3D, k, v)
    gl.texImage3D(gl.TEXTURE_3D, 0, gl.R16F, X, Y, Z, 0, gl.RED, gl.FLOAT, from); body = { low, cell, cells: [X, Y, Z] }; glow = last ? 0 : 1; dirty = true
  }

  function shade(colours) { // how much of the sky the figure hides from every place on the ground: soft, and dark only where it stands
    const N = 128, WAYS = 72, R = 1.5 * wide, y = Float32Array.from({ length: n }, (_, i) => spots[3 * i + 1]).sort()[Math.floor(.004 * n)] || 0, sum = new Float32Array(N * N), hit = new Uint8Array(N * N), near = new Uint8Array(N * N)
    const few = Math.max(1, Math.floor(n / 60000))
    for (let w = 0; w < WAYS; w++) { // directions towards the sky, most of them steep: light from above counts more
      const up = Math.sqrt(1 - (w + .5) / WAYS), a = w * 2.399963, side = Math.sqrt(1 - up * up) / up, dx = Math.cos(a) * side, dz = Math.sin(a) * side; hit.fill(0)
      for (let i = 0; i < n; i += few) {
        if (colours[8 * i + 6] >>> 24 < 100) continue
        const h = Math.max(0, spots[3 * i + 1] - y), u = ((spots[3 * i] - h * dx - middle[0]) / R * .5 + .5) * N | 0, v = ((spots[3 * i + 2] - h * dz - middle[2]) / R * .5 + .5) * N | 0
        if (u > 0 && v > 0 && u < N - 1 && v < N - 1) hit[v * N + u] = 1
      }
      for (let v = 1; v < N - 1; v++) for (let u = 1; u < N - 1; u++) { const k = v * N + u; near[k] = hit[k] | (hit[k - 1] & hit[k + 1]) | (hit[k - N] & hit[k + N]) } // no holes between splats
      for (let k = 0; k < N * N; k++) sum[k] += near[k]
    }
    let from = sum, to = new Float32Array(N * N)
    for (const step of [1, N, 1, N]) { for (let k = 2 * N; k < N * N - 2 * N; k++) to[k] = (from[k - 2 * step] + 4 * from[k - step] + 6 * from[k] + 4 * from[k + step] + from[k + 2 * step]) / 16; [from, to] = [to, from] }
    gl.bindTexture(gl.TEXTURE_2D, dark)
    for (const [k, v] of [[gl.TEXTURE_MIN_FILTER, gl.LINEAR], [gl.TEXTURE_MAG_FILTER, gl.LINEAR], [gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE], [gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE]]) gl.texParameteri(gl.TEXTURE_2D, k, v)
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R8, N, N, 0, gl.RED, gl.UNSIGNED_BYTE, Uint8Array.from(from, v => 255 * Math.min(1, v / WAYS))); floor = [middle[0], y, middle[2], R]
  }

  function begin(from) { yaw = from.yaw; pitch = from.pitch; shift = [0, 0]; far = 1.12 * wide / Math.sin(fov * Math.PI / 360); aim = { yaw, pitch, far }; pace = 0; wait = .6; dirty = true }

  function camera() {
    const [a, b] = [yaw * Math.PI / 180, pitch * Math.PI / 180], [ca, sa, cb, sb] = [Math.cos(a), Math.sin(a), Math.cos(b), Math.sin(b)]
    const right = [ca, 0, -sa], up = [-sa * sb, cb, -ca * sb], back = [sa * cb, sb, ca * cb]
    const at = v => -(v[0] * middle[0] + v[1] * middle[1] + v[2] * middle[2])
    return { back, m: new Float32Array([right[0], up[0], back[0], 0, right[1], up[1], back[1], 0, right[2], up[2], back[2], 0, at(right) + shift[0], at(up) + shift[1], at(back) - far, 1]) }
  }

  function sort(back) { // farthest first; counting sort, a few milliseconds
    if (sorted && back[0] * sorted[0] + back[1] * sorted[1] + back[2] * sorted[2] > .9999) return
    let lo = Infinity, hi = -Infinity
    for (let i = 0; i < n; i++) { const d = depth[i] = back[0] * spots[3 * i] + back[1] * spots[3 * i + 1] + back[2] * spots[3 * i + 2]; if (d < lo) lo = d; if (d > hi) hi = d }
    const steps = 65535, k = steps / (hi - lo || 1), start = new Uint32Array(steps + 2)
    for (let i = 0; i < n; i++) start[((depth[i] - lo) * k | 0) + 1]++
    for (let i = 1; i <= steps + 1; i++) start[i] += start[i - 1]
    for (let i = 0; i < n; i++) line[start[(depth[i] - lo) * k | 0]++] = i
    gl.bindBuffer(gl.ARRAY_BUFFER, order); gl.bufferData(gl.ARRAY_BUFFER, line, gl.DYNAMIC_DRAW); sorted = back
  }

  const pixels = () => { const k = Math.min(devicePixelRatio || 1, 2, 4096 / Math.max(canvas.clientWidth, canvas.clientHeight, 1)); return [canvas.clientWidth, canvas.clientHeight].map(v => Math.max(1, Math.round(v * k))) }

  function draw() {
    if (gl.isContextLost()) return
    const [W, H] = pixels()
    if (canvas.width !== W || canvas.height !== H) { canvas.width = W; canvas.height = H }
    const { m, back } = camera(), focal = .5 * Math.min(W, H) / Math.tan(fov * Math.PI / 360); sort(back)
    gl.viewport(0, 0, W, H); gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT)
    const above = middle[1] - shift[1] * Math.cos(pitch * Math.PI / 180) + far * back[1] - (floor ? floor[1] : 0) // how high the camera is over the ground
    if (floor && shadow && above > 0) {
      gl.useProgram(ground); gl.bindTexture(gl.TEXTURE_2D, dark); gl.uniform1i(under.dark, 0); gl.uniformMatrix4fv(under.view, false, m); gl.uniform2f(under.focal, focal, focal); gl.uniform2f(under.size, W, H); gl.uniform4f(under.where, ...floor); gl.uniform1f(under.much, shadow * Math.min(1, above / (.5 * wide)))
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, 4)
    }
    gl.useProgram(program); gl.bindTexture(gl.TEXTURE_2D, box); gl.uniform1i(spot.data, 0); gl.uniformMatrix4fv(spot.view, false, m); gl.uniform2f(spot.focal, focal, focal); gl.uniform2f(spot.size, W, H); gl.uniform2f(spot.range, .02 * wide, 100 * wide)
    gl.uniform1i(spot.solid, 1); gl.uniform1f(spot.light, body ? light * glow : 0)
    if (body) { // the lights stand around the camera, so they glide over the figure when it turns
      const a = yaw * Math.PI / 180, way = (x, y, z) => { const l = Math.hypot(x, y, z); return [(x * Math.cos(a) + z * Math.sin(a)) / l, y / l, (z * Math.cos(a) - x * Math.sin(a)) / l] }
      gl.activeTexture(gl.TEXTURE1); gl.bindTexture(gl.TEXTURE_3D, solid); gl.activeTexture(gl.TEXTURE0); gl.uniform3f(spot.low, ...body.low); gl.uniform3f(spot.cells, ...body.cells); gl.uniform1f(spot.cell, body.cell)
      gl.uniform3f(spot.key, ...way(-.62, .72, .7)); gl.uniform3f(spot.fill, ...way(.85, .1, .5)); gl.uniform3f(spot.rim, ...way(.5, .5, -.75))
    }
    if (n) gl.drawArraysInstanced(gl.TRIANGLE_STRIP, 0, 4, n)
  }

  function tick(now) {
    if (!alive) return
    const dt = Math.min(.1, (now - last) / 1000); last = now
    if (!seen) return requestAnimationFrame(tick) // scrolled away: rest
    if (body && glow < 1) { glow = Math.min(1, glow + dt / .4); dirty = true }
    if (turning && !fingers.size) { if (wait > 0) wait -= dt; else { pace += (speed - pace) * Math.min(1, dt / .8); yaw += pace * dt; aim.yaw += pace * dt; dirty = true } }
    const k = 1 - Math.exp(-dt / .07), [a, b, c] = [aim.yaw - yaw, aim.pitch - pitch, Math.log(aim.far / far)] // glides to where the hand wants it
    if (Math.abs(a) + Math.abs(b) > .01 || Math.abs(c) > 1e-4) { yaw += a * k; pitch += b * k; far *= Math.exp(c * k); dirty = true }
    const [W, H] = pixels()
    if (dirty || W !== canvas.width || H !== canvas.height) { dirty = false; draw() }
    requestAnimationFrame(tick)
  }

  const fingers = new Map(), changed = () => canvas.dispatchEvent(new CustomEvent("turning", { detail: turning }))
  const turn = on => { turning = on; wait = 0; pace = 0; dirty = true; changed() }, home = () => { if (turning) turn(false); begin(front) }, zoom = by => aim.far = Math.min(12 * wide, Math.max(.6 * wide, aim.far * by))
  const move = (dx, dy) => { const k = 2 * far * Math.tan(fov * Math.PI / 360) / Math.min(canvas.clientWidth, canvas.clientHeight); shift[0] += dx * k; shift[1] -= dy * k; dirty = true }
  const rotate = (dx, dy) => { aim.yaw -= dx * .4; aim.pitch = Math.max(-89, Math.min(89, aim.pitch + dy * .4)) }
  const on = { // drag: turn. two fingers, or shift or the right button: move. wheel or pinch: zoom. arrow keys, + and -: the same without a mouse
    pointerdown(e) { canvas.setPointerCapture(e.pointerId); fingers.set(e.pointerId, [e.clientX, e.clientY]); was = turning; held = true },
    pointermove(e) {
      const old = fingers.get(e.pointerId); if (!old) return
      const dx = e.clientX - old[0], dy = e.clientY - old[1]; if (!dx && !dy) return
      if (turning) turn(false)
      if (fingers.size > 1) {
        const other = [...fingers].find(([id]) => id !== e.pointerId)[1], len = p => Math.hypot(p[0] - other[0], p[1] - other[1]) || 1
        zoom(len(old) / len([e.clientX, e.clientY])); move(dx / 2, dy / 2)
      } else if (e.shiftKey || e.buttons & 2) move(dx, dy)
      else rotate(dx, dy)
      fingers.set(e.pointerId, [e.clientX, e.clientY])
    },
    pointerup(e) { fingers.delete(e.pointerId) }, pointercancel(e) { fingers.delete(e.pointerId); if (was && !turning) turn(true) }, // the finger only scrolled the page
    pointerleave() { held = false }, contextmenu(e) { e.preventDefault() },
    wheel(e) { if (!full && !e.ctrlKey && !held) return; const old = aim.far; if (full || e.ctrlKey || old !== zoom(Math.exp(e.deltaY * (e.ctrlKey ? .01 : .0015)))) e.preventDefault() }, // at the end of the zoom the page scrolls again
    keydown(e) {
      if (e.metaKey || e.ctrlKey || e.altKey) return
      const go = { ArrowLeft: () => rotate(20, 0), ArrowRight: () => rotate(-20, 0), ArrowUp: () => rotate(0, 20), ArrowDown: () => rotate(0, -20), "+": () => zoom(.9), "=": () => zoom(.9), "-": () => zoom(1.1), Home: home }[e.key]
      if (go) { e.preventDefault(); if (turning) turn(false); go() }
    },
    webglcontextlost(e) { e.preventDefault() }, webglcontextrestored() { const at = [yaw, pitch, far, shift]; ready(); load(kept); [yaw, pitch, far, shift] = at; aim = { yaw, pitch, far } },
  }
  for (const [k, f] of Object.entries(on)) canvas.addEventListener(k, f, k === "wheel" ? { passive: false } : undefined)
  const before = ["style", "tabindex", "role", "aria-label"].map(k => [k, canvas.getAttribute(k)]); canvas.style.touchAction = full ? "none" : "pan-y"; canvas.tabIndex = 0
  if (!canvas.hasAttribute("role")) canvas.setAttribute("role", "img")
  if (!canvas.hasAttribute("aria-label")) canvas.setAttribute("aria-label", "3D figure. Arrow keys turn it, plus and minus zoom")
  const eye = typeof IntersectionObserver === "undefined" ? null : new IntersectionObserver(all => { seen = all[all.length - 1].isIntersecting; dirty = true }); if (eye) eye.observe(canvas)
  const [w0, h0] = [canvas.clientWidth, canvas.clientHeight]; canvas.width *= 2; canvas.height *= 3 // a canvas without a size in CSS would grow with its own pixels: hold it
  if (canvas.clientWidth !== w0) canvas.style.width = w0 + "px"
  if (canvas.clientHeight !== h0) canvas.style.height = h0 + "px"

  async function show(what) {
    const me = ++asked
    if (typeof what === "string") { const r = await fetch(what); if (!r.ok) throw new Error(`${what}: ${r.status}`); what = await r.arrayBuffer() }
    if (me === asked && alive) await load(what) // only what was asked for last
  }
  await show(source); requestAnimationFrame(t => { last = t; tick(t) })
  return {
    show, home, turn, draw, zoom, get turning() { return turning }, get count() { return n }, get light() { return light }, set light(v) { light = v; if (v && !body) fill(); dirty = true },
    get shadow() { return shadow }, set shadow(v) { shadow = v; if (v && !floor) shade(new Uint32Array(kept)); dirty = true }, look(y, p = 0) { if (turning) turn(false); aim.yaw = yaw = y; aim.pitch = pitch = p; dirty = true },
    stop() { alive = false; for (const [k, f] of Object.entries(on)) canvas.removeEventListener(k, f); gl.deleteTexture(box); gl.deleteTexture(dark); gl.deleteTexture(solid); gl.deleteBuffer(corners); gl.deleteBuffer(order); gl.deleteProgram(program); gl.deleteProgram(ground); if (eye) eye.disconnect(); for (const [k, v] of before) v === null ? canvas.removeAttribute(k) : canvas.setAttribute(k, v) },
  }
}
if (typeof module !== "undefined") module.exports = { splatView }
