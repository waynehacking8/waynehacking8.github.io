/* The opening of the FDE textbook: a mountain drawn in pencil on the page, with the route of the
   method on it. Scrolling walks the route; each stop is a chapter. Raw WebGL2, no library.
   Terrain, light and route are baked by tools/figs/climb/bake.mjs.

   Without this script (or WebGL2, or with reduced motion) the same markup reads as a title, a
   still of the mountain and a list of chapters; see .climb in extra.css. pb-filter.js decides
   which, and puts .is-live on the root before it calls mount().

   One number drives everything: `p`, the scroll position in stops. 0 is the title, 1 the base
   camp, 2 to 6 the five phases and 7 the whole route. */

const DATA = "/assets/climb/";
const INK = [0.227, 0.173, 0.11];
const RUST = [0.694, 0.29, 0.188];
const FOV = 28 * Math.PI / 180;

/* Camera per stop: the look-at point is `mix` of the way from the walker to `at`; azimuth and
   elevation in degrees, distance in map units (the map is 2 wide, the summit 0.92 high). */
const VIEWS = [
  { az: -4, el: 9, d: 3.3, at: [0.12, 0.40, -0.1], mix: 1, contour: 0.0 },
  { az: -20, el: 14, d: 1.75, at: [0.1, 0.40, -0.1], mix: 0.45, contour: 0.35 },
  { az: -6, el: 20, d: 1.55, at: [0.1, 0.42, -0.1], mix: 0.4, contour: 0.6 },
  { az: 16, el: 22, d: 1.6, at: [0.1, 0.45, -0.1], mix: 0.4, contour: 0.6 },
  { az: -14, el: 20, d: 1.5, at: [0.1, 0.65, -0.15], mix: 0.3, contour: 0.5 },
  { az: -26, el: 16, d: 1.6, at: [0.1, 0.7, -0.18], mix: 0.5, contour: 0.2 },
  { az: 14, el: 24, d: 1.8, at: [-0.02, 0.58, -0.2], mix: 0.35, contour: 0.4 },
  { az: 2, el: 27, d: 3.45, at: [0.1, 0.30, 0.02], mix: 1, contour: 0.7 },
];

const clamp = (v, a = 0, b = 1) => Math.min(b, Math.max(a, v));
const smooth = (a, b, v) => { const t = clamp((v - a) / (b - a)); return t * t * (3 - 2 * t); };
const lerp = (a, b, t) => a + (b - a) * t;
const lerp3 = (a, b, t) => [lerp(a[0], b[0], t), lerp(a[1], b[1], t), lerp(a[2], b[2], t)];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const norm = (a) => { const l = Math.hypot(...a); return [a[0] / l, a[1] / l, a[2] / l]; };

/* view-projection, column major; (sx, sy) shifts the picture on the screen like a view camera */
function camera(eye, at, aspect, sx, sy) {
  const f = norm(sub(at, eye)), s = norm(cross(f, [0, 1, 0])), u = cross(s, f);
  const k = 1 / Math.tan(FOV / 2), n = 0.05, r = 12;
  const v = [s, u, [-f[0], -f[1], -f[2]]].map((a) => [...a, -dot(a, eye)]);
  const w = v[2].map((c) => -c);
  const rows = [
    v[0].map((c, i) => c * k / aspect + sx * w[i]),
    v[1].map((c, i) => c * k + sy * w[i]),
    v[2].map((c, i) => c * (r + n) / (n - r) + (i === 3 ? 2 * r * n / (n - r) : 0)),
    w,
  ];
  const m = new Float32Array(16);
  for (let c = 0; c < 4; c++) for (let q = 0; q < 4; q++) m[c * 4 + q] = rows[q][c];
  return m;
}
function project(m, p) {
  const o = [0, 1, 2, 3].map((r) => m[r] * p[0] + m[4 + r] * p[1] + m[8 + r] * p[2] + m[12 + r]);
  return { x: o[0] / o[3] * 0.5 + 0.5, y: 0.5 - o[1] / o[3] * 0.5, w: o[3] };
}

const TERRAIN_VS = `#version 300 es
precision highp float; precision highp sampler2D;
uniform mat4 u_vp; uniform sampler2D u_height; uniform int u_n;
out vec3 v_p; out vec3 v_nrm;
float H(int x, int y) { return texelFetch(u_height, clamp(ivec2(x, y), ivec2(0), ivec2(u_n - 1)), 0).r; }
void main() {
  int x = gl_VertexID % u_n, y = gl_VertexID / u_n;
  float s = 2.0 / float(u_n - 1);
  v_p = vec3(float(x) * s - 1.0, H(x, y), float(y) * s - 1.0);
  v_nrm = vec3(H(x - 1, y) - H(x + 1, y), 2.0 * s, H(x, y - 1) - H(x, y + 1));
  gl_Position = u_vp * vec4(v_p, 1.0);
}`;
const TERRAIN_FS = `#version 300 es
precision highp float;
uniform sampler2D u_shade; uniform vec3 u_eye, u_ink; uniform float u_contour, u_near, u_far; uniform vec2 u_size; uniform bool u_tall;
in vec3 v_p; in vec3 v_nrm; out vec4 o;
float hash(vec2 p) { p = fract(p * vec2(123.34, 456.21)); p += dot(p, p + 45.32); return fract(p.x * p.y); }
float noise(vec2 p) {
  vec2 i = floor(p), f = fract(p); f = f * f * (3.0 - 2.0 * f);
  return mix(mix(hash(i), hash(i + vec2(1, 0)), f.x), mix(hash(i + vec2(0, 1)), hash(i + vec2(1, 1)), f.x), f.y);
}
void main() {
  vec3 s = texture(u_shade, v_p.xz * 0.5 + 0.5).rgb, n = normalize(v_nrm), v = normalize(u_eye - v_p);
  float light = 0.72 * s.r * mix(0.45, 1.0, s.g) + 0.38 * s.b;
  float tone = 1.0 - smoothstep(0.08, 0.66, light);
  /* the edge of a form gets a line, as a hand would draw it */
  float rim = pow(1.0 - clamp(dot(n, v), 0.0, 1.0), 4.0);
  tone = clamp(tone * 0.86 + rim * 0.35, 0.0, 1.0);
  /* tooth of the paper: grain sits in the mid tones */
  float grain = noise(gl_FragCoord.xy * 0.55) * 0.6 + noise(v_p.xz * 260.0) * 0.4;
  tone *= mix(0.72, 1.18, grain);
  float level = v_p.y * 26.0, w = fwidth(level);
  float line = (1.0 - smoothstep(0.55, 1.35, abs(fract(level - 0.5) - 0.5) / max(w, 1e-4))) * (1.0 - smoothstep(0.35, 0.9, w));
  float a = max(tone * 0.88, line * u_contour * 0.55);
  float edge = min(min(1.0 - abs(v_p.x), 1.0 - v_p.z), 1.0 + v_p.z);
  a *= smoothstep(0.02, 0.42, edge + 0.10 * (noise(v_p.xz * 5.0) - 0.5));
  a *= 1.0 - smoothstep(u_near, u_far, distance(u_eye, v_p)) * (1.0 - 0.35 * smoothstep(0.2, 0.9, v_p.y));
  /* mist in the valleys */
  a *= mix(0.55, 1.0, smoothstep(0.0, 0.22, v_p.y));
  /* the drawing gives way where the text stands: at the left, or below on a phone */
  vec2 at = gl_FragCoord.xy / u_size;
  a *= u_tall ? smoothstep(0.34, 0.50, at.y)
              : 1.0 - 0.9 * (1.0 - smoothstep(0.27, 0.45, at.x)) * smoothstep(0.26, 0.44, at.y);
  a *= mix(0.25, 1.0, smoothstep(0.03, 0.17, at.y));
  o = vec4(u_ink * a, a);
}`;
const TRAIL_VS = `#version 300 es
precision highp float;
layout(location = 0) in vec3 a_p; layout(location = 1) in vec3 a_q; layout(location = 2) in vec2 a_s;
uniform mat4 u_vp; uniform vec2 u_px; uniform float u_w;
out float v_t; out float v_e;
void main() {
  vec4 a = u_vp * vec4(a_p, 1.0), b = u_vp * vec4(a_q, 1.0);
  vec2 d = (b.xy / b.w - a.xy / a.w) * u_px; d = length(d) > 1e-5 ? normalize(d) : vec2(1, 0);
  a.xy += vec2(-d.y, d.x) * a_s.x * (u_w + 1.0) / u_px * a.w;
  v_t = a_s.y; v_e = a_s.x; gl_Position = a;
}`;
const TRAIL_FS = `#version 300 es
precision highp float;
uniform float u_f, u_w, u_alpha, u_ahead, u_floor; uniform vec3 u_rust, u_ink; in float v_t; in float v_e; out vec4 o;
void main() {
  float aa = 1.0 - smoothstep(u_w - 0.5, u_w + 0.5, abs(v_e) * (u_w + 1.0));
  bool done = v_t <= u_f;
  float dash = smoothstep(0.42, 0.5, abs(fract(v_t * 95.0) - 0.5) * 2.0 * 0.75 + 0.1);
  float a = aa * u_alpha * (done ? 1.0 : dash * u_ahead) * smoothstep(u_floor, u_floor + 40.0, gl_FragCoord.y + 1.0);
  o = vec4((done ? u_rust : u_ink) * a, a);
}`;

function program(gl, vs, fs) {
  const p = gl.createProgram();
  [[gl.VERTEX_SHADER, vs], [gl.FRAGMENT_SHADER, fs]].forEach(([type, src]) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s); gl.attachShader(p, s);
  });
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
    throw new Error(gl.getAttachedShaders(p).map((s) => gl.getShaderInfoLog(s)).join("\n") + gl.getProgramInfoLog(p));
  }
  const u = {};
  for (let i = 0; i < gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i++) {
    const name = gl.getActiveUniform(p, i).name;
    u[name] = gl.getUniformLocation(p, name);
  }
  return { p, u };
}

/* height.bin: gzip, zigzag deltas to the left neighbour (first column: the row above), all low
   bytes and then all high bytes */
async function loadHeight(route) {
  const res = await fetch(DATA + "height.bin");
  const raw = new Uint8Array(await new Response(res.body.pipeThrough(new DecompressionStream("gzip"))).arrayBuffer());
  const n = route.mesh, q = new Int32Array(n * n), h = new Float32Array(n * n);
  for (let i = 0; i < n * n; i++) {
    const z = raw[i] | (raw[n * n + i] << 8), d = (z >> 1) ^ -(z & 1);
    q[i] = d + (i % n ? q[i - 1] : i ? q[i - n] : 0);
    h[i] = q[i] / 16383 * (route.hi - route.lo) + route.lo;
  }
  return h;
}

export async function mount(root) {
  const canvas = root.querySelector("canvas");
  const gl = canvas.getContext("webgl2", { alpha: true, antialias: true, premultipliedAlpha: true });
  if (!gl) throw new Error("the climb needs WebGL2");

  const image = new Image();
  image.src = DATA + "shade.webp";
  const route = await (await fetch(DATA + "route.json")).json();
  const [height] = await Promise.all([loadHeight(route), image.decode()]);
  if (!root.isConnected) return;

  const N = route.mesh;
  const H = (x, z) => {
    const u = clamp((x + 1) / 2 * (N - 1), 0, N - 1.001), v = clamp((z + 1) / 2 * (N - 1), 0, N - 1.001);
    const i = u | 0, j = v | 0, a = u - i, b = v - j, k = j * N + i;
    return lerp(lerp(height[k], height[k + 1], a), lerp(height[k + N], height[k + N + 1], a), b);
  };
  const T = route.trail.length / 2;
  const trail = Array.from({ length: T }, (_, i) => {
    const x = route.trail[i * 2], z = route.trail[i * 2 + 1];
    return [x, H(x, z) + 0.004, z];
  });
  const along = (f) => {
    const g = clamp(f) * (T - 1), i = Math.min(T - 2, g | 0);
    return lerp3(trail[i], trail[i + 1], g - i);
  };

  /* ---------- GL state ---------- */
  const terrain = program(gl, TERRAIN_VS, TERRAIN_FS), ribbon = program(gl, TRAIL_VS, TRAIL_FS);
  const texture = (unit, wrapUp) => {
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
    wrapUp();
  };
  texture(0, () => {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.R32F, N, N, 0, gl.RED, gl.FLOAT, height);
  });
  texture(1, () => {
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR_MIPMAP_LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, image);
    gl.generateMipmap(gl.TEXTURE_2D);
    const ext = gl.getExtension("EXT_texture_filter_anisotropic");
    if (ext) gl.texParameterf(gl.TEXTURE_2D, ext.TEXTURE_MAX_ANISOTROPY_EXT, 8);
  });
  const index = new Uint32Array((N - 1) * (N - 1) * 6);
  for (let j = 0, k = 0; j < N - 1; j++) for (let i = 0; i < N - 1; i++) {
    const a = j * N + i;
    index.set([a, a + N, a + 1, a + 1, a + N, a + N + 1], k); k += 6;
  }
  const land = gl.createVertexArray();
  gl.bindVertexArray(land);
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, index, gl.STATIC_DRAW);

  const strip = new Float32Array(T * 2 * 8);
  trail.forEach((p, i) => {
    const q = i < T - 1 ? trail[i + 1] : lerp3(trail[i - 1], p, 2);
    [-1, 1].forEach((side, k) => strip.set([...p, ...q, side, i / (T - 1)], (i * 2 + k) * 8));
  });
  const path = gl.createVertexArray();
  gl.bindVertexArray(path);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, strip, gl.STATIC_DRAW);
  [[0, 3, 0], [1, 3, 12], [2, 2, 24]].forEach(([loc, size, at]) => {
    gl.enableVertexAttribArray(loc); gl.vertexAttribPointer(loc, size, gl.FLOAT, false, 32, at);
  });

  /* ---------- page parts ---------- */
  const head = root.querySelector(".climb__head");
  const lines = [...root.querySelectorAll(".climb__lines > li")];
  const LAST = VIEWS.length - 1;
  const words = lines.map((li) => {
    const text = li.querySelector(".climb__say");
    const list = text.textContent.trim().split(/\s+/);
    text.replaceChildren(...list.flatMap((w, i) => {
      const s = document.createElement("span");
      s.textContent = w;
      return i ? [" ", s] : [s];
    }));
    return [...text.children];
  });
  const marks = root.querySelector(".climb__marks");
  const flags = route.stops.map((f, i) => {
    const el = marks.children[i];
    return { el, f, p: along(f) };
  });
  const walker = root.querySelector(".climb__walker");
  const body = walker.querySelector("[data-body]"), arms = walker.querySelectorAll("[data-arm]"), poles = walker.querySelectorAll("[data-pole]");
  const legs = [...walker.querySelectorAll("[data-leg]")].map((leg) => ["hip", "knee", "ankle"].map((j) => leg.querySelector(`[data-${j}]`)));
  const steps = [...root.querySelectorAll(".climb__steps button")];
  const play = root.querySelector("[data-play]");

  /* ---------- scroll ---------- */
  const stage = root.querySelector(".climb__stage");
  const range = () => root.offsetHeight - stage.offsetHeight;
  const top = () => root.getBoundingClientRect().top + scrollY;
  const goal = () => clamp((scrollY - top()) / range()) * LAST;
  const go = (p, behavior = "smooth") => scrollTo({ top: top() + p / LAST * range(), behavior });

  let p = goal(), frame = 0, playing = 0, visible = true, size = "";
  const stopPlay = () => { playing = 0; root.classList.remove("is-playing"); play.lastChild.textContent = "Auto-play"; };
  const quit = new AbortController(), on = { passive: true, signal: quit.signal };

  /* where the route stands at scroll position p: the walker rests while a line is read */
  const reach = (v) => {
    if (v <= 1) return 0;
    const i = Math.min(LAST - 2, Math.floor(v) - 1);
    if (v >= LAST - 1) return 1;
    return lerp(route.stops[i], route.stops[i + 1], smooth(0.22, 0.88, v - 1 - i));
  };

  const pose = (k, walkerAt) => {
    const c = VIEWS[k], at = lerp3(walkerAt, c.at, c.mix);
    const az = c.az * Math.PI / 180, el = c.el * Math.PI / 180;
    return { at, az, el, d: c.d, contour: c.contour };
  };

  /* One stride is one turn of `turn`; `stride` runs from 0 (standing) to 1 (walking). Joint angles
     follow a normal gait, and the hip rises and falls so that the lower boot is always on the ground. */
  const bump = (x, w) => { x -= Math.round(x); return Math.exp(-x * x / (2 * w * w)); };
  const rad = Math.PI / 180, GROUND = 119;
  function walk(turn, stride) {
    let drop = 0;
    legs.forEach((joints, i) => {
      const t = turn + i / 2;
      const hip = (i ? 4 : -4) * (1 - stride) + stride * (11 + 23 * Math.cos(2 * Math.PI * t));
      const knee = 3 + stride * (50 * bump(t - 0.74, 0.1) + 12 * bump(t - 0.13, 0.08));
      const sole = stride * (34 * bump(t - 0.6, 0.08) + 14 * bump(t - 0.76, 0.08) - 12 * bump(t, 0.05));
      const shin = knee - hip, angles = [-hip, knee, sole - shin];
      joints.forEach((el, k) => el.setAttribute("transform", `rotate(${angles[k].toFixed(1)})`));
      const ankle = 25 * Math.cos(hip * rad) + 21 * Math.cos(shin * rad);
      [-5, 10].forEach((x) => { drop = Math.max(drop, ankle + x * Math.sin(sole * rad) + 9 * Math.cos(sole * rad)); });
    });
    body.setAttribute("transform", `translate(24 ${(GROUND - drop).toFixed(2)})`);
    arms.forEach((arm, i) => {
      const swing = -8 + stride * 17 * Math.cos(2 * Math.PI * (turn + i / 2)), a = (swing + 9) * rad;
      arm.setAttribute("transform", `rotate(${swing.toFixed(1)})`);
      const hand = drop + 37 - 17.6 * Math.sin(a) - 11 * Math.cos(a);
      poles[i].setAttribute("transform", `rotate(${(Math.acos(clamp(hand / 84)) / rad - swing - 9).toFixed(1)})`);
    });
  }

  function draw(now) {
    frame = 0;
    if (!root.isConnected) { quit.abort(); gl.getExtension("WEBGL_lose_context")?.loseContext(); return; }
    if (playing) {
      const dt = Math.min(50, now - playing); playing = now;
      const next = goal() + dt / 3400;
      if (next >= LAST) { go(LAST, "instant"); stopPlay(); } else go(next, "instant");
    }
    const target = goal();
    p = Math.abs(target - p) < 0.0004 ? target : p + (target - p) * 0.14;

    const W = stage.clientWidth, Hh = stage.clientHeight, dpr = Math.min(devicePixelRatio || 1, 2);
    const key = W + "x" + Hh + "x" + dpr;
    if (key !== size) { size = key; canvas.width = W * dpr; canvas.height = Hh * dpr; }
    const aspect = W / Hh, narrow = W < 760;

    const f = reach(p), me = along(f);
    const k = Math.min(LAST - 1, Math.floor(p)), t = smooth(0.1, 0.95, p - k);
    const a = pose(k, me), b = pose(k + 1, me);
    const at = lerp3(a.at, b.at, t), az = lerp(a.az, b.az, t), el = lerp(a.el, b.el, t);
    const whole = smooth(LAST - 1, LAST, p);
    const far = narrow ? 1.5 + 0.75 * whole : 1;
    const d = Math.exp(lerp(Math.log(a.d), Math.log(b.d), t)) * far;
    const eye = [at[0] + d * Math.sin(az) * Math.cos(el), at[1] + d * Math.sin(el), at[2] + d * Math.cos(az) * Math.cos(el)];
    eye[1] = Math.max(eye[1], H(eye[0], eye[2]) + 0.1);
    /* the picture stands right of the text, or above it on a phone; a short window lifts it so that the trail clears the buttons */
    const vp = camera(eye, at, aspect, narrow ? 0 : 0.34 - 0.12 * whole, narrow ? 0.26 : (1 - whole) * Math.max(0, 168 / Hh - 0.12) - 0.02);

    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true); gl.disable(gl.BLEND);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1.5, 4);
    gl.useProgram(terrain.p);
    gl.uniformMatrix4fv(terrain.u.u_vp, false, vp);
    gl.uniform1i(terrain.u.u_height, 0); gl.uniform1i(terrain.u.u_shade, 1); gl.uniform1i(terrain.u.u_n, N);
    gl.uniform3fv(terrain.u.u_eye, eye); gl.uniform3fv(terrain.u.u_ink, INK);
    gl.uniform1f(terrain.u.u_contour, lerp(a.contour, b.contour, t));
    gl.uniform1f(terrain.u.u_near, d * 0.95); gl.uniform1f(terrain.u.u_far, d + 1.25);
    gl.uniform2f(terrain.u.u_size, canvas.width, canvas.height); gl.uniform1i(terrain.u.u_tall, narrow);
    gl.bindVertexArray(land);
    gl.drawElements(gl.TRIANGLES, index.length, gl.UNSIGNED_INT, 0);
    gl.disable(gl.POLYGON_OFFSET_FILL);

    const shown = smooth(0.35, 0.9, p);
    gl.enable(gl.BLEND); gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA); gl.depthMask(false);
    gl.useProgram(ribbon.p);
    gl.uniformMatrix4fv(ribbon.u.u_vp, false, vp);
    gl.uniform2f(ribbon.u.u_px, W * dpr / 2, Hh * dpr / 2);
    gl.uniform1f(ribbon.u.u_w, 1.35 * dpr); gl.uniform1f(ribbon.u.u_f, p < 1 ? -1 : f);
    gl.uniform1f(ribbon.u.u_ahead, 0.5); gl.uniform1f(ribbon.u.u_floor, narrow ? canvas.height * 0.4 : -40);
    gl.uniform3fv(ribbon.u.u_rust, RUST); gl.uniform3fv(ribbon.u.u_ink, INK);
    gl.bindVertexArray(path);
    [[gl.GREATER, 0.16], [gl.LEQUAL, 1]].forEach(([test, alpha]) => {
      gl.depthFunc(test); gl.uniform1f(ribbon.u.u_alpha, alpha * shown);
      gl.drawArrays(gl.TRIANGLE_STRIP, 0, T * 2);
    });

    /* ---------- HTML on top ---------- */
    const seen = (q) => {
      for (let i = 1; i < 48; i++) {
        const g = lerp3(q, eye, i / 48);
        if (i > 1 && H(g[0], g[2]) > g[1] + 0.012) return 0;
      }
      return 1;
    };
    const unit = Hh / (2 * Math.tan(FOV / 2));
    flags.forEach((flag, i) => {
      const s = project(vp, flag.p), reached = smooth(i + 0.55, i + 0.95, p);
      flag.el.style.transform = `translate(${(s.x * W).toFixed(1)}px, ${(s.y * Hh).toFixed(1)}px)`;
      flag.el.style.opacity = (reached * (narrow && s.y > 0.58 ? 0 : seen([flag.p[0], flag.p[1] + 0.03, flag.p[2]]) ? 1 : 0.25)).toFixed(3);
      flag.el.style.setProperty("--grow", reached.toFixed(3));
      flag.el.classList.toggle("is-named", whole > 0.5);
      flag.el.inert = whole < 0.5;
    });
    const s = project(vp, me), ahead = project(vp, along(Math.min(1, f + 0.006)));
    const tall = clamp(0.056 * unit / s.w, 18, 96), leg = (p - 1) % 1;
    marks.style.setProperty("--tall", `${(tall * 1.42).toFixed(1)}px`);  /* the pennant flies above his head */
    walker.style.transform = `translate(${(s.x * W).toFixed(1)}px, ${(s.y * Hh).toFixed(1)}px) translate(-50%, -98%) scale(${(tall / 122 * (ahead.x < s.x - 1e-4 ? -1 : 1)).toFixed(3)}, ${(tall / 122).toFixed(3)})`;
    walker.style.opacity = shown.toFixed(3);
    walk(f * T * 0.16, p <= 1 || p >= LAST - 1 ? 0 : smooth(0.22, 0.32, leg) * (1 - smooth(0.78, 0.88, leg)));

    const gone = smooth(0.12, 0.5, p);
    head.style.opacity = 1 - gone; head.style.transform = `translateY(${-24 * gone}px)`; head.inert = gone > 0.9;
    lines.forEach((li, i) => {
      const c = i + 1, out = c === LAST ? 0 : smooth(c + 0.3, c + 0.52, p);
      const live = p > c - 0.5 && out < 1;
      li.classList.toggle("is-on", live);
      if (!live) return;
      li.style.opacity = 1 - out;
      const read = (p - (c - 0.48)) / 0.42 * (words[i].length + 5);
      words[i].forEach((w, j) => { w.style.opacity = clamp((read - j) / 5, 0, 1).toFixed(2); });
      li.style.setProperty("--more", smooth(c - 0.2, c - 0.02, p).toFixed(3));
    });
    steps.forEach((el, i) => el.style.setProperty("--fill", clamp(p - i).toFixed(3)));
    root.classList.toggle("is-started", p > 0.25);
    root.classList.add("is-drawn");

    if (playing || p !== target) queue();
  }
  const queue = () => { if (!frame && visible) frame = requestAnimationFrame(draw); };

  addEventListener("scroll", queue, on);
  addEventListener("resize", queue, on);
  // Enter or Space on the button is its own click, which pauses; stopping here as well would start it again.
  const onButton = (e) => e.type === "keydown" && e.target === play && (e.key === "Enter" || e.key === " ");
  ["wheel", "touchstart", "keydown"].forEach((t) => addEventListener(t, (e) => { if (playing && !onButton(e)) stopPlay(); }, on));
  new IntersectionObserver(([e]) => { visible = e.isIntersecting; if (visible) queue(); else if (playing) stopPlay(); }).observe(stage);
  play.addEventListener("click", () => {
    if (playing) { stopPlay(); return; }
    if (goal() >= LAST - 0.01) go(0, "instant");
    playing = performance.now(); root.classList.add("is-playing"); play.lastChild.textContent = "Pause"; queue();
  }, on);
  root.querySelector("[data-skip]").addEventListener("click", () => {
    stopPlay(); scrollTo({ top: top() + root.offsetHeight, behavior: "instant" });
  }, on);
  steps.forEach((el, i) => el.addEventListener("click", () => { stopPlay(); go(i + 1); }, on));
  lines.forEach((li, i) => li.addEventListener("focusin", () => { if (Math.abs(p - i - 1) > 0.4) go(i + 1, "instant"); }, on));
  queue();
}
