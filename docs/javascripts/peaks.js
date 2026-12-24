/* The pencil drawings of Yushan turn: the real ground (yushan-terrain.webp and yushan-slope.webp, tools/figs/yushan/terrain.py) drawn
   in WebGL the way tools/figs/yushan/render.py and draw.py made the pictures. It sways by itself and a
   sideways drag turns it all the way round. The <img> stays underneath for readers without WebGL 2. */
const SWAY = 7, PERIOD = 14000, CALM = 20000;  // degrees to each side; ms there and back, and with reduced motion
const FRAME = 16;                // ms between frames; a 120 Hz screen gets every second one
const SIZES = [1, 0.75, 0.5];    // how fine it is drawn; a device that cannot keep up gets the next one
const TURN = 130;                // degrees for a drag as wide as the window, 0.22 a pixel at least
const KEY = 8;                   // degrees between two sets of pencil strokes
// Where the viewer stands: compass degrees and height in metres. The file name of the drawing says the side.
const SIDES = { west: [270, 3500], southwest: [225, 3500], northeast: [45, 3500], northwest: [315, 3500], north: [0, 3350] };
// The part of the 2000 x 1080 frame each cut shows, by its height in pixels: x, y, width, height (tools/figs/yushan/export.py).
const CUTS = { 1080: [0, 0, 1, 1], 900: [0, 150 / 1080, 1, 900 / 1080], 744: [0.35, 150 / 1080, 0.55, 930 / 1080] };
const GRID = 721, PIECE = 60, PIECES = (GRID - 1) / PIECE, CELL = 16.8 / (GRID - 1);  // km
const SUMMIT = 3927.3, LOWEST = 963.5, TALLER = 1.35;  // metres; the drawings stretch the height

const HEAD = `#version 300 es
precision highp float; precision highp int; precision highp sampler2D;
const float CELL = ${CELL}, HALF = ${(GRID - 1) / 2}.;
`;
const HEIGHT = `uniform sampler2D ground;
float height(ivec2 p) {
  vec2 c = texelFetch(ground, clamp(p, ivec2(0), ivec2(${GRID - 1})), 0).rg * 255.;
  return ((c.r * 256. + c.g) * .5 + ${(LOWEST - SUMMIT).toFixed(2)}) * ${TALLER / 1000};
}
`;
const FULL = `${HEAD}void main() { gl_Position = vec4(vec2(gl_VertexID & 1, gl_VertexID >> 1) * 4. - 1., 0., 1.); }`;

// Once: how much sky each point sees.
const SKY = `${HEAD}${HEIGHT}out vec4 o;
void main() {
  ivec2 p = ivec2(gl_FragCoord.xy); float h = height(p), sky = 0.;
  for (int i = 0; i < 12; i++) {
    float a = float(i) * .5236, top = 0.;
    for (float r = 1.5; r < 50.; r *= 1.45) top = max(top, (height(p + ivec2(round(vec2(cos(a), sin(a)) * r))) - h) / (r * CELL));
    sky += 1. / (1. + top * top);
  }
  o = vec4(sky / 12.);
}`;
// Once: pencil strokes (red) and paper grain (green) from white noise; both tile.
const PENCIL = `${HEAD}uniform sampler2D noise; out vec4 o;
void main() {
  vec2 p = gl_FragCoord.xy, along = vec2(.6157, .788); float k = 0., kk = 0., g = 0., gg = 0.;
  for (int i = -24; i <= 24; i++) for (int j = -2; j <= 2; j++) {
    float w = exp(-float(i * i) / 162. - float(j * j) / 1.);
    k += w * (texture(noise, (p + along * float(i) + vec2(along.y, -along.x) * float(j)) / 512.).r - .5); kk += w * w;
  }
  for (int i = -2; i <= 2; i++) for (int j = -2; j <= 2; j++) {
    float w = exp(-float(i * i + j * j) / 1.); g += w * (texelFetch(noise, ivec2(p + vec2(i, j)) & 511, 0).g - .5); gg += w * w;
  }
  o = vec4(k / sqrt(kk) * .7 + .5, g / sqrt(gg) * .7 + .5, 0., 1.);
}`;
// For each direction of the light: which ground lies in shadow.
const SHADOW = `${HEAD}${HEIGHT}uniform vec2 sun; out vec4 o;
void main() {
  vec2 p = gl_FragCoord.xy / 512. * ${GRID}. - .5; float h = height(ivec2(round(p))), light = 1.;
  for (float t = .05; t < 4.; t = t * 1.07 + .012) light = min(light, (h + t * .62 - height(ivec2(round(p + sun * t / CELL)))) / t / .035 + .5);
  o = vec4(clamp(light, 0., 1.));
}`;
const GROUND = `${HEAD}${HEIGHT}uniform mat4 view, before, after; uniform vec3 eye; uniform ivec2 piece;
out vec2 at; out vec3 a, b; out float away;
void main() {
  ivec2 p = piece + ivec2(gl_VertexID % ${PIECE + 1}, gl_VertexID / ${PIECE + 1}); vec2 q = (vec2(p) - HALF) * CELL;
  vec4 w = vec4(q.x, -q.y, height(p), 1.); at = (vec2(p) + .5) / ${GRID}.;
  gl_Position = view * w; a = (before * w).xyw; b = (after * w).xyw; away = distance(w.xyz, eye) / 24.;
}`;
// red: light, green: stroke, blue and alpha: distance. The strokes are drawn for a view every KEY degrees and stick to the
// rock between two of them, so they neither swim over it nor stretch.
const LIGHT = `${HEAD}uniform sampler2D slope, sky, shadow, pencil; uniform vec3 sun; uniform float mix_;
in vec2 at; in vec3 a, b; in float away; out vec4 o;
float stroke(vec3 p) { return texture(pencil, p.xy / p.z * vec2(1000., 540.) / 512.).r - .5; }
void main() {
  vec2 s = vec2(texture(slope, vec2(at.x, at.y / 2.)).r, texture(slope, vec2(at.x, at.y / 2. + .5)).r) * 5. - 2.5;
  vec3 n = normalize(vec3(-s.x, s.y, 1.));  // the map runs south, the ground north
  float l = .87 * max(0., dot(n, sun)) * texture(shadow, at).r + .3 * (.4 + .6 * texture(sky, at).r);
  float k = (stroke(a) * (1. - mix_) + stroke(b) * mix_) / length(vec2(mix_, 1. - mix_)), d = min(away, .999) * 255.;
  o = vec4(pow(min(l, 1.), 1. / 2.2), k + .5, floor(d) / 255., fract(d));
}`;
// draw.py: tone, creases, haze, outlines, and the paper that shows on the left and below.
const DRAW = `${HEAD}uniform sampler2D scene, pencil; uniform vec4 cut; uniform vec2 size; uniform bool night, cloud; out vec4 o;
float far(vec4 c) { return c.b + c.a / 255.; }
vec4 look(vec2 uv) { return texelFetch(scene, ivec2(clamp(uv, vec2(0.), vec2(.9999)) * vec2(textureSize(scene, 0))), 0); }
float sm(float v, float p, float q) { return smoothstep(p, q, v); }
void main() {
  vec2 uv = gl_FragCoord.xy / size, f = cut.xy + vec2(uv.x, 1. - uv.y) * cut.zw, px = 1. / vec2(2000., 1080.) / cut.zw;
  vec4 c = vec4(0.); float solid = 0., deep = 0., low = 9., high = 0., line = 0.;
  for (int i = 0; i < 4; i++) {
    vec4 t = look(uv + (vec2(i & 1, i >> 1) - .5) * .5 / size); float d = far(t);
    if (d < .99) { c += t; solid += 1.; deep += d; }
  }
  for (int i = -2; i <= 2; i++) {  // the outline of a ridge, a pixel and a half wide
    for (int j = -2; j <= 2; j++) {
      float d = far(look(uv + vec2(i, j) * .6 * px)); d = d > .99 ? 1.2 : d; low = min(low, d); high = max(high, d);
    }
  }
  vec3 paper = night ? vec3(42., 30., 18.) : vec3(250., 241., 220.), lead = night ? vec3(226., 208., 172.) : vec3(48., 37., 27.);
  float ink = 0.;
  if (solid > 0.) {
    c /= solid; deep /= solid; float blur = 0., n = 0.;
    for (int i = 0; i < 20; i++) {
      float r = sqrt((float(i) + .5) / 20.) * 11., w = exp(-r * r / 50.); vec4 t = look(uv + vec2(cos(float(i) * 2.4), sin(float(i) * 2.4)) * r * px);
      if (far(t) < .99) { blur += t.r * w; n += w; }
    }
    float k = (c.g - .5) / .2, grain = (texture(pencil, f * vec2(2000., 1080.) / 512.).g - .5) / .2;
    float tone = pow(clamp((1. - c.r) / .49, 0., 1.), 1.1), crease = clamp((blur / max(n, .001) - c.r) / .49, 0., 1.);
    tone = clamp(tone * .88 + crease * .9, 0., 1.);
    float haze = pow(clamp((deep - .14) / .52, 0., 1.), 1.2);
    ink = (night ? pow(1. - tone, 1.7) * .8 : tone) * (1. + .11 * grain + .2 * k) + .03 * clamp(k, 0., 2.);
    ink *= .86 * (1. - .82 * haze);
    ink = clamp(max(ink, clamp((high - low - .008) / .04, 0., 1.) * .6 * (1. - .75 * haze)), 0., .92) * solid / 4.;
  }
  vec2 e = f + .02 * vec2(sin(f.y * 17. + 1.) + sin(f.x * 11. + f.y * 7.), sin(f.x * 19.) + sin(f.x * 8. - f.y * 13. + 2.));
  ink *= sm(e.x - .25 * (e.y - .5), .37, .66) * (1. - sm(e.y, .70, .97)) * (1. - .7 * sm(e.x, .88, 1.03));
  if (cloud) ink *= 1. - sm(f.y + .05 * sin(f.x * 9.) + .025 * sin(f.x * 23. + 1.), .36, .62);
  o = vec4(mix(paper, lead, ink) / 255., 1.);
}`;

const rad = (degrees) => degrees * Math.PI / 180;
const unit = (v) => { const l = Math.hypot(...v); return v.map((x) => x / l); };
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

// The camera of render.py: 7.5 km from the summit, 64 mm lens, the summit right of the middle. Column-major matrix and eye.
function camera(azimuth, height, [x, y, w, h]) {
  const a = rad(azimuth), eye = [7.5 * Math.sin(a), 7.5 * Math.cos(a), (height - SUMMIT) * TALLER / 1000];
  const back = unit([eye[0], eye[1], eye[2] + 0.42 * TALLER]), right = unit([-back[1], back[0], 0]);
  const up = [-back[2] * right[1], back[2] * right[0], back[0] * right[1] - back[1] * right[0]];
  const lens = 2 * 64 / 36, near = 0.2, far = 20;
  const row = (axis, k, mid) => [0, 1, 2].map((i) => axis[i] * k - back[i] * mid).concat(-dot(axis, eye) * k + dot(back, eye) * mid);
  // the cut: frame coordinates 0 to 1, y down, into -1 to 1
  const X = row(right, lens / w, (0.4 + 1 - 2 * x - w) / w), Y = row(up, lens / 0.54 / h, (2 * y + h - 1) / h);
  const Z = [0, 1, 2].map((i) => -back[i] * (far + near) / (far - near)).concat(dot(back, eye) * (far + near) / (far - near) - 2 * far * near / (far - near));
  const W = back.map((v) => -v).concat(dot(back, eye));
  return { matrix: [0, 1, 2, 3].flatMap((i) => [X[i], Y[i], Z[i], W[i]]), eye, rows: [X, W] };
}

function painter(canvas, terrain, slopes, { height, cut, night, cloud }) {
  const gl = canvas.getContext("webgl2", { alpha: false, antialias: false, depth: false });
  if (!gl) return null;
  const compile = (vertex, fragment) => {
    const program = gl.createProgram();
    const shaders = [[gl.VERTEX_SHADER, vertex], [gl.FRAGMENT_SHADER, fragment]].map(([type, source]) => {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, source); gl.compileShader(shader); gl.attachShader(program, shader);
      return shader;
    });
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS) && !gl.isContextLost()) {
      throw new Error("peaks.js: " + (shaders.map((s) => gl.getShaderInfoLog(s)).join("") || gl.getProgramInfoLog(program)));
    }
    const places = {};
    return { program, at: (name) => places[name] ??= gl.getUniformLocation(program, name) };
  };
  const texture = (w, h, filter, wrap, source, type = [gl.RGBA8, gl.RGBA, gl.UNSIGNED_BYTE]) => {
    const t = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, t);
    if (source instanceof HTMLImageElement) gl.texImage2D(gl.TEXTURE_2D, 0, ...type, source);
    else gl.texImage2D(gl.TEXTURE_2D, 0, type[0], w, h, 0, type[1], type[2], source);
    for (const [name, value] of [["MIN_FILTER", filter], ["MAG_FILTER", filter], ["WRAP_S", wrap], ["WRAP_T", wrap]]) gl.texParameteri(gl.TEXTURE_2D, gl["TEXTURE_" + name], value);
    return t;
  };
  const target = (t) => {
    const f = gl.createFramebuffer();
    gl.bindFramebuffer(gl.FRAMEBUFFER, f);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, t, 0);
    return f;
  };
  const use = (pass, into, w, h, textures) => {
    gl.useProgram(pass.program); gl.bindFramebuffer(gl.FRAMEBUFFER, into); gl.viewport(0, 0, w, h);
    Object.entries(textures).forEach(([name, t], unit) => { gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, t); gl.uniform1i(pass.at(name), unit); });
  };
  const fill = () => gl.drawArrays(gl.TRIANGLES, 0, 3);

  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  gl.bindVertexArray(gl.createVertexArray());
  const { CLAMP_TO_EDGE: edge, REPEAT: tile, NEAREST: sharp, LINEAR: soft } = gl;
  const ground = texture(0, 0, sharp, edge, terrain), slope = texture(0, 0, soft, edge, slopes), grey = [gl.R8, gl.RED, gl.UNSIGNED_BYTE];
  const sky = texture(GRID, GRID, soft, edge, null, grey);
  const noise = texture(512, 512, soft, tile, Uint8Array.from({ length: 512 * 512 * 4 }, () => Math.random() * 256));
  const pencil = texture(512, 512, soft, tile, null), shadow = texture(512, 512, soft, edge, null, grey);
  const dark = target(shadow), full = [canvas.width, canvas.height];
  let scene, rock, depth, wide, tall;
  use(compile(FULL, SKY), target(sky), GRID, GRID, { ground }); fill();
  use(compile(FULL, PENCIL), target(pencil), 512, 512, { noise }); fill();
  const shade = compile(FULL, SHADOW), light = compile(GROUND, LIGHT), draw = compile(FULL, DRAW);

  const corners = [];
  for (let y = 0; y < PIECE; y++) for (let x = 0; x < PIECE; x++) {
    const i = y * (PIECE + 1) + x;
    corners.push(i, i + PIECE + 1, i + 1, i + 1, i + PIECE + 1, i + PIECE + 2);
  }
  gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, new Uint16Array(corners), gl.STATIC_DRAW);
  // A piece of ground is in view unless all its corners lie behind the viewer or beyond one side.
  const inView = ([X, W], x, y) => {
    const ends = [[x, y], [x + PIECE, y], [x, y + PIECE], [x + PIECE, y + PIECE]].map(([i, j]) => [(i - GRID / 2) * CELL, (GRID / 2 - j) * CELL]);
    const on = (row) => ends.map(([i, j]) => row[0] * i + row[1] * j + row[3]);
    const sx = on(X), w = on(W).map((v) => v + 0.6);  // the slack covers the height, which this leaves out
    return w.some((v) => v > 0.2) && w.some((v, i) => sx[i] < v) && w.some((v, i) => sx[i] > -v);
  };
  return {
    size(scale) {
      gl.deleteTexture(scene); gl.deleteFramebuffer(rock); gl.deleteRenderbuffer(depth);
      [canvas.width, canvas.height] = full.map((n) => Math.round(n * scale));
      wide = Math.round(canvas.width * 1.5); tall = Math.round(canvas.height * 1.5);
      scene = texture(wide, tall, sharp, edge, null); rock = target(scene); depth = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, depth); gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, wide, tall);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, depth);
    },
    draw(azimuth) {
      const toSun = rad(azimuth + 78), key = Math.floor(azimuth / KEY) * KEY, part = (azimuth - key) / KEY;
      const now = camera(azimuth, height, cut), whole = CUTS[1080];
      use(shade, dark, 512, 512, { ground }); gl.uniform2f(shade.at("sun"), Math.sin(toSun), -Math.cos(toSun)); fill();
      use(light, rock, wide, tall, { ground, slope, sky, shadow, pencil });
      gl.enable(gl.DEPTH_TEST); gl.clearColor(1, 0.5, 1, 1); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      gl.uniformMatrix4fv(light.at("view"), false, now.matrix);
      gl.uniformMatrix4fv(light.at("before"), false, camera(key, height, whole).matrix);
      gl.uniformMatrix4fv(light.at("after"), false, camera(key + KEY, height, whole).matrix);
      gl.uniform3fv(light.at("eye"), now.eye); gl.uniform1f(light.at("mix_"), part * part * (3 - 2 * part));
      gl.uniform3fv(light.at("sun"), unit([Math.sin(toSun), Math.cos(toSun), 0.62]));
      for (let y = 0; y < PIECES; y++) for (let x = 0; x < PIECES; x++) {
        if (!inView(now.rows, x * PIECE, y * PIECE)) continue;
        gl.uniform2i(light.at("piece"), x * PIECE, y * PIECE);
        gl.drawElements(gl.TRIANGLES, corners.length, gl.UNSIGNED_SHORT, 0);
      }
      gl.disable(gl.DEPTH_TEST);
      use(draw, null, canvas.width, canvas.height, { scene, pencil });
      gl.uniform4fv(draw.at("cut"), cut); gl.uniform2f(draw.at("size"), canvas.width, canvas.height);
      gl.uniform1i(draw.at("night"), night); gl.uniform1i(draw.at("cloud"), cloud); fill();
    },
    end() { gl.getExtension("WEBGL_lose_context")?.loseContext(); },
  };
}

let maps;
const ground = (base) => maps ??= Promise.all(["yushan-terrain.webp", "yushan-slope.webp"].map(async (name) => {
  const map = new Image();
  map.src = new URL(name, base).href;
  await map.decode();
  return map;
})).catch((error) => { maps = null; throw error; });

// Frames that come late make the drawing smaller, step by step. When even the smallest is no faster, the browser sets
// the pace: back to the old size, and only frames clearly later than that count (a phone that gets hot).
// Returns true when the size changed, which empties the canvas.
function pacer(pose, paint) {
  let times = [], from = null;
  paint.size(SIZES[pose.size]);
  return (passed) => {
    if (times.push(passed) < 40) return false;
    const usual = times.sort((a, b) => a - b)[20], late = usual > Math.max(20, pose.pace * 1.3); times = [];
    if (late && pose.size < SIZES.length - 1) { from ??= { size: pose.size, usual }; pose.size++; }
    else if (late && from && usual > from.usual * 0.85) { pose.size = from.size; pose.pace = from.usual; from = null; }
    else { from = null; return false; }
    paint.size(SIZES[pose.size]);
    return true;
  };
}

// ?peaks in the address prints the state of the loop over the drawing: a phone has no console to look at.
function readout(canvas, state) {
  const box = document.createElement("pre"), from = performance.now(); let frames = 0, errors = "";
  box.style.cssText = "position:absolute;left:0;bottom:0;margin:0;padding:6px;font:12px/1.4 monospace;color:#000;background:#fffd;z-index:9;pointer-events:none;white-space:pre-wrap";
  const note = (e) => { errors = String(e.message || e.reason).slice(0, 120); };
  addEventListener("error", note); addEventListener("unhandledrejection", note);
  const count = () => { frames++; requestAnimationFrame(count); }; requestAnimationFrame(count);
  let last = 0;
  const timer = setInterval(() => {
    if (!canvas.isConnected && box.isConnected) { clearInterval(timer); box.remove(); return; }
    if (canvas.isConnected && !box.isConnected) canvas.after(box);
    const gl = canvas.getContext("webgl2");
    box.textContent = Object.entries({ script: import.meta.url.split("=")[1], after: Math.round((performance.now() - from) / 1000) + " s", screen: frames - last + " frames/s", ...state(),
      reduce: matchMedia("(prefers-reduced-motion: reduce)").matches, hidden: document.hidden, lost: gl.isContextLost(), gl: gl.getError(), errors }).map(([k, v]) => `${k}: ${v}`).join("\n");
    last = frames;
  }, 1000);
}

/* pose outlives one canvas: the angle, the time of the sway and the size. shown() runs when the first frame is in the page. */
async function turn(img, calm, signal, pose, shown, lost) {
  const [, side, day] = img.currentSrc.match(/yushan-([a-z]+)(-day)?(?:\.phone)?\.webp/) || [], cut = CUTS[img.naturalHeight];
  if (!SIDES[side] || !cut) return;
  const [terrain, slopes] = await ground(img.currentSrc);
  if (signal.aborted) return;
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  canvas.setAttribute("aria-hidden", "true");
  const [home, height] = SIDES[side];
  const paint = painter(canvas, terrain, slopes, { height, cut, night: side === "north" && !day, cloud: side === "northwest" });
  if (!paint) return;
  pose.azimuth ??= home;
  const pace = pacer(pose, paint);

  let before = 0, frame = 0, seen = false, speed = 0, held = null, drawn = null, drew = false;
  const sway = () => { const t = Math.min(pose.time / 2500, 1); return SWAY * t * t * (3 - 2 * t) * Math.sin(pose.time / (calm ? CALM : PERIOD) * 2 * Math.PI); };
  const wake = () => { if (seen && !frame) { before = 0; frame = requestAnimationFrame(tick); } };
  let ticks = 0, draws = 0;
  if (new URLSearchParams(location.search).has("peaks")) readout(canvas, () => ({ ticks, draws, time: Math.round(pose.time), angle: (pose.azimuth + sway()).toFixed(2), speed, held: !!held, seen, size: canvas.width }));
  function tick(now) {
    ticks++;
    frame = requestAnimationFrame(tick);
    const passed = Math.min(now - (before || now - FRAME), 60), free = !held && Math.abs(speed) < 0.002;
    if (passed < FRAME - 6) return;
    if (before && drew && pace(now - before)) drawn = null;
    before = now;
    if (!held) {
      pose.azimuth += speed * passed; speed *= Math.exp(-passed / 350);
      if (free) { speed = 0; pose.time += passed; }  // stands still while the drawing is off screen
    }
    const at = pose.azimuth + sway();
    drew = at !== drawn;
    if (drew) { paint.draw(drawn = at); draws++; }
    if (!canvas.isConnected) {
      img.closest("picture").after(canvas);
      if (!shown() && !calm) canvas.animate({ opacity: [0, 1] }, 500);
    }
    if (!seen) { cancelAnimationFrame(frame); frame = 0; }
  }
  const watch = new IntersectionObserver((entries) => { seen = entries.at(-1).isIntersecting; wake(); });
  watch.observe(img);

  const release = (e) => {
    if (held?.id !== e.pointerId) return;
    if (calm || e.type === "pointercancel" || e.timeStamp - held.at > 80) speed = 0;
    held = null; wake();
  };
  canvas.addEventListener("pointerdown", (e) => {
    if (held || e.button) return;
    pose.azimuth += sway(); pose.time = 0; speed = 0;
    held = { id: e.pointerId, x: e.clientX, at: e.timeStamp };
    canvas.setPointerCapture(e.pointerId);
    wake();
  });
  canvas.addEventListener("pointermove", (e) => {
    if (held?.id !== e.pointerId) return;
    if (!e.buttons) { release(e); return; }  // a context menu can swallow the pointerup
    const by = (e.clientX - held.x) * Math.max(0.22, TURN / innerWidth), passed = Math.max(e.timeStamp - held.at, 1);
    pose.azimuth += by; speed = speed * 0.6 + by / passed * 0.4;
    held.x = e.clientX; held.at = e.timeStamp;
  });
  for (const type of ["pointerup", "pointercancel"]) canvas.addEventListener(type, release);

  const end = () => { watch.disconnect(); cancelAnimationFrame(frame); seen = false; canvas.remove(); };
  canvas.addEventListener("webglcontextlost", () => { end(); if (!signal.aborted) lost(); });
  signal.addEventListener("abort", () => { end(); paint.end(); });
}

/* A page that was in the background may have lost its graphics memory or its frames, and Safari does not always say so.
   So on the way back every drawing is made anew at the same angle, and the old canvas goes when the new one shows.
   calm: the reader asks for less motion, so it sways slower, does not fade in and stops with the finger. */
export function mount(images, signal, calm) {
  images.forEach((img) => {
    const runs = new Set(), pose = { time: 0, size: 0, pace: 0 };
    let losses = 0;
    const start = () => {
      const run = new AbortController(), older = [...runs];
      const shown = () => older.filter((old) => runs.delete(old) && !old.abort()).length;
      const lost = () => { runs.delete(run); if (!document.hidden && ++losses < 5) setTimeout(start, 500); };
      if (signal.aborted) return;
      runs.add(run);
      turn(img, calm, run.signal, pose, shown, lost).catch((error) => { runs.delete(run); console.warn(error); });
    };
    const back = () => { if (!document.hidden) { losses = 0; start(); } };
    const near = new IntersectionObserver((entries) => {  // the one further down waits until the reader comes near
      if (!entries.at(-1).isIntersecting) return;
      near.disconnect();
      img.addEventListener("load", start, { signal });  // also when the window crosses to the phone cut
      document.addEventListener("visibilitychange", back, { signal });
      window.addEventListener("pageshow", (e) => { if (e.persisted) back(); }, { signal });
      if (img.complete && img.naturalWidth) start();
    }, { rootMargin: "60%" });
    near.observe(img);
    signal.addEventListener("abort", () => { near.disconnect(); runs.forEach((run) => run.abort()); });
  });
}
