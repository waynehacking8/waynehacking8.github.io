/* The pencil drawings of Yushan move: a small change of viewpoint shifts the near ridges more than
   the far ones. yushan-SIDE.depth.webp says how near each point is (white is near),
   yushan-SIDE.behind.webp what the edge of a ridge uncovers. While a drawing
   is on screen the viewpoint walks slowly from side to side; the pointer and the scroll position
   add to it. The <img> stays underneath, for readers without WebGL. */
const WALK = 13000;              // ms from one side to the other and back
const FRAME = 30;                // ms; the walk is slow, so about 30 frames a second look the same as 60
const REACH = [0.026, 0.011];    // the shift of the nearest ridge at the end of the walk, as a part of the 2000 x 1080 render
const ZOOM = 0.05;               // hides the edges of the drawing while it shifts
// The part of the render each cut shows, by its height in pixels: x, y, width, height (tools/figs/yushan/export.py).
const CUTS = { 1080: [0, 0, 1, 1], 900: [0, 150 / 1080, 1, 900 / 1080], 744: [0.35, 150 / 1080, 0.55, 930 / 1080] };

const VERTEX = `attribute vec2 p; varying vec2 uv;
void main() { uv = vec2(p.x + 1., 1. - p.y) / 2.; gl_Position = vec4(p, 0., 1.); }`;
// Walk from the nearest layer to the farthest; the first one that reaches this pixel hides the rest.
const FRAGMENT = `precision highp float;
uniform sampler2D drawing, depth, behind; uniform vec4 cut; uniform vec2 shift; uniform float zoom; varying vec2 uv;
float near(vec2 at) { return texture2D(depth, cut.xy + at * cut.zw).r; }
void main() {
  vec2 at = (uv - .5) / zoom + .5, step = shift / cut.zw; float layer = 1., gap = near(at - step * .6) - 1., last = gap;
  for (int i = 1; i <= 28; i++) {
    if (gap >= 0.) break;
    last = gap; layer = 1. - float(i) / 28.; gap = near(at - step * (layer - .4)) - layer;
  }
  if (gap - last > .08) {  // the edge of a ridge, seen from the far side
    vec2 before = at - step * (layer + 1. / 28. - .4), away = normalize(shift) * .004 / cut.zw;
    at -= step * (min(near(before), near(before - away)) - .4);
    gl_FragColor = vec4(texture2D(behind, cut.xy + at * cut.zw).rgb, 1.);
    return;
  }
  if (gap > last) layer += clamp(gap / (gap - last), 0., 1.) / 28.;
  gl_FragColor = vec4(texture2D(drawing, at - step * (layer - .4)).rgb, 1.);
}`;

function painter(canvas, ...pictures) {
  const gl = canvas.getContext("webgl", { alpha: false, antialias: false });
  if (!gl) return null;
  const program = gl.createProgram();
  for (const [type, source] of [[gl.VERTEX_SHADER, VERTEX], [gl.FRAGMENT_SHADER, FRAGMENT]]) {
    const shader = gl.createShader(type);
    gl.shaderSource(shader, source); gl.compileShader(shader); gl.attachShader(program, shader);
  }
  gl.linkProgram(program);
  if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(program) || "peaks.js: no shader");
  gl.useProgram(program);
  gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
  gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([-1, -1, 3, -1, -1, 3]), gl.STATIC_DRAW);
  const corner = gl.getAttribLocation(program, "p");
  gl.enableVertexAttribArray(corner); gl.vertexAttribPointer(corner, 2, gl.FLOAT, false, 0, 0);
  gl.pixelStorei(gl.UNPACK_COLORSPACE_CONVERSION_WEBGL, gl.NONE);
  pictures.forEach((source, unit) => {
    gl.activeTexture(gl.TEXTURE0 + unit); gl.bindTexture(gl.TEXTURE_2D, gl.createTexture());
    for (const side of [gl.TEXTURE_WRAP_S, gl.TEXTURE_WRAP_T]) gl.texParameteri(gl.TEXTURE_2D, side, gl.CLAMP_TO_EDGE);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGB, gl.RGB, gl.UNSIGNED_BYTE, source);
  });
  const place = (name) => gl.getUniformLocation(program, name);
  gl.uniform1i(place("depth"), 1); gl.uniform1i(place("behind"), 2);
  gl.uniform4fv(place("cut"), CUTS[pictures[0].naturalHeight]);
  const shift = place("shift"), zoom = place("zoom");
  gl.viewport(0, 0, canvas.width, canvas.height);
  return {
    draw(x, y, scale) { gl.uniform2f(shift, x * REACH[0], y * REACH[1]); gl.uniform1f(zoom, scale); gl.drawArrays(gl.TRIANGLES, 0, 3); },
    end() { gl.getExtension("WEBGL_lose_context")?.loseContext(); },
  };
}

async function move(img, signal) {
  await img.decode();
  const maps = [[/(-day)?(\.phone)?\.webp/, ".depth.webp"], [/(\.phone)?\.webp/, ".behind.webp"]].map(([end, map]) => {
    const picture = new Image();
    picture.src = img.currentSrc.replace(end, map);
    return picture;
  });
  await Promise.all(maps.map((picture) => picture.decode()));
  if (signal.aborted || !CUTS[img.naturalHeight]) return;
  const canvas = document.createElement("canvas");
  canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
  canvas.setAttribute("aria-hidden", "true");
  const paint = painter(canvas, img, ...maps);
  if (!paint) return;

  const scene = img.closest("section, header"), pointer = [0, 0], view = [0, 0];
  let time = 0, before = 0, frame = 0, seen = false;
  // 0 while the drawing is where the page opens with it, or in the middle of the window further down
  const scrolled = () => {
    const box = scene.getBoundingClientRect(), top = box.top + scrollY;
    return Math.max(-1, Math.min(1, (Math.min(top, (innerHeight - box.height) / 2) - box.top) / innerHeight * 1.6));
  };
  function tick(now) {
    frame = seen ? requestAnimationFrame(tick) : 0;
    const passed = Math.min(now - (before || now - FRAME), 60);
    if (passed < FRAME - 4) return;
    before = now;
    time += passed;  // stands still while the drawing is off screen
    const t = Math.min(time / 3000, 1), ease = t * t * (3 - 2 * t), turn = time / WALK * 2 * Math.PI;
    const goal = [pointer[0] * 0.4, pointer[1] * 0.6 - scrolled()];
    goal.forEach((g, i) => { view[i] += (g - view[i]) * (1 - Math.exp(-passed / 160)); });
    paint.draw(Math.sin(turn) * ease + view[0], Math.sin(turn * 2) * 0.25 * ease + view[1], 1 + ZOOM * ease);
    if (!canvas.isConnected) img.closest("picture").after(canvas);
  }
  const watch = new IntersectionObserver((entries) => {
    seen = entries.at(-1).isIntersecting;
    if (seen && !frame) frame = requestAnimationFrame(tick);
  });
  watch.observe(scene);
  addEventListener("pointermove", (e) => {
    if (e.pointerType === "touch") return;
    pointer[0] = 1 - 2 * e.clientX / innerWidth; pointer[1] = 1 - 2 * e.clientY / innerHeight;
  }, { signal, passive: true });
  const end = () => { watch.disconnect(); cancelAnimationFrame(frame); seen = false; canvas.remove(); };
  canvas.addEventListener("webglcontextlost", end);
  signal.addEventListener("abort", () => { end(); paint.end(); });
}

export function mount(images, signal) {
  images.forEach((img) => {
    let run;
    const start = () => {
      run?.abort(); run = new AbortController();
      move(img, AbortSignal.any([signal, run.signal])).catch((error) => console.warn(error));
    };
    img.addEventListener("load", start, { signal });  // also when the window crosses to the phone cut
    if (img.complete && img.naturalWidth) start();
  });
}
