/* The stage of the toy scenes: Three.js, its light, soft shadows, contact shadows and labels. Built into
   docs/javascripts/toys.js by tools/figs/toys/build.sh. x runs right, y up, z towards the reader. */
import { AnimationMixer, CanvasTexture, Color, DirectionalLight, Fog, Group, HalfFloatType, HemisphereLight, InstancedMesh, LoopOnce, Mesh, MeshStandardMaterial, NoToneMapping, Object3D, PerspectiveCamera, Plane, PlaneGeometry, PMREMGenerator, Raycaster, Scene, ShadowMaterial, SRGBColorSpace, Vector2, Vector3, VSMShadowMap, WebGLRenderer, WebGLRenderTarget } from "three";
import { EffectComposer } from "three/examples/jsm/postprocessing/EffectComposer.js";
import { OutputPass } from "three/examples/jsm/postprocessing/OutputPass.js";
import { SMAAPass } from "three/examples/jsm/postprocessing/SMAAPass.js";
import { RoomEnvironment } from "three/examples/jsm/environments/RoomEnvironment.js";
import { RoundedBoxGeometry } from "three/examples/jsm/geometries/RoundedBoxGeometry.js";
import { GLTFLoader } from "three/examples/jsm/loaders/GLTFLoader.js";
import { MeshoptDecoder } from "three/examples/jsm/libs/meshopt_decoder.module.js";
import { clone } from "three/examples/jsm/utils/SkeletonUtils.js";
import { N8AOPass } from "n8ao";
import { pace } from "./pace.js";

const PAPER = "#faf1dc", loader = new GLTFLoader().setMeshoptDecoder(MeshoptDecoder);

/* The floor is the page: its paper, darker only where a shadow falls. */
function floor() {
  const m = new ShadowMaterial({ color: "#5a3f22", opacity: 0.3 }); m.transparent = false;
  m.onBeforeCompile = (x) => {
    x.uniforms.paper = { value: new Color(PAPER) };
    x.fragmentShader = "uniform vec3 paper;\n" + x.fragmentShader.replace("vec4( color, opacity * ( 1.0 - getShadowMask() ) )", "vec4( mix( paper, color, opacity * ( 1.0 - getShadowMask() ) ), 1.0 )");
    if (!x.fragmentShader.includes("mix( paper")) throw new Error("the shadow shader of three.js has changed");
  };
  const f = new Mesh(new PlaneGeometry(200, 200), m); f.rotation.x = -Math.PI / 2; f.receiveShadow = true;
  return f;
}

/* view(width of the canvas): { from: [angle, height] in degrees, at: [x, y, z], wide: world units across at `at` }.
   cast: the GLB files with the parts, each part a node with its name. reach: how far around the point `on` the light throws
   shadows. sun: where it stands from there, for a world that is higher or deeper than a table.
   outdoors: a world up to its edges, whose ground is a part of the scene: { sky: [color above, color at the horizon],
   haze: [from, to] far from the camera, where things take the color of the horizon, lens: degrees }. */
export async function stage(root, view, { cast, reach = 7, sun: from = [-5, 9, 6], on = [0, 0, 0], outdoors }) {
  const canvas = document.createElement("canvas"), notes = document.createElement("div"), names = new Map(), still = matchMedia("(prefers-reduced-motion: reduce)");
  canvas.setAttribute("aria-hidden", "true"); notes.className = "toy__notes";
  const gl = new WebGLRenderer({ canvas, powerPreference: "low-power" }); gl.shadowMap.enabled = true; gl.shadowMap.type = VSMShadowMap; gl.toneMapping = NoToneMapping;
  const scene = new Scene(); scene.background = new Color(PAPER);
  const rooms = new PMREMGenerator(gl); scene.environment = rooms.fromScene(new RoomEnvironment(), 0.04).texture; scene.environmentIntensity = 0.38;
  const sun = new DirectionalLight("#fff0d6", 2.3); sun.position.set(...from); sun.castShadow = true; sun.shadow.mapSize.set(2048, 2048);
  Object.assign(sun.shadow.camera, { left: -reach, right: reach, top: reach, bottom: -reach, near: 0.5, far: Math.max(34, 3 * Math.hypot(...from)) }); Object.assign(sun.shadow, { radius: 4, blurSamples: 16, bias: -0.0004, normalBias: 0.02 });
  scene.add(sun, sun.target, new HemisphereLight("#fff6e4", "#cdb48a", 0.75), ...(outdoors ? [] : [floor()]));
  if (outdoors) {
    const c = document.createElement("canvas"), pen = c.getContext("2d"), fade = pen.createLinearGradient(0, 0, 0, 256); c.width = 4; c.height = 256;
    outdoors.sky.forEach((tone, i) => fade.addColorStop(i * 0.5, tone)); pen.fillStyle = fade; pen.fillRect(0, 0, 4, 256);
    scene.background = new CanvasTexture(c); scene.background.colorSpace = SRGBColorSpace; scene.fog = new Fog(outdoors.sky[1], ...outdoors.haze);
  }

  const parts = new Map(), clips = new Map();
  for (const { scene: all, animations } of await Promise.all(cast.map((url) => loader.loadAsync(url)))) for (const o of [...all.children]) {
    o.removeFromParent(); parts.set(o.name, o); clips.set(o.name, animations);
    o.traverse((m) => { if (m.isMesh) { m.castShadow = m.receiveShadow = true; m.material.map.anisotropy = 8; } });
  }
  const part = (name) => { const o = parts.get(name); if (!o) throw new Error("no part " + name); return o; };

  const eye = new PerspectiveCamera(outdoors?.lens ?? 22, 1, 0.5, outdoors ? 260 : 120), target = new WebGLRenderTarget(1, 1, { type: HalfFloatType, samples: 4 }), passes = new EffectComposer(gl, target);
  const ao = new N8AOPass(scene, eye, 1, 1); Object.assign(ao.configuration, { aoRadius: 0.55, distanceFalloff: 0.5, intensity: 5, color: new Color("#3a2410"), gammaCorrection: false }); ao.setQualityMode("High"); ao.beautyRenderTarget.samples = 4;
  passes.addPass(ao); passes.addPass(new OutputPass()); passes.addPass(new SMAAPass(1, 1));
  let size = "", place = "", eyes = null, bare = false, sharp = Math.min(devicePixelRatio || 1, 2);
  function fit() {
    const w = root.clientWidth, h = root.clientHeight, dpr = bare ? 0.5 : Math.min(devicePixelRatio || 1, sharp), now = [w, h, dpr].join();
    if (!w || !h) return false;
    if (now !== size) { size = now; place = ""; gl.setPixelRatio(dpr); gl.setSize(w, h, false); passes.setPixelRatio(dpr); passes.setSize(w, h); }
    const { from: way, at, wide } = eyes ?? view(w), spot = [way, at, wide].join();
    if (spot === place) return true;
    place = spot;
    const [a, up] = way.map((d) => d * Math.PI / 180), far = wide / 2 / Math.tan(eye.fov * Math.PI / 360) / (w / h);
    eye.aspect = w / h; eye.position.set(at[0] + far * Math.sin(a) * Math.cos(up), at[1] + far * Math.sin(up), at[2] + far * Math.cos(a) * Math.cos(up)); eye.lookAt(...at); eye.updateProjectionMatrix(); eye.updateMatrixWorld();
    sun.target.position.set(at[0] + on[0], on[1], on[2]); sun.position.set(at[0] + on[0] + from[0], on[1] + from[1], on[2] + from[2]);
    return true;
  }

  /* One part on the stage. Its joints are the children of the same name: arm("handle"). */
  function put(name, at = [0, 0, 0], { turn = 0, scale = 1, tap } = {}) {
    const o = new Group(); o.add(clone(part(name))); o.position.set(...at); o.rotation.set(0, turn, 0); o.scale.setScalar(scale); o.userData.tap = tap; scene.add(o);
    const rest = new Map(); o.traverse((n) => rest.set(n, n.position.clone()));
    o.joint = (n) => o.getObjectByName(`${name}-${n}`);
    o.slide = (n, axis, by) => { const j = o.joint(n); j.position[axis] = rest.get(j)[axis] + by; };
    return o;
  }
  /* A character: act(clip, share) blends its movements, once(clip) plays one through. */
  function actor(name, at, more) {
    const o = put(name, at, more), mixer = new AnimationMixer(o.children[0]), moves = new Map(clips.get(name).map((c) => [c.name, mixer.clipAction(c)]));
    for (const m of moves.values()) m.play().setEffectiveWeight(0);
    o.act = (clip, share) => moves.get(clip).setEffectiveWeight(share);
    o.once = (clip, speed = 1) => { const m = moves.get(clip); m.reset().setLoop(LoopOnce).setEffectiveTimeScale(speed).setEffectiveWeight(1).play(); };
    o.live = (dt) => mixer.update(dt);
    return o;
  }
  /* Up to `most` of one part, drawn together: begin(), add(at, turn, scale, tip) for each, end(). */
  function many(name, most, tap) {
    const from = part(name); from.updateMatrix(); const mesh = new InstancedMesh(from.geometry, from.material, most), one = new Object3D(); let n = 0;
    mesh.castShadow = mesh.receiveShadow = true; mesh.frustumCulled = false; mesh.userData.tap = tap; one.rotation.order = "YXZ"; scene.add(mesh);
    return { mesh, begin: () => { n = 0; }, end: () => { mesh.count = n; mesh.instanceMatrix.needsUpdate = true; mesh.boundingSphere = null; },
      add: (at, turn = 0, scale = 1, tip = 0, roll = 0) => { if (n >= most) return; one.position.set(...at); one.rotation.set(tip, turn, roll); one.scale.setScalar(scale); one.updateMatrix(); mesh.setMatrixAt(n++, one.matrix.multiply(from.matrix)); } };
  }

  /* A flat card w by d with words on it, that moves like any part. paint({ tone, fill, over, share }) sets its color, a
     second color over its first `over` part, and how much of the words is written. The words are `size` high, and `who`, the name in front of them, follows. */
  function card(words, { w = 3, d = 0.62, h = 0.12, who = "", size = 0.245 } = {}) {
    const paper = document.createElement("canvas"), pen = paper.getContext("2d"), font = getComputedStyle(document.body).getPropertyValue("--md-text-font") || "sans-serif", k = 340; paper.width = w * k; paper.height = d * k;
    const map = new CanvasTexture(paper); map.colorSpace = SRGBColorSpace; map.anisotropy = 16;
    const shape = new RoundedBoxGeometry(w, h, d, 4, Math.min(h / 2, 0.05)), at = shape.attributes.position, uv = shape.attributes.uv;
    for (let i = 0; i < at.count; i++) uv.setXY(i, at.getX(i) / w + 0.5, 0.5 - at.getZ(i) / d);
    const o = new Group(), m = new Mesh(shape, new MeshStandardMaterial({ map, roughness: 0.85 })); o.userData.card = { words, w, d, h, size }; m.position.y = h / 2; m.castShadow = m.receiveShadow = true; o.add(m); scene.add(o);
    const column = who ? size * 3.35 : 0, room = (w - 0.32 - column) * k; pen.font = `600 ${size * k}px ${font}`;
    if (pen.measureText(words).width > room) throw new Error("the card is too narrow for: " + words);
    let last = "";
    o.paint = ({ tone, fill = tone, over = 0, ink = "#2b2118", share = 1 }) => {
      const now = [tone, fill, over.toFixed(3), ink, Math.round(share * words.length)].join(); if (now === last) return; last = now;
      const [W, H] = [paper.width, paper.height]; pen.fillStyle = tone; pen.fillRect(0, 0, W, H); pen.fillStyle = fill; pen.fillRect(0, 0, W * over, H);
      pen.fillStyle = ink; pen.textBaseline = "middle"; let x = 0.16 * k;
      if (who) { pen.globalAlpha = 0.8; pen.font = `600 ${size * 0.82 * k}px ${font}`; pen.fillText(who, x, H * 0.53); pen.globalAlpha = 1; x += column * k; }
      pen.font = `600 ${size * k}px ${font}`; pen.fillText(words.slice(0, Math.round(share * words.length)), x, H * 0.53); map.needsUpdate = true;
    };
    return o;
  }

  const p = new Vector3(), ray = new Raycaster(), page = new Vector2(), aim = (e) => { const b = canvas.getBoundingClientRect(); page.set((e.clientX - b.left) / b.width * 2 - 1, 1 - (e.clientY - b.top) / b.height * 2); ray.setFromCamera(page, eye); };
  /* Where a point of the world is on the canvas, in shares of its width and height. */
  const spot = (at) => { p.set(...at).project(eye); return [(p.x + 1) / 2, (1 - p.y) / 2]; };
  /* What a reader can make out of the cards that are shown: the corners of each in shares of the canvas, how high its words are
     in pixels, and the share of it behind other things. For the check of the site. */
  const boards = () => scene.children.filter((o) => o.userData.card && o.visible).map((o) => {
    const { words, w, d, h, size } = o.userData.card, at = (x, z) => o.localToWorld(new Vector3(x, h, z)), on = [-0.45, -0.25, 0, 0.25, 0.45].flatMap((x) => [-0.35, 0, 0.35].map((z) => at(x * w, z * d)));
    o.updateMatrixWorld(); const hidden = on.filter((a) => { const way = a.clone().sub(eye.position), far = way.length(); ray.set(eye.position, way.normalize()); return ray.intersectObjects(scene.children.filter((x) => x.visible && x !== o), true).some((hit) => hit.distance < far - 0.05); });
    const [top, foot] = [-size / 2, size / 2].map((z) => spot(at(0, z).toArray())[1]);
    return { words, corners: [[-w / 2, -d / 2], [w / 2, -d / 2], [w / 2, d / 2], [-w / 2, d / 2]].map(([x, z]) => spot(at(x, z).toArray())), letters: Math.abs(foot - top) * root.clientHeight, hidden: hidden.length / on.length };
  });
  /* The point under the pointer on the level y, or on the upright plane at z. */
  const world = (e, { y, z }) => { aim(e); const hit = ray.ray.intersectPlane(y === undefined ? new Plane(new Vector3(0, 0, 1), -z) : new Plane(new Vector3(0, 1, 0), -y), new Vector3()); return hit && hit.toArray(); };
  const tapOf = (o) => { for (; o; o = o.parent) if (o.userData.tap) return o.userData.tap; };
  /* The part with a `tap` name under the pointer, or within a finger of it. */
  const under = (e) => {
    aim(e); const hit = ray.intersectObjects(scene.children.filter((o) => o.userData.tap && o.visible), true)[0]; if (hit) return tapOf(hit.object);
    const b = canvas.getBoundingClientRect(); let best = null, near = 28;
    for (const o of scene.children) if (o.userData.tap && o.visible && !o.isInstancedMesh) { const [x, y] = spot([o.position.x, o.position.y + 0.3, o.position.z]), far = Math.hypot(x * b.width + b.left - e.clientX, y * b.height + b.top - e.clientY); if (far < near) { near = far; best = o.userData.tap; } }
    return best;
  };
  /* A label at a point of the world. Without words it goes. */
  const say = (key, words, at, kind = "") => {
    let n = names.get(key);
    if (!words) { n?.remove(); names.delete(key); return; }
    if (!n) { n = document.createElement("span"); notes.append(n); names.set(key, n); }
    if (n.innerHTML !== words) n.innerHTML = words;
    n.className = kind; const [x, y] = spot(at); n.style.left = x * 100 + "%"; n.style.top = y * 100 + "%";
  };

  /* Calls step(seconds passed) before each frame while the canvas is on the screen; with reduced motion only when wake()
     is called. pace.js says how finely. When step returns false nothing moves any more: one last frame at full size, and
     the drawing stops until wake(). A device that needs long for a frame rests as long before the next, so that the page still
     answers. plain(true) draws small and without shadows and shading, for a check that reads hundreds of moments. */
  let step, before = 0, run = 0, rest = 0, seen = false;
  const next = pace(devicePixelRatio || 1), shade = (coarse) => {
    if (ao.configuration.halfRes === coarse) return;
    ao.configuration.halfRes = coarse; sun.shadow.mapSize.setScalar(coarse ? 1024 : 2048); sun.shadow.radius = coarse ? 2 : 4; sun.shadow.blurSamples = coarse ? 8 : 16;
    sun.shadow.map?.dispose(); sun.shadow.mapPass?.dispose(); sun.shadow.map = sun.shadow.mapPass = null;
  };
  const draw = () => { if (!fit()) return; if (bare) gl.render(scene, eye); else passes.render(); };
  const plain = (on) => { bare = on; gl.shadowMap.autoUpdate = !on; };
  const tick = (now) => {
    run = 0;
    if (!root.isConnected) return;
    const gap = before ? Math.max(0, (now - before) / 1000 - rest) : 0; before = now; rest = 0;
    const fine = next(gap); fit(); const moves = step(still.matches ? 0 : Math.min(gap, 0.05)) !== false && !still.matches;
    sharp = moves ? fine.sharp : 2; shade(moves && fine.coarse); draw();
    if (!seen || !moves) before = 0; else if (gap > 0.2) { run = -1; rest = Math.min(gap, 1); setTimeout(() => { run = requestAnimationFrame(tick); }, rest * 1000); } else run = requestAnimationFrame(tick);
  };
  const wake = () => { if (!run && step) run = requestAnimationFrame(tick); };
  new IntersectionObserver((all) => { seen = all.at(-1).isIntersecting; if (seen) wake(); }).observe(canvas);
  new ResizeObserver(wake).observe(root); still.addEventListener("change", wake); document.addEventListener("visibilitychange", wake); addEventListener("pageshow", wake);
  canvas.addEventListener("webglcontextrestored", wake);
  root.append(canvas, notes); fit();
  return { canvas, scene, put, actor, many, say, under, world, spot, boards, wake, draw, plain, still, card, look: (v) => { eyes = v; fit(); }, play: (f) => { step = f; wake(); } };
}
