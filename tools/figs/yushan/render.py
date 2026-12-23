"""render.py OUT AZ(deg, where the viewer stands) DIST_km EL_m WIDTH SAMPLES [exaggeration] [lens] [shift_x] [shift_y]"""
import sys, math, bpy, numpy as np
from mathutils import Vector
from scipy import ndimage as nd
v = sys.argv; OUT = v[1]; AZ, DIST, EL, W, SAMPLES = float(v[2]), float(v[3]), float(v[4]), int(v[5]), int(v[6])
EX = float(v[7]) if len(v) > 7 else 1.25; LENS = float(v[8]) if len(v) > 8 else 50; SX = float(v[9]) if len(v) > 9 else -.2; SY = float(v[10]) if len(v) > 10 else .08
bpy.ops.wm.read_factory_settings(use_empty=True); sc = bpy.context.scene
d = np.load("eroded.npz"); h = d["h"]; m = float(d["m"]); px, py = int(d["px"]), int(d["py"]); top = h[py, px]
Y, X = np.mgrid[:h.shape[0], :h.shape[1]]
P = np.stack([(X - px) * m / 1000, -(Y - py) * m / 1000, (h - top) * EX / 1000], -1).reshape(-1, 3)
r, c = h.shape; i = (np.arange(r - 1)[:, None] * c + np.arange(c - 1)[None]).ravel()
F = np.stack([i, i + c, i + c + 1, i + 1], 1)
# keep only the ground the camera can see, thinner far away
ca = np.array([DIST * math.sin(math.radians(AZ)), DIST * math.cos(math.radians(AZ))]); q = P[F[:, 0], :2] - ca; d0 = -ca / np.hypot(*ca)
fw = q @ d0; sd = np.abs(q @ np.array([-d0[1], d0[0]])); F = F[(fw > .3) & (fw < 17) & (sd < .75 * fw + 1.5)]
u_, inv = np.unique(F, return_inverse=True); P = P[u_]; F = inv.reshape(F.shape); print("faces", len(F))
me = bpy.data.meshes.new("t"); me.vertices.add(len(P)); me.vertices.foreach_set("co", P.astype("f4").ravel())
me.loops.add(F.size); me.loops.foreach_set("vertex_index", F.ravel().astype("i4")); me.polygons.add(len(F)); me.polygons.foreach_set("loop_start", np.arange(0, F.size, 4, dtype="i4"))
me.update(calc_edges=True); me.polygons.foreach_set("use_smooth", np.ones(len(F), bool))
o = bpy.data.objects.new("t", me); sc.collection.objects.link(o)
mt = bpy.data.materials.new("m"); mt.use_nodes = True; b = mt.node_tree.nodes["Principled BSDF"]; b.inputs["Base Color"].default_value = (.8, .8, .8, 1); b.inputs["Roughness"].default_value = 1; me.materials.append(mt)
a = math.radians(AZ); eye = Vector((DIST * math.sin(a), DIST * math.cos(a), (EL - top) * EX / 1000)); at = Vector((0, 0, -.42 * EX))
cam = bpy.data.cameras.new("c"); co = bpy.data.objects.new("c", cam); sc.collection.objects.link(co); sc.camera = co
co.location = eye; co.rotation_euler = (at - eye).to_track_quat("-Z", "Y").to_euler(); cam.lens = LENS; cam.shift_x = SX; cam.shift_y = SY; cam.clip_end = 100
sun = bpy.data.lights.new("s", "SUN"); sun.energy = 3.4; sun.angle = .05; so = bpy.data.objects.new("s", sun); sc.collection.objects.link(so)
back = a + math.radians(78); so.rotation_euler = (-Vector((math.sin(back), math.cos(back), .62))).to_track_quat("-Z", "Y").to_euler()
w = bpy.data.worlds.new("w"); sc.world = w; w.use_nodes = True; w.node_tree.nodes["Background"].inputs[0].default_value = (1, 1, 1, 1); w.node_tree.nodes["Background"].inputs[1].default_value = .32
r = sc.render; r.engine = "CYCLES"; r.use_persistent_data = True; r.resolution_x = W; r.resolution_y = round(W * .54); r.film_transparent = True; r.image_settings.file_format = "PNG"; r.image_settings.color_mode = "RGBA"; r.image_settings.color_depth = "16"
sc.view_settings.view_transform = "Standard"; c = sc.cycles; c.samples = SAMPLES; c.use_denoising = True; c.max_bounces = 3
pr = bpy.context.preferences.addons["cycles"].preferences; pr.compute_device_type = "METAL"; pr.get_devices()
for dv in pr.devices: dv.use = dv.type == "METAL"
c.device = "GPU"; r.filepath = OUT; bpy.ops.render.render(write_still=True)
# distance pass, 0 near to 1 at 24 km
q = bpy.data.materials.new("z"); q.use_nodes = True; t = q.node_tree; t.nodes.clear(); cd = t.nodes.new("ShaderNodeCameraData"); dv = t.nodes.new("ShaderNodeMath"); dv.operation = "DIVIDE"; dv.inputs[1].default_value = 24
e = t.nodes.new("ShaderNodeEmission"); ou = t.nodes.new("ShaderNodeOutputMaterial"); t.links.new(cd.outputs["View Distance"], dv.inputs[0]); t.links.new(dv.outputs[0], e.inputs[0]); t.links.new(e.outputs[0], ou.inputs[0])
bpy.context.view_layer.material_override = q; sc.view_settings.view_transform = "Raw"; c.samples = 4; c.use_denoising = False; r.filepath = OUT.replace(".png", "-z.png"); bpy.ops.render.render(write_still=True)

q = bpy.data.materials.new("nn"); q.use_nodes = True; t = q.node_tree; t.nodes.clear(); g = t.nodes.new("ShaderNodeNewGeometry"); mu = t.nodes.new("ShaderNodeVectorMath"); mu.operation = "MULTIPLY_ADD"; mu.inputs[1].default_value = (.5, .5, .5); mu.inputs[2].default_value = (.5, .5, .5)
e = t.nodes.new("ShaderNodeEmission"); ou = t.nodes.new("ShaderNodeOutputMaterial"); t.links.new(g.outputs["Normal"], mu.inputs[0]); t.links.new(mu.outputs[0], e.inputs[0]); t.links.new(e.outputs[0], ou.inputs[0])
bpy.context.view_layer.material_override = q; r.filepath = OUT.replace(".png", "-n.png"); bpy.ops.render.render(write_still=True)
M = co.matrix_world.to_3x3(); np.save(OUT.replace(".png", "-cam.npy"), np.array(M))
