"""The hiker of the FDE textbook's opening, rendered in Blender into one sheet of poses.

The model, its rig and its walk are "Adventurer" by Quaternius (CC0, https://poly.pizza/m/5EGWBMpuXq). Here it gets the
page's colours, light and ink line. The poses: one standing, then a stride of 24 at half weight and 24 at full weight.

    python walker.py Adventurer.glb OUT_DIR [weight:pose ...]    # needs `pip install bpy`; then walker_sheet.py
"""
import math, sys
import bpy
from mathutils import Matrix, Vector

SRC, OUT, ONLY = sys.argv[1], sys.argv[2], sys.argv[3:]
POSES, WEIGHTS, CELL, TALL = 24, (0, .5, 1), (232, 344), 300  # pixels of a cell and of the standing hiker
FINGERS = ("Index", "Middle", "Ring", "Pinky", "Thumb")
COLOURS = {"Backpack:Brown": "#d9c491", "Backpack:Green": "#9c412a", "Backpack:LightGreen": "#9c412a", "Backpack:Gold": "#d9c491", "Green": "#8d7a55", "LightGreen": "#a08c63",
           "Brown2": "#5b4a37", "Brown": "#4b3c2c", "Black": "#33271b", "Grey": "#33271b", "Skin": "#e0b48c", "Hair": "#3a2c1c", "Eyebrows": "#3a2c1c", "Eye": "#3a2c1c"}


def linear(code):
    return [(v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4) for v in (int(code[i:i + 2], 16) / 255 for i in (1, 3, 5))] + [1]


bpy.ops.wm.read_factory_settings(use_empty=True)
bpy.ops.import_scene.gltf(filepath=SRC)
scene = bpy.context.scene
rig = next(o for o in scene.objects if o.type == "ARMATURE")
for o in [o for o in scene.objects if o.type == "MESH"]:
    if o.name.startswith("Icosphere"):
        bpy.data.objects.remove(o); continue
    for slot in o.material_slots:
        name = slot.material.name.split(".")[0]; slot.material = m = slot.material.copy()
        b = next(n for n in m.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
        for link in list(b.inputs["Base Color"].links): m.node_tree.links.remove(link)
        b.inputs["Base Color"].default_value = linear(COLOURS.get(f"{o.name.split('.')[0]}:{name}") or COLOURS[name]); b.inputs["Roughness"].default_value = .95; b.inputs["Metallic"].default_value = 0; b.inputs["Specular IOR Level"].default_value = .1
    near = max(v.co.length for v in o.data.vertices) * 1e-5
    bpy.context.view_layer.objects.active = o; o.select_set(True)
    bpy.ops.object.mode_set(mode="EDIT"); bpy.ops.mesh.select_all(action="SELECT"); bpy.ops.mesh.customdata_custom_splitnormals_clear(); bpy.ops.mesh.remove_doubles(threshold=near); bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.shade_smooth_by_angle(angle=math.radians(50)); o.select_set(False)


def take(name, share):
    """Where each bone stands at a share of a clip."""
    a = next(a for a in bpy.data.actions if a.name.split("|")[-1] == name); data = rig.animation_data_create(); data.use_nla = False; data.action = a
    if a.slots: data.action_slot = a.slots[0]
    f = a.frame_range[1] * share; scene.frame_set(int(f), subframe=f % 1)
    return {b.name: b.matrix_basis.decompose() for b in rig.pose.bones}


def stand(weight, share):
    a, b, loose = take("Idle_Neutral", 0), take("Walk", share), take("Run", 0)  # the hands of the run are half closed
    for name in a:
        if any(k in name for k in FINGERS): a[name] = b[name] = loose[name]
    rig.animation_data.action = None
    for bone in rig.pose.bones:
        (p, q, s), (P, Q, S) = a[bone.name], b[bone.name]; bone.matrix_basis = Matrix.LocRotScale(p.lerp(P, weight), q.slerp(Q, weight), s.lerp(S, weight))
    bpy.context.view_layer.update()


cam = bpy.data.objects.new("cam", bpy.data.cameras.new("cam")); scene.collection.objects.link(cam); scene.camera = cam
a, h = math.radians(207), math.radians(15); eye = Vector((math.cos(a) * math.cos(h), math.sin(a) * math.cos(h), math.sin(h)))
unit = 1.8 * math.cos(h) / TALL  # metres a pixel
cam.data.type = "ORTHO"; cam.data.ortho_scale = unit * max(CELL)
up = Vector((0, 0, 1)) - eye * eye.z; up.normalize()
cam.location = up * ((CELL[1] / 2 - 28) * unit) + eye * 20; cam.rotation_euler = eye.to_track_quat("Z", "Y").to_euler()
sun = bpy.data.objects.new("sun", bpy.data.lights.new("sun", "SUN")); scene.collection.objects.link(sun); sun.data.energy = 2.9; sun.data.angle = .25
sun.rotation_euler = Vector((-1, .15, 1.1)).to_track_quat("Z", "Y").to_euler()
world = scene.world = bpy.data.worlds.new("w"); world.use_nodes = True; sky = world.node_tree.nodes["Background"].inputs; sky[0].default_value = (1, .92, .78, 1); sky[1].default_value = .85

gpu = bpy.context.preferences.addons["cycles"].preferences; gpu.compute_device_type = "METAL"; gpu.get_devices()  # a Mac; without it Cycles takes the processor
for d in gpu.devices: d.use = d.type == "METAL"
scene.cycles.device = "GPU"
r = scene.render; r.engine = "CYCLES"; scene.cycles.samples = 32; scene.cycles.use_denoising = True; r.film_transparent = True; scene.view_settings.view_transform = "Standard"
r.resolution_x, r.resolution_y, r.resolution_percentage = CELL[0] * 2, CELL[1] * 2, 100
r.use_freestyle = True; r.line_thickness_mode = "ABSOLUTE"; r.line_thickness = 1
lines = bpy.context.view_layer.freestyle_settings; lines.crease_angle = math.radians(120)
kind = lines.linesets[0] if lines.linesets else lines.linesets.new("ink")
kind.select_silhouette = kind.select_border = True; kind.select_crease = False; kind.select_material_boundary = True
style = kind.linestyle or bpy.data.linestyles.new("ink"); kind.linestyle = style; style.color = linear("#3a2c1c")[:3]; style.thickness = 2.6; style.alpha = .9

for w, weight in enumerate(WEIGHTS):
    for k in range(POSES if weight else 1):
        if ONLY and f"{w}:{k}" not in ONLY: continue
        stand(weight, k / POSES); r.filepath = f"{OUT}/{w}-{k:02d}.png"; bpy.ops.render.render(write_still=True)
