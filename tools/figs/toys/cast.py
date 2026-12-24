"""The parts of one scene, from Kenney's kits, with soft edges and the site's colours, in one GLB.

    python cast.py OUT.glb STRIP.png DIR NAME[=FILE][:FROM>TO,...][!half][~SHARE][@CLIP,...] ...

NAME is the part's name in the scene, FILE its model in DIR (NAME when left out), FROM>TO moves faces from one cell of
the colour strip to another (column.row), !half cuts a square tile along its diagonal into a triangle, ~SHARE keeps that
share of a model's triangles, CLIP keeps a movement of a character.
"""
import math
import re
import sys

import bpy  # first: it brings bmesh
import bmesh

OUT, STRIP, DIR, PARTS = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
FLAT = ("box", "machine", "conveyor", "scanner", "screen", "door", "catwalk", "structure", "top", "character", "crane", "train", "track", "railroad", "building", "road", "path", "driveway", "ball", "fence", "wall", "tower", "metal")  # flat sides take a bevel, the round ones a subdivision

bpy.ops.wm.read_factory_settings(use_empty=True)
paint = bpy.data.materials.new("paint"); paint.use_nodes = True
tree = paint.node_tree; shade = next(n for n in tree.nodes if n.type == "BSDF_PRINCIPLED"); image = tree.nodes.new("ShaderNodeTexImage"); image.image = bpy.data.images.load(STRIP)
tree.links.new(image.outputs["Color"], shade.inputs["Base Color"]); shade.inputs["Roughness"].default_value = 0.75; shade.inputs["Metallic"].default_value = 0


def soften(o, swaps, file, half):
    me = o.data; me.materials.clear(); me.materials.append(paint); used = {}
    bm = bmesh.new(); bm.from_mesh(me); uv = bm.loops.layers.uv.active
    for f in bm.faces:
        u, v = (sum(l[uv].uv[i] for l in f.loops) / len(f.loops) for i in (0, 1)); cell = (int(u * 16), int((1 - v) * 4)); used[cell] = used.get(cell, 0) + f.calc_area()
        if cell in swaps:
            for l in f.loops: l[uv].uv.x += (swaps[cell][0] - cell[0]) / 16; l[uv].uv.y -= (swaps[cell][1] - cell[1]) / 4
    bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=1e-4)
    if half:  # the side with the corner at -x, -y stays, and a new side face closes it in the colour of the other sides
        side = next(l[uv].uv.copy() for f in bm.faces if abs(f.normal.z) < 0.5 for l in f.loops)
        bmesh.ops.bisect_plane(bm, geom=bm.verts[:] + bm.edges[:] + bm.faces[:], plane_co=(0, 0, 0), plane_no=(1, 1, 0), clear_outer=True)
        for f in bmesh.ops.holes_fill(bm, edges=[e for e in bm.edges if e.is_boundary])["faces"]:
            for l in f.loops: l[uv].uv = side
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    flat = file.startswith(FLAT)
    if not flat: bmesh.ops.join_triangles(bm, faces=[f for f in bm.faces if len(f.verts) == 3], angle_face_threshold=math.radians(3), angle_shape_threshold=math.radians(60), cmp_uvs=False)
    crease = bm.edges.layers.float.get("crease_edge") or bm.edges.layers.float.new("crease_edge")
    for e in bm.edges: a = math.degrees(e.calc_face_angle(math.pi)); e[crease] = 0.85 if a > 62 else 0.35 if a > 50 else 0
    soft = bm.edges.layers.float.get("bevel_weight_edge") or bm.edges.layers.float.new("bevel_weight_edge"); ends = [f(v.co.x for v in bm.verts) for f in (min, max)]
    for e in bm.edges:  # a tile of a row stays sharp where the next one joins it, or every joint shows
        joint = file.endswith(("-middle", "road-straight")) and any(all(abs(v.co.x - x) < 1e-3 for v in e.verts) for x in ends)
        e[soft] = float(e.is_manifold and not joint and math.degrees(e.calc_face_angle(0)) > 28)
    for f in bm.faces: f.smooth = True
    bm.to_mesh(me); bm.free()
    if me.attributes.get("custom_normal"): me.attributes.remove(me.attributes["custom_normal"])
    if flat:
        m = o.modifiers.new("soft", "BEVEL"); m.width = 0.014 if file.startswith("character") else 0.022; m.segments = 2 if file.startswith("building") else 3; m.limit_method = "WEIGHT"; m.use_clamp_overlap = True
    else:
        m = o.modifiers.new("soft", "SUBSURF"); m.levels = 2; m.uv_smooth = "PRESERVE_BOUNDARIES"
    o.modifiers.move(len(o.modifiers) - 1, 0)
    with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]): bpy.ops.object.modifier_apply(modifier="soft"); bpy.ops.object.shade_smooth_by_angle(angle=math.radians(40))
    return {f"{c}.{r}": round(a, 2) for (c, r), a in sorted(used.items(), key=lambda x: -x[1])}


for spec in PARTS:
    name, file, swaps, half, share, clips = re.fullmatch(r"([\w-]+)(?:=([\w-]+))?(?::([\d.>,]+))?(!half)?(?:~([\d.]+))?(?:@([\w,-]+))?", spec).groups(); file = file or name
    swaps = {tuple(map(int, a.split("."))): tuple(map(int, b.split("."))) for a, b in (s.split(">") for s in (swaps or "").split(",") if s)}
    old = set(bpy.data.objects); bpy.ops.import_scene.gltf(filepath=f"{DIR}/{file}.glb"); new = [o for o in bpy.data.objects if o not in old]
    for o in new:
        if o.animation_data:
            o.animation_data.action = None
            for t in list(o.animation_data.nla_tracks):
                if t.name not in (clips or "").split(","): o.animation_data.nla_tracks.remove(t)
    for o in [o for o in new if o.type == "MESH" and o.name.startswith("Icosphere")]: new.remove(o); bpy.data.objects.remove(o)
    print("PART", name, *(soften(o, swaps, file, half) for o in new if o.type == "MESH"))
    for o in [o for o in new if share and o.type == "MESH"]:
        o.modifiers.new("fewer", "DECIMATE").ratio = float(share)
        with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]): bpy.ops.object.modifier_apply(modifier="fewer")
    for o in new:
        if o.parent not in new: o.name = name
        else: o.name = f"{name}-{o.name.split('.')[0]}"
bpy.ops.export_scene.gltf(filepath=OUT, export_format="GLB", export_yup=True, export_animations=True, export_animation_mode="NLA_TRACKS", export_image_format="AUTO")
