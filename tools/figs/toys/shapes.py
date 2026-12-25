"""What a scene needs and no kit has, turned and carved in Blender: a wheel for round things, a plane for flat ones.

    from shapes import Part, save

Lengths are the stage's units and z is up. A color is a hex string; each part becomes one mesh that reads its colors
from one small picture, as the kits' parts do.
"""
import math
import pathlib
import tempfile

import bpy  # first: it brings bmesh and mathutils
import bmesh
from mathutils import Matrix, Vector

bpy.ops.wm.read_factory_settings(use_empty=True)
COLORS = []


def cell(color):
    if color not in COLORS: COLORS.append(color)
    return COLORS.index(color)


class Part:
    def __init__(self, name):
        self.name, self.bm = name, bmesh.new(); self.uv = self.bm.loops.layers.uv.new("uv")

    def _add(self, bm, colors, at, turn, tilt, roll, scale):
        """Takes a shape over: colors has one for each face."""
        place = Matrix.Translation(at) @ Matrix.Rotation(turn, 4, "Z") @ Matrix.Rotation(tilt, 4, "X") @ Matrix.Rotation(roll, 4, "Y") @ Matrix.Diagonal((*scale, 1))
        bm.verts.index_update(); new = [self.bm.verts.new(place @ v.co) for v in bm.verts]
        for f in bm.faces:
            g = self.bm.faces.new([new[v.index] for v in f.verts]); g.smooth = True; g.material_index = 0
            for l in g.loops: l[self.uv].uv = (cell(colors(f)) + 0.5, 0.5)
        bm.free(); return self

    def turned(self, profile, color, at=(0, 0, 0), turn=0, tilt=0, roll=0, scale=(1, 1, 1), sides=56, wave=None):
        """A profile of (radius, height), from the bottom axis outwards and back to the top axis, turned on the wheel.
        wave(angle, radius) changes a radius, for what is not quite round."""
        bm = bmesh.new(); rings = []
        for r, z in profile:
            if r < 1e-6: rings.append([bm.verts.new((0, 0, z))]); continue
            ring = []
            for i in range(sides):
                a = 2 * math.pi * i / sides; k = wave(a, r) if wave else r; ring.append(bm.verts.new((k * math.cos(a), k * math.sin(a), z)))
            rings.append(ring)
        for low, high in zip(rings, rings[1:]):
            for i in range(sides):
                j = (i + 1) % sides; q = [low[i % len(low)], low[j % len(low)], high[j % len(high)], high[i % len(high)]]; q = list(dict.fromkeys(q))
                if len(q) > 2: bm.faces.new(q)
        return self._add(bm, lambda f: color, at, turn, tilt, roll, scale)

    def carved(self, outline, high, color, at=(0, 0, 0), turn=0, tilt=0, roll=0, soft=0.03, scale=(1, 1, 1)):
        """An outline of (x, y) points, `high` thick, with soft edges."""
        bm = bmesh.new(); f = bm.faces.new([bm.verts.new((x, y, 0)) for x, y in outline]); f.normal_update()
        if f.normal.z < 0: f.normal_flip()
        up = bmesh.ops.extrude_face_region(bm, geom=[f]); bmesh.ops.translate(bm, verts=[v for v in up["geom"] if isinstance(v, bmesh.types.BMVert)], vec=(0, 0, high))
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        if soft: bmesh.ops.bevel(bm, geom=[e for e in bm.edges if e.calc_face_angle(0) > 0.6], offset=soft, segments=3, profile=0.5, affect="EDGES", clamp_overlap=True)
        return self._add(bm, lambda f: color, at, turn, tilt, roll, scale)

    def slab(self, w, d, h, color, corner=0.1, **more):
        return self.carved(rounded(w, d, corner), h, color, **more)

    def ball(self, r, color, at=(0, 0, 0), scale=(1, 1, 1), turn=0, tilt=0, roll=0, fine=3):
        bm = bmesh.new(); bmesh.ops.create_icosphere(bm, subdivisions=fine, radius=r); return self._add(bm, lambda f: color, at, turn, tilt, roll, scale)

    def rod(self, points, color, sides=16):
        """A round rod through (x, y, z, radius) points."""
        bm = bmesh.new(); P = [Vector(p[:3]) for p in points]; rings = []
        for i, p in enumerate(P):
            way = (P[min(i + 1, len(P) - 1)] - P[max(i - 1, 0)]).normalized(); side = way.cross(Vector((0, 0, 1)) if abs(way.z) < 0.95 else Vector((1, 0, 0))).normalized(); up = side.cross(way)
            rings.append([bm.verts.new(p + points[i][3] * (side * math.cos(a) + up * math.sin(a))) for a in (2 * math.pi * k / sides for k in range(sides))])
        for low, high in zip(rings, rings[1:]):
            for i in range(sides): bm.faces.new((low[i], low[(i + 1) % sides], high[(i + 1) % sides], high[i]))
        bm.faces.new(rings[0]); bm.faces.new(rings[-1]); bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        return self._add(bm, lambda f: color, (0, 0, 0), 0, 0, 0, (1, 1, 1))


def rounded(w, d, r, steps=6):
    r = min(r, w / 2, d / 2); out = []
    for x, y, a in ((w / 2 - r, d / 2 - r, 0), (r - w / 2, d / 2 - r, 90), (r - w / 2, r - d / 2, 180), (w / 2 - r, r - d / 2, 270)):
        out += [(x + r * math.cos(math.radians(a + 90 * i / steps)), y + r * math.sin(math.radians(a + 90 * i / steps))) for i in range(steps + 1)]
    return out


def arc(r0, r1, a0, a1, steps=8):
    """The outline of a piece of a ring, angles in degrees."""
    at = lambda r, a: (r * math.cos(math.radians(a)), r * math.sin(math.radians(a)))
    return [at(r1, a0 + (a1 - a0) * i / steps) for i in range(steps + 1)] + [at(r0, a1 + (a0 - a1) * i / steps) for i in range(steps + 1)]


def save(parts, out):
    n = len(COLORS); image = bpy.data.images.new("colors", n * 8, 8, alpha=False); row = []
    for c in COLORS: row += [v for _ in range(8) for v in (*(int(c[i:i + 2], 16) / 255 for i in (1, 3, 5)), 1)]
    image.pixels = row * 8; image.filepath_raw = str(pathlib.Path(tempfile.mkdtemp()) / "colors.png"); image.file_format = "PNG"; image.save(); image = bpy.data.images.load(image.filepath_raw)
    paint = bpy.data.materials.new("paint"); paint.use_nodes = True; tree = paint.node_tree; shade = next(x for x in tree.nodes if x.type == "BSDF_PRINCIPLED")
    look = tree.nodes.new("ShaderNodeTexImage"); look.image = image; look.interpolation = "Closest"; tree.links.new(look.outputs["Color"], shade.inputs["Base Color"]); shade.inputs["Roughness"].default_value = 0.6; shade.inputs["Metallic"].default_value = 0
    for p in parts:
        for f in p.bm.faces:
            for l in f.loops: l[p.uv].uv.x /= n
        me = bpy.data.meshes.new(p.name); p.bm.to_mesh(me); p.bm.free(); me.materials.append(paint); o = bpy.data.objects.new(p.name, me); bpy.context.scene.collection.objects.link(o)
        with bpy.context.temp_override(object=o, active_object=o, selected_objects=[o]): bpy.ops.object.shade_smooth_by_angle(angle=math.radians(38))
        print("PART", p.name, len(me.polygons))
    bpy.ops.export_scene.gltf(filepath=out, export_format="GLB", export_yup=True, export_image_format="AUTO")
