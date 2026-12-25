"""Kenney's Furniture Kit paints with named materials instead of the color strip the other kits read. This gives every
face the strip's cell for its material, so cast.py takes the parts like any others.

    python furniture.py kits/furniture-raw kits/furniture

Each part is one mesh, centered, standing on the floor and drawn out to the size in SIZES, so that cast.py bevels
the shape as it is shown. A doorway keeps its leaf apart, hanging on an empty named "door" at the hinge, and takes
the leaf's color from another cell than the frame's, so that a scene can swing it and cast.py can recolor it. The files are written as top-NAME.glb: it bevels flat sides by the start of the file name.
"""
import pathlib
import sys

import bpy
from mathutils import Matrix, Vector

CELLS = {"wood": (15, 2), "woodDark": (11, 2)}  # column, row of the strip; every other material is paper white
OTHER = (9, 2)
# file: width, height, depth
SIZES = {"desk": (3.3, 0.55, 1.6), "sideTableDrawers": (1.8, 0.55, 1.6), "rugRectangle": (0.68, 0.045, 0.9), "rugDoormat": (0.46, 0.012, 0.07),
         "rugSquare": (0.32, 0.055, 0.42), "rugRounded": (0.32, 0.08, 0.66),
         "laptop": (2.2, 1.35, 2.0), "computerScreen": (1.6, 1.2, 0.45), "computerKeyboard": (1.6, 0.16, 0.66),
         "kitchenCabinetDrawer": (1.9, 0.5, 1.3)}
# A computer wants a dark screen and a body that stands out from the floor.
COMPUTER = {"metal": (11, 1), "metalDark": (1, 2), "metalMedium": (13, 1)}
UNIT = {"wood": (11, 1), "woodDark": (13, 1), "metal": (1, 2)}
OWN = {"laptop": COMPUTER, "computerScreen": COMPUTER, "computerKeyboard": COMPUTER, "kitchenCabinetDrawer": UNIT}
src, out = map(pathlib.Path, sys.argv[1:3]); out.mkdir(parents=True, exist_ok=True)
def paint(o, cells):
    o.data = o.data.copy()  # two drawers share one mesh
    uv = o.data.uv_layers.active or o.data.uv_layers.new()
    for face in o.data.polygons:
        material = o.data.materials[face.material_index]
        col, row = cells.get(material.name.split(".")[0] if material else "", OTHER)
        for i in face.loop_indices: uv.data[i].uv = ((col + 0.5) / 16, 1 - (row + 0.5) / 4)
    o.data.materials.clear()
    place = o.matrix_world.copy()
    o.parent = None; o.data.transform(place); o.matrix_world = Matrix()


def doorway():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(src / "doorway.glb"))
    leaf = bpy.data.objects["door"]; frame = leaf.parent
    hinge = leaf.matrix_world.translation.copy()
    paint(frame, CELLS); paint(leaf, {"wood": CELLS["woodDark"]})
    wide = [f(v.co.x for v in frame.data.vertices) for f in (min, max)]
    deep = [f(v.co.y for v in frame.data.vertices) for f in (min, max)]
    center = Vector((sum(wide) / 2, sum(deep) / 2, 0))
    frame.data.transform(Matrix.Translation(-center)); leaf.data.transform(Matrix.Translation(-hinge))
    door = bpy.data.objects.new("door", None); bpy.context.scene.collection.objects.link(door)
    door.location = hinge - center; door.parent = frame; leaf.parent = door
    frame.name, leaf.name = "top-doorway", "leaf"
    bpy.ops.export_scene.gltf(filepath=str(out / "top-doorway.glb"), export_format="GLB", export_yup=True)


doorway()
for file in (src / f"{name}.glb" for name in SIZES):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(file))
    meshes = [o for o in bpy.data.objects if o.type == "MESH"]
    for o in meshes:
        paint(o, OWN.get(file.stem, CELLS))
    for o in bpy.data.objects: o.select_set(o.type == "MESH")
    bpy.context.view_layer.objects.active = meshes[0]
    if len(meshes) > 1: bpy.ops.object.join()
    one = bpy.context.view_layer.objects.active; one.name = f"top-{file.stem}"
    low, high = (Vector(f(v.co[i] for v in one.data.vertices) for i in range(3)) for f in (min, max))
    width, height, depth = SIZES[file.stem]
    one.data.transform(Matrix.Translation((-(low.x + high.x) / 2, -(low.y + high.y) / 2, -low.z)))
    # Blender stands up along z; the sizes are written as the page reads them.
    one.data.transform(Matrix.Diagonal((width / (high.x - low.x), depth / (high.y - low.y), height / (high.z - low.z), 1)))
    for o in list(bpy.data.objects):
        if o != one: bpy.data.objects.remove(o)
    bpy.ops.export_scene.gltf(filepath=str(out / f"top-{file.stem}.glb"), export_format="GLB", export_yup=True)
