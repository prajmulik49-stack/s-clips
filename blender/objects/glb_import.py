"""Library/Poly Pizza models (spec §4.4 builders 3-4): import GLB, flatten to one mesh, re-shade to
the house glossy look, normalise (Z up, base on z=0, centred) so it shares the turntable renderer."""
from __future__ import annotations

import bpy
from lathe_kit import Built
from mathutils import Matrix, Vector


def build(ctx: dict) -> Built:
    before = set(bpy.data.objects)
    bpy.ops.import_scene.gltf(filepath=ctx["glb"])
    new = [o for o in bpy.data.objects if o not in before]
    meshes = [o for o in new if o.type == "MESH"]
    if not meshes:
        raise RuntimeError("GLB has no meshes")
    for o in new:
        o.select_set(False)
    bpy.context.view_layer.objects.active = meshes[0]
    for o in meshes:
        o.select_set(True)
        if o.parent:
            bpy.ops.object.parent_clear(type="CLEAR_KEEP_TRANSFORM")
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
    if len(meshes) > 1:
        bpy.ops.object.join()
    ob = bpy.context.view_layer.objects.active
    for o in [o for o in bpy.data.objects if o not in before and o is not ob and o.type != "MESH"]:
        bpy.data.objects.remove(o, do_unlink=True)       # drop empties / armatures left by the import
    for m in ob.data.materials:                     # house look: keep colours, make glossy plastic
        if m and m.use_nodes:
            for n in m.node_tree.nodes:
                if n.type == "BSDF_PRINCIPLED":
                    n.inputs["Roughness"].default_value = min(n.inputs["Roughness"].default_value, 0.38)
                    n.inputs["Metallic"].default_value = 0.0
                    n.inputs["Coat Weight"].default_value = 0.45
                    n.inputs["Specular IOR Level"].default_value = 0.6
    for p in ob.data.polygons:
        p.use_smooth = True
    bb = [Vector(c) for c in ob.bound_box]
    cx = (min(v.x for v in bb) + max(v.x for v in bb)) / 2
    cy = (min(v.y for v in bb) + max(v.y for v in bb)) / 2
    ob.data.transform(Matrix.Translation((-cx, -cy, -min(v.z for v in bb))))
    bpy.context.view_layer.update()
    bb = [Vector(c) for c in ob.bound_box]
    h = max(v.z for v in bb)
    w = max(v.x for v in bb)
    d = min(v.y for v in bb)
    return Built(objects=[ob], face=(0.0, d, ctx.get("face_z", 0.55) * h), face_radius=min(w * 0.4, 0.4 * h),
                 notes={"glb": ctx["glb"]})
