"""Check mesh topology and static overlaps in the illustration, not airworthiness."""
import csv
from itertools import combinations, product
from pathlib import Path

import bpy
import bmesh  # Registered by bpy at import time.
import manifold3d as md
import numpy as np
import shapely
import trimesh

ROOT = Path(__file__).resolve().parent
PAIRS = {
    "ROCK 5B PCB": "Solid lid",
    "Pixhawk 6C Mini case": "Solid lid",
    "Battery placeholder": "Solid lid",
    "Servo placeholder": "Solid side shroud",
}
ELECTRONICS = ("02 Camera - pitch", "04 ROCK 5B", "05 Pixhawk 6C Mini", "06 Battery placeholder")


def snapshot(name, graph):
    source = bpy.data.objects[name]
    mesh = bpy.data.meshes.new_from_object(source.evaluated_get(graph))
    mesh.transform(source.matrix_world)
    obj = bpy.data.objects.new("Check " + name, mesh)
    bpy.context.scene.collection.objects.link(obj)
    return obj


def manifold(obj):
    mesh = obj.data
    mesh.calc_loop_triangles()
    solid = md.Manifold(md.Mesh(
        np.array([v.co[:] for v in mesh.vertices], np.float32),
        np.array([t.vertices[:] for t in mesh.loop_triangles], np.uint32),
    ))
    if solid.status() != md.Error.NoError or not solid.volume() > 0:
        raise ValueError(f"Invalid solid: {obj.name}")
    return solid


def volume(obj, graph):
    bm = bmesh.new()
    try:
        bm.from_mesh(obj.evaluated_get(graph).data)
        if not all(e.is_manifold for e in bm.edges):
            raise ValueError(f"Open mesh: {obj.name}")
        return bm.calc_volume()
    finally:
        bm.free()


def measure(part, cover, graph):
    a, b = snapshot(part, graph), snapshot(cover, graph)
    bpy.context.view_layer.update()
    solid = manifold(a)
    first = (solid ^ manifold(b)).volume() / solid.volume()
    original = volume(a, graph)
    if original <= 0:
        raise ValueError(f"Invalid source volume for {part}")
    modifier = a.modifiers.new("Intersection", "BOOLEAN")
    modifier.operation = "INTERSECT"
    modifier.solver = "EXACT"
    modifier.object = b
    bpy.context.view_layer.update()
    second = volume(a, graph) / original
    return first, second


def planar_cut(mesh, height):
    segments = trimesh.intersections.mesh_plane(mesh, [0, 0, 1], [0, 0, height])
    # Preserve nested holes. Unioning polygonized faces would fill every cavity.
    lines = shapely.linestrings(segments[:, :, :2].round(9))
    return shapely.build_area(shapely.multilinestrings(lines))


def check_sections(a, b, part):
    def mesh(solid):
        data = solid.to_mesh()
        return trimesh.Trimesh(data.vert_properties[:, :3], data.tri_verts, process=False)

    first, second = mesh(a), mesh(b)
    low, high = first.bounds[:, 2]
    samples = 41
    for fraction in (np.arange(samples) + 0.5) / samples:
        z = low + fraction * (high - low)
        cross, shell = a.slice(z), b.slice(z)
        polygon, outline = planar_cut(first, z), planar_cut(second, z)
        for cut, shape in [(cross, polygon), (shell, outline)]:
            if cut.area() <= 0 or shape.is_empty or not shape.is_valid:
                raise ValueError(f"Invalid section: {part}, z={z}")
            if not np.isclose(cut.area(), shape.area, rtol=1e-5, atol=1e-10):
                raise ValueError(f"Section area disagreement: {part}, z={z}")
        if (cross ^ shell).area() != 0 or polygon.intersection(outline).area != 0:
            raise ValueError(f"Section overlap: {part}, z={z}")
    return samples


def check_groups(solids):
    groups = []
    for name in ("01 Covers", *ELECTRONICS):
        group = [obj.name for obj in bpy.data.collections[name].objects if obj.type == "MESH"]
        if not group:
            raise ValueError(f"No meshes in {name}")
        groups.append(group)
    groups[0].append("Obsidian")  # Lower half in the body collection.
    checked = 0
    for left, right in combinations(groups, 2):
        for a, b in product(left, right):
            common = solids[a] ^ solids[b]
            overlap = common.volume()
            if common.status() != md.Error.NoError or overlap != 0:
                raise ValueError(f"Unexpected intersection: {a} / {b} ({overlap})")
            checked += 1
    return checked


def verify():
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "Obsidian.blend"), use_scripts=False)
    bpy.context.view_layer.layer_collection.children["01 Covers"].hide_viewport = False
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    sources = [obj for obj in bpy.context.scene.objects if obj.type == "MESH"]
    solids = {o.name: manifold(snapshot(o.name, graph)) for o in sources}
    print(f"Valid solid meshes: {len(solids)}")
    sections = 0
    with (ROOT / "intersections.csv").open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if [row["visual proxy"] for row in rows] != list(PAIRS):
        raise ValueError("Incomplete or reordered reference data")
    for row in rows:
        part = row["visual proxy"]
        cover = PAIRS[part]
        a, b = measure(part, cover, graph)
        print(f"{part} / {cover}: Manifold {a:.6%}, Blender {b:.6%}")
        if a != 0 or b != 0:
            raise ValueError(f"Nonzero volume: {part} / {cover}")
        if row["comparison solid"] != cover.lower() or row["status"] != "NO_OVERLAP":
            raise ValueError(f"Invalid report: {part}")
        if (float(row["Manifold3D_intersection_fraction"]), float(row["Blender_Exact_intersection_fraction"])) != (a, b):
            raise ValueError(f"Stale report: {part}")
        sections += check_sections(solids[part], solids[cover], part)
    print(f"Sections without overlap: {sections}")
    print(f"Static cross-group mesh pairs without overlap: {check_groups(solids)}")
    print("Static illustration checks passed. Print and flight readiness NOT tested.")


if __name__ == "__main__":
    verify()
