"""Reproduce the four recorded visual-model collisions. Not an airworthiness test."""
import csv
from math import isclose
from pathlib import Path

import bpy
import bmesh  # Registered by bpy at import time.
import manifold3d as md
import numpy as np

ROOT = Path(__file__).resolve().parent
PAIRS = {
    "ROCK 5B PCB": "Solid lid",
    "Pixhawk 6C Mini case": "Solid lid",
    "Battery placeholder": "Solid lid",
    "Servo placeholder": "Solid side shroud",
}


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
    modifier = a.modifiers.new("Intersection", "BOOLEAN")
    modifier.operation = "INTERSECT"
    modifier.solver = "EXACT"
    modifier.object = b
    bpy.context.view_layer.update()
    second = volume(a, graph) / original
    return first, second


def verify():
    bpy.ops.wm.open_mainfile(filepath=str(ROOT / "Obsidian.blend"), use_scripts=False)
    bpy.context.view_layer.layer_collection.children["01 Covers"].hide_viewport = False
    bpy.context.view_layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    with (ROOT / "intersections.csv").open(encoding="utf-8", newline="") as fp:
        rows = list(csv.DictReader(fp))
    if [row["visual proxy"] for row in rows] != list(PAIRS):
        raise ValueError("Incomplete or reordered reference data")
    for row in rows:
        part = row["visual proxy"]
        cover = PAIRS[part]
        a, b = measure(part, cover, graph)
        print(f"{part} / {cover}: Manifold {a:.6%}, Blender {b:.6%}")
        if not isclose(a, b, rel_tol=1e-6):
            raise ValueError(f"Solvers disagree: {part}")
        expected = [row[f"{name}_intersection_fraction"] for name in ("Manifold3D", "Blender_Exact")]
        if not all(isclose(x, float(y), abs_tol=1e-7) for x, y in zip((a, b), expected)):
            raise ValueError(f"Reference changed: {part}")
        if row["comparison solid"] != cover.lower() or row["status"] != "STOP" or min(a, b) <= 0:
            raise ValueError(f"Invalid reference status: {part}")
    print("Reference reproduced. ASSEMBLY STATUS: STOP.")


if __name__ == "__main__":
    verify()
