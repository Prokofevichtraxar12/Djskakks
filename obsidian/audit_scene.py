"""Read-only static audit of the whole illustration, including swept cable curves."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path

import bpy
import bmesh
import manifold3d as md
import numpy as np

from verify import ROOT, manifold, snapshot, volume

REGRESSION = {
    ("Battery placeholder", "Graphite.002"),
    ("Cable.012", "ROCK 5B PCB"),
    ("Cable.013", "ROCK 5B PCB"),
    ("Cable.012", "Cylinder.033"),
    ("Cable.012", "Cylinder.034"),
    ("Cable.013", "Cylinder.036"),
    ("Cable.013", "Cylinder.037"),
}


def overlap(first, second):
    """Only disjoint bounding boxes can be rejected without a boolean."""
    a, b = first.bounding_box(), second.bounding_box()
    if any(a[i + 3] <= b[i] or b[i + 3] <= a[i] for i in range(3)):
        return 0.0
    common = first ^ second
    value = common.volume()
    if common.status() != md.Error.NoError or not np.isfinite(value) or value < 0:
        raise ValueError(f"Invalid boolean: {common.status()}, volume={value}")
    return value


def blender_overlap(first, second, graph):
    modifier = first.modifiers.new("Cross-check", "BOOLEAN")
    try:
        modifier.object = second
        modifier.operation = "INTERSECT"
        modifier.solver = "EXACT"
        bpy.context.view_layer.update()
        return volume(first, graph)
    finally:
        first.modifiers.remove(modifier)


def compare(first, second):
    if not all(np.isfinite(x) and x >= 0 for x in (first, second)):
        raise ValueError("Invalid volume")
    if max(first, second) == 0:
        return 0.0, "EMPTY"
    delta = abs(first - second) / max(first, second)
    return delta, "DISAGREE" if delta > 0.10 else "REVIEW"


def check_reserves(snapshots, solids, graph):
    """Require every space claim to be clear, even for same-group pairs."""
    reserves = {o.name for o in bpy.data.collections["09 Rib space - NOT structure"].objects}
    if reserves != {f"Rib space {i}" for i in range(1, 5)} or not reserves <= snapshots.keys():
        raise ValueError("Incomplete rib space group")
    bounds = {}
    for name, obj in snapshots.items():
        points = np.array([v.co[:] for v in obj.data.vertices])
        bounds[name] = points.min(axis=0), points.max(axis=0)
    checked = exact = 0
    for a, b in combinations(snapshots, 2):
        if a not in reserves and b not in reserves:
            continue
        checked += 1
        lo, hi = bounds[a]
        other_lo, other_hi = bounds[b]
        second = 0.0
        if not (np.any(hi < other_lo) or np.any(other_hi < lo)):
            second = blender_overlap(snapshots[a], snapshots[b], graph)
            exact += 1
        if compare(overlap(solids[a], solids[b]), second)[1] != "EMPTY":
            raise ValueError(f"Obstructed rib space: {a} / {b}")
    return {"pairs": checked, "blender_exact": exact, "separate_bounds": checked - exact}


def load_geometry():
    scene_file = ROOT / "Obsidian.blend"
    bpy.ops.wm.open_mainfile(filepath=str(scene_file), use_scripts=False)
    scene = bpy.context.scene
    layer = bpy.context.view_layer
    layer.layer_collection.children["01 Covers"].hide_viewport = False
    sources = sorted((o for o in scene.objects if o.type in {"MESH", "CURVE"}), key=lambda o: o.name)
    cables = [o for o in sources if o.type == "CURVE"]
    if not cables or not any(o.type == "MESH" for o in sources):
        raise ValueError("Missing geometry or wiring")
    # The display curves have open ends. Cap them only in memory for volume tests.
    for o in cables:
        o.data.use_fill_caps = True
    layer.update()
    graph = bpy.context.evaluated_depsgraph_get()
    snapshots = {o.name: snapshot(o.name, graph) for o in sources}
    # Blender emits separate vertices on end caps. Join co-located seams, never
    # bridge a missing segment or modify a source mesh.
    for obj in cables:
        mesh = snapshots[obj.name].data
        bm = bmesh.new()
        try:
            bm.from_mesh(mesh)
            bmesh.ops.remove_doubles(bm, verts=list(bm.verts), dist=1e-7)
            bmesh.ops.recalc_face_normals(bm, faces=list(bm.faces))
            if not all(e.is_manifold for e in bm.edges):
                raise ValueError(f"Unclosed curve: {obj.name}")
            bm.to_mesh(mesh)
        finally:
            bm.free()
    solids = {name: manifold(obj) for name, obj in snapshots.items()}
    layer.update()
    return sources, snapshots, solids, graph


def run(output):
    scene_file = ROOT / "Obsidian.blend"
    sources, snapshots, solids, graph = load_geometry()
    scene = bpy.context.scene
    cables = [o for o in sources if o.type == "CURVE"]
    reserve_checks = check_reserves(snapshots, solids, graph)
    for a, b in sorted(REGRESSION):
        first = overlap(solids[a], solids[b])
        second = blender_overlap(snapshots[a], snapshots[b], graph)
        if compare(first, second)[1] != "EMPTY":
            raise ValueError(f"Regression: {a} / {b}: {first}, {second}")
    output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    groups = Counter()
    with (output / "review.csv").open("w", newline="", encoding="utf-8") as fp:
        writer = csv.writer(fp, lineterminator="\n")
        writer.writerow(["group_a", "object_a", "group_b", "object_b",
                         "manifold_fraction", "blender_fraction", "relative_difference", "status"])
        for a, b in combinations(sources, 2):
            counts["pairs"] += 1
            x, y = solids[a.name], solids[b.name]
            value = overlap(x, y)
            if value == 0:
                continue
            ga, gb = a.users_collection[0].name, b.users_collection[0].name
            groups[" / ".join(sorted([ga, gb]))] += 1
            if "CURVE" in (a.type, b.type):
                counts["with_curve"] += 1
            first = value / min(x.volume(), y.volume())
            try:
                second = blender_overlap(snapshots[a.name], snapshots[b.name], graph)
                second /= min(x.volume(), y.volume())
                delta, status = compare(first, second)
            except ValueError as error:
                print(a.name, b.name, error)
                second, delta, status = None, None, "INVALID"
            counts[status] += 1
            writer.writerow([ga, a.name, gb, b.name, first, second, delta, status])
    if counts["pairs"] != math.comb(len(sources), 2):
        raise RuntimeError("Incomplete pair coverage")
    summary = {
        "blend_sha256": hashlib.sha256(scene_file.read_bytes()).hexdigest(),
        "units": scene.unit_settings.system,
        "meshes": len(sources) - len(cables),
        "curves_capped_for_analysis": len(cables),
        "counts": counts,
        "positive_by_group": groups,
        "positive_total": sum(groups.values()),
        "regression_pairs_clear_both": len(REGRESSION),
        "rib_space_checks": reserve_checks,
        "print_inputs_at_root": sorted(p.name for p in ROOT.iterdir()
                                       if p.suffix.lower() in {".3mf", ".stl", ".step", ".stp"}),
        "flight_description_present": (ROOT / "Obsidian.xml").is_file(),
    }
    report = json.dumps(summary, indent=2, ensure_ascii=False)
    (output / "audit.json").write_text(report + "\n", encoding="utf-8")
    print(report)
    return bool(groups)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    if run(parser.parse_args().output):
        raise SystemExit(2)  # Review required, not an automatic verdict on every overlap.
