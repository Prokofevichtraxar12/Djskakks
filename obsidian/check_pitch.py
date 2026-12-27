"""Discrete geometric poses of the camera illustration, not servo or flight dynamics."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix, Vector

from audit_scene import ROOT, blender_overlap, compare, load_geometry, overlap
from verify import manifold, snapshot


def run(path):
    sources, copies, solids, graph = load_geometry()
    pivot = bpy.data.objects["Camera pitch - visual only"]
    moving = [o for o in sources if o.parent == pivot]
    fixed = [o.name for o in sources if o.parent != pivot]
    if not {"Cylinder.010", "Cylinder.009", "Rock"} <= {o.name for o in moving}:
        raise ValueError("Incomplete moving assembly")
    if not {"Servo placeholder", "Solid side shroud", "Cable"} <= set(fixed):
        raise ValueError("Incomplete stationary assembly")
    original = pivot.rotation_euler.y
    path.mkdir(parents=True, exist_ok=True)
    report = {"sha256": hashlib.sha256((ROOT / "Obsidian.blend").read_bytes()).hexdigest(),
              "moving": len(moving), "fixed": len(fixed), "poses": []}
    with (path / "pitch.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["pose", "pitch_rad", "moving", "fixed", "manifold_fraction",
                         "blender_fraction", "relative_difference", "status"])
        for i, angle in enumerate([original, *np.linspace(-math.pi / 2, 0, 7)]):
            pose = "saved" if not i else f"sample-{i}"
            pivot.rotation_euler.y = angle
            bpy.context.view_layer.update()
            # Optical direction from the actual lens centres, not the commanded angle.
            def center(name):
                obj = bpy.data.objects[name]
                return obj.matrix_world @ ((Vector(obj.bound_box[0]) + Vector(obj.bound_box[6])) / 2)

            direction = (center("Cylinder.009") - center("Cylinder.004")).normalized()
            expected = Matrix.Rotation(angle, 3, "Y") @ Vector((-1, 0, 0))
            np.testing.assert_allclose(direction[:], expected[:], atol=1e-5, rtol=0)
            contacts = set()
            for obj in moving:
                current = snapshot(obj.name, graph)
                bpy.context.view_layer.update()
                solid = manifold(current)
                for name in fixed:
                    value = overlap(solid, solids[name])
                    if not value:
                        continue
                    other = blender_overlap(current, copies[name], graph)
                    delta, status = compare(value, other)
                    scale = min(solid.volume(), solids[name].volume())
                    writer.writerow([pose, angle, obj.name, name, value / scale,
                                     other / scale, delta, status])
                    if status != "REVIEW":
                        raise ValueError(f"{pose}: inconsistent overlap {obj.name} / {name}")
                    contacts.add((obj.name, name))
                mesh = current.data
                bpy.data.objects.remove(current, do_unlink=True)
                bpy.data.meshes.remove(mesh)
            if not i:
                baseline = contacts
            report["poses"].append({"pose": pose, "pitch_rad": angle, "pairs": len(moving)*len(fixed),
                                    "contacts": len(contacts), "new_vs_saved": sorted(contacts - baseline)})
    (path / "pitch.json").write_text(json.dumps(report, indent=2) + "\n")
    print(report)
    return any(row["contacts"] for row in report["poses"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    if run(parser.parse_args().output):
        raise SystemExit(2)
