"""Test the nominal MG90S box at the old proxy's centre, without editing the scene."""
import csv
import sys
from pathlib import Path

import bpy
from mathutils import Vector

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from audit_scene import blender_overlap, compare, load_geometry, overlap
from verify import manifold, snapshot


def trial():
    sources, copies, solids, graph = load_geometry()
    with (HERE / "envelopes/checks.csv").open(encoding="utf-8") as stream:
        dims = {row["axis"]: float(row["step_m"]) for row in csv.DictReader(stream)
                if row["name"] == "towerpro-mg90s-nominal"}
    servo = bpy.data.objects["Servo placeholder"]
    scale = .100 / bpy.data.objects["ROCK 5B PCB"].dimensions.x
    center = servo.matrix_world @ ((Vector(servo.bound_box[0]) + Vector(servo.bound_box[6])) / 2)
    bpy.ops.mesh.primitive_cube_add(size=1, location=center)
    cube = bpy.context.object
    cube.dimensions = tuple(dims[axis] / scale for axis in "ZYX")
    bpy.context.view_layer.update()
    test = snapshot(cube.name, graph)
    body = manifold(test)
    bpy.context.view_layer.update()
    rows = []
    for other in sources:
        if other == servo:
            continue
        first = overlap(body, solids[other.name])
        if not first:
            continue
        second = blender_overlap(test, copies[other.name], graph)
        delta, status = compare(first, second)
        if status != "REVIEW":
            raise ValueError(f"Methods disagree for {other.name}")
        rows.append([other.name, first/body.volume(), second/body.volume(), delta])
    with (HERE / "servo_trial.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["other", "fraction_manifold", "fraction_blender", "relative_difference"])
        writer.writerows(rows)
    print(f"MG90S trial: {len(rows)} overlaps among {len(sources)-1} pairs")
    return bool(rows)


if __name__ == "__main__" and trial():
    raise SystemExit(2)
