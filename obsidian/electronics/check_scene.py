"""Compare proportions in the illustration against vendor data. No absolute scale inferred."""
import csv
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent


def extents(obj):
    # Camera pose must not change its local dimensions.
    direct = np.array(obj.dimensions)
    vertices = np.array([v.co[:] for v in obj.data.vertices])
    local = np.ptp(vertices, axis=0) * np.abs(obj.scale[:])
    np.testing.assert_allclose(direct, local, atol=1e-6, rtol=1e-6)
    return direct


def main():
    bpy.ops.wm.open_mainfile(filepath=str(HERE.parent / "Obsidian.blend"), use_scripts=False)
    objects = bpy.data.objects
    pcb = extents(objects["ROCK 5B PCB"])
    controller = extents(objects["Pixhawk 6C Mini case"])
    servo = extents(objects["Servo placeholder"])
    camera, = [obj for obj in bpy.data.collections["02 Camera - pitch"].objects
               if obj.type == "MESH" and obj.active_material and obj.active_material.name == "Rock"]
    sensor_board = extents(camera)
    # Use one reference dimension only. The other dimensions remain independent checks.
    scale = 0.100 / pcb[0]
    rows = [
        ("ROCK 5B PCB", "Y", pcb[1], .075, 0),
        ("Old case vs Pixhawk A Current", "X", controller[0], .0543, 0),
        ("Old case vs Pixhawk A Current", "Y", controller[1], .039, 0),
        ("Old case vs Pixhawk A Current", "Z", controller[2], .0175, 0),
        ("Camera 4K PCB", "Y", sensor_board[1], .032, .0002),
        ("Camera 4K PCB", "Z", sensor_board[2], .032, .0002),
        ("Camera 4K PCB", "X", sensor_board[0], .0016, 0),
    ]
    # Compare sorted dimensions, not an assumed mounting orientation.
    with (HERE / "envelopes/checks.csv").open(encoding="utf-8") as stream:
        nominal = sorted(float(row["step_m"]) for row in csv.DictReader(stream)
                         if row["name"] == "towerpro-mg90s-nominal")
    for axis, ref in zip(np.argsort(servo), nominal, strict=True):
        rows.append(("Servo proxy vs MG90S (sorted)", "XYZ"[axis], servo[axis], ref, 0))
    failures = []
    with (HERE / "scene.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream, lineterminator="\n")
        writer.writerow(["proxy", "local_axis", "raw_units", "scaled_m", "reference_m",
                         "drawing_tolerance_m", "relative_error", "review"])
        for name, axis, raw, ref, tol in rows:
            scaled = raw * scale
            error = (scaled - ref) / ref
            outside_drawing = tol and abs(scaled - ref) > tol
            status = "STOP" if outside_drawing or abs(error) > .10 else "REVIEW"
            writer.writerow([name, axis, f"{raw:.6f}", f"{scaled:.9f}", ref, tol or "",
                             f"{error:.6f}", status])
            print(f"{name} {axis}: {error:+.2%} {status}")
            if status == "STOP":
                failures.append(f"{name} {axis}")
    if failures:
        raise SystemExit("Out of range: " + ", ".join(failures))


if __name__ == "__main__":
    main()
