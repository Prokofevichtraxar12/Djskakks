"""Diagnostic STEP assembly. The UNPLACED group is an inventory row, not a fit."""
import argparse
import hashlib
import json
import math
from itertools import combinations

import cadquery as cq
import numpy as np

from envelopes import HERE, dimensions, verify

PARTS = {
    "rock5b-v146-document": ("ROCK 5B PCB", 0, "SteelBlue"),
    "pixhawk-6c-mini-a-current": ("Pixhawk 6C Mini case", 0, "SlateGray"),
    "towerpro-mg90s-nominal": ("Servo placeholder", 90, "Orange"),
    "radxa-camera-4k-csi-pcb-only": ("Rock", 90, "SeaGreen"),
    "speedybee-ox32-55a": (None, 0, "Gold"),
    "akk-alpha-10-80ch-case": (None, 0, "Gold"),
    "hdmi2av-mini-191230a-reference": (None, 0, "Gold"),
    "holybro-pm02-v3": (None, 0, "OrangeRed"),
    "pololu-d36v50f12": (None, 0, "OrangeRed"),
    "pololu-d24v50f5": (None, 0, "OrangeRed"),
}


def build():
    meta = json.loads((HERE / "anchors.json").read_text())
    if meta["scene_sha256"] != hashlib.sha256((HERE.parent / "Obsidian.blend").read_bytes()).hexdigest():
        raise ValueError("Stale anchors; regenerate from Blender")
    sizes = dict(dimensions())
    linked = cq.Assembly(name="ILLUSTRATION_ONLY")
    inventory = cq.Assembly(name="UNPLACED")
    expected = {}
    for name, (anchor, tilt, color) in PARTS.items():
        path = HERE / "envelopes" / f"{name}.step"
        verify(path, sizes[name])
        shape = cq.importers.importStep(str(path)).val()
        shape = shape.translate(-shape.Center())
        dims = np.array(sizes[name]) * 1000
        if anchor:
            info = meta["anchors"][anchor]
            center = np.array(info["center_m"]) * 1000
            r = np.array(info["rotation"])
            angle = math.degrees(math.atan2(r[0, 2], r[0, 0]))
            np.testing.assert_allclose(r[:, 1], [0, 1, 0], atol=1e-6)
            np.testing.assert_allclose(r.T @ r, np.eye(3), atol=1e-6)
            span = abs(r) @ (dims[::-1] if tilt else dims)
            group = linked
        else:
            # Arbitrary display coordinates outside the reference layout.
            row, column = divmod(len(inventory.children), 3)
            center = np.array([-200 + column*100, 150 + row*80, 0])
            angle, span, group = 0, dims, inventory
        pose = cq.Location(tuple(map(float, center)), (0, 1, 0), float(angle + tilt))
        group.add(shape, loc=pose, name=name, color=cq.Color(color))
        expected[name] = center, span, np.prod(dims)
    return cq.Assembly(name="A3_REVIEW").add(linked).add(inventory), expected


def check(path, expected):
    loaded = cq.Assembly.load(str(path))
    if {child.name for child in loaded.children} != {"ILLUSTRATION_ONLY", "UNPLACED"}:
        raise ValueError("Lost assembly groups")
    parts = {}
    for shape, label, loc, _ in loaded:
        name = label.split("/")[-1]
        group = "ILLUSTRATION_ONLY" if PARTS[name][0] else "UNPLACED"
        if label.split("/")[-2] != group:
            raise ValueError(f"Unexpected group: {label}")
        center, span, volume = expected[name]
        if name in parts or len(shape.Solids()) != 1 or not shape.isValid():
            raise ValueError(f"Invalid part: {name}")
        part = shape.moved(loc)
        points = np.array([v.toTuple() for v in part.Vertices()])
        np.testing.assert_allclose(part.Center().toTuple(), center, atol=1e-5, rtol=0)
        np.testing.assert_allclose(np.ptp(points, axis=0), span, atol=1e-5, rtol=0)
        np.testing.assert_allclose(part.Volume(), volume, rtol=1e-8)
        parts[name] = part
    if parts.keys() != expected.keys():
        raise ValueError("Incomplete STEP")
    for a, b in combinations(parts, 2):
        # Independent sufficient condition: the projected intervals must be
        # separated on at least one world axis. Otherwise require manual review.
        ca, sa, _ = expected[a]
        cb, sb, _ = expected[b]
        separated = np.any(np.abs(ca - cb) > (sa + sb) / 2)
        common = parts[a].intersect(parts[b]).Volume()
        if not separated or not math.isfinite(common) or common != 0:
            raise ValueError(f"Envelope separation not established: {a}, {b}")
    print(f"{len(parts)} envelopes, {math.comb(len(parts), 2)} pairs. No shell or mounting check.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    assembly, reference = build()
    target = HERE / "A3-review.step"
    if args.write:
        assembly.export(str(target))
    check(target, reference)
