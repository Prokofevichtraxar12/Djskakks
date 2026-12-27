"""Standalone nominal envelopes, not mounting drawings. See README for sources."""
import argparse
import csv
import math
from pathlib import Path

import cadquery as cq
import numpy as np

from measure_step import FILES, measure

HERE = Path(__file__).resolve().parent


def dimensions():
    # Keep historical documents separate from the selected v1.46 board.
    by_source = {name: {} for name in FILES}
    with (HERE / "step.csv").open(encoding="utf-8") as stream:
        for row in csv.DictReader(stream):
            source, axis = row["source"], row["axis"]
            if row["source_sha256"] != FILES[source] or axis in by_source[source]:
                raise ValueError("Wrong STEP revision or duplicate axis")
            by_source[source][axis] = float(row["document_m"])
    for label, source in [
        ("rock5b-2022-document", "ROCK 5B v1.42 (2022)"),
        ("rock5b-2023-document", "ROCK 5B v1.42 (2023)"),
        ("pixhawk-6c-mini-b", "Pixhawk 6C Mini B"),
        ("rock5b-v146-document", "ROCK 5B v1.46"),
    ]:
        yield label, tuple(by_source[source][axis] for axis in "XYZ")
    yield "towerpro-mg90s-nominal", (.0228, .0122, .0285)
    yield "speedybee-ox32-55a", (.0409, .0449, .008)
    yield "radxa-camera-4k-csi-pcb-only", (.032, .032, .0016)
    yield "akk-alpha-10-80ch-case", (.068, .036, .015)
    # Reference variant only: PAL/NTSC does not identify a particular enclosure.
    yield "hdmi2av-mini-191230a-reference", (.066, .055, .020)
    yield "pixhawk-6c-mini-a-current", (.0543, .039, .0175)
    yield "holybro-pm02-v3", (.025, .025, .010)
    yield "pololu-d36v50f12", (.0254, .0254, .0095)
    yield "pololu-d24v50f5", (.0178, .0203, .0088)


def verify(path, expected):
    count, doc, solid, mesh = measure(path)
    model = cq.importers.importStep(str(path)).val()
    if count != 1 or not model.isValid():
        raise ValueError(f"Invalid envelope: {path}")
    # CAD kernel extents and tessellated vertex spans must both match the input.
    for result in (doc, solid, mesh):
        np.testing.assert_allclose(result, expected, rtol=0, atol=1e-9)
    np.testing.assert_allclose(model.Volume() / 1e9, math.prod(expected), rtol=1e-8, atol=0)
    return doc, mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Regenerate STEP files before checking")
    args = parser.parse_args()
    folder = HERE / "envelopes"
    rows = []
    for label, expected in dimensions():
        path = folder / f"{label}.step"
        if not all(math.isfinite(v) and v > 0 for v in expected):
            raise ValueError(label)
        if args.write:
            folder.mkdir(exist_ok=True)
            box = cq.Workplane("XY").box(*(v * 1000 for v in expected), centered=(True, True, False))
            cq.exporters.export(box, str(path))
        doc, mesh = verify(path, expected)
        for axis, a, b, c in zip("XYZ", expected, doc, mesh):
            rows.append([label, axis, *(f"{v:.9f}" for v in (a, b, c))])
        print(f"{label}: envelope only, round trip OK")
    if args.write:
        # No verified receiver height: export only its planar outline.
        outline = cq.Workplane("XY").rect(18.4, 10.4)
        cq.exporters.export(outline, str(folder / "speedybee-nano-2g4rx.dxf"))
        with (folder / "checks.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["name", "axis", "reference_m", "step_m", "mesh_m"])
            writer.writerows(rows)
    else:
        with (folder / "checks.csv").open(encoding="utf-8") as stream:
            if list(csv.reader(stream))[1:] != rows:
                raise ValueError("Stale envelope report")
    profile = cq.importers.importDXF(str(folder / "speedybee-nano-2g4rx.dxf")).val()
    box = profile.BoundingBox()
    np.testing.assert_allclose([box.xlen, box.ylen, profile.Area()], [18.4, 10.4, 18.4 * 10.4])


if __name__ == "__main__":
    main()
