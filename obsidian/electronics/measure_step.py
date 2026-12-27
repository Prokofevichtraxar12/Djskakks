"""Measure vendor solids independently of any airframe, using millimetres at the CAD boundary."""
import argparse
import csv
import hashlib
import sys
from pathlib import Path

import cadquery as cq
import numpy as np

FILES = {
    "ROCK 5B v1.42 (2022)": "f16b989de6191974b6a29ced65786dc2a36eef2d2675ed2c6416e7bde66ae386",
    "ROCK 5B v1.42 (2023)": "4d63c4975b93437f5f85d5efa06bb981833936888be392821afd88308ff827e6",
    "Pixhawk 6C Mini B": "263aac8877618fac69aae58ddf8c53fa8b326134b2f6e2d7b97f75bbfcce82ea",
    "ROCK 5B v1.46": "c00b70fe8604201912d3c388c37acac09adad2b91d270b8e8d83db9cdddf29e1",
}


def bounds(model):
    b = model.BoundingBox()
    return np.array([b.xlen, b.ylen, b.zlen]) / 1000


def measure(path):
    # Non-solid drawing entities can enlarge the document box. Do not count
    # those entities as part of the physical assembly.
    model = cq.importers.importStep(str(path)).val()
    solids = model.Solids()
    if not solids:
        raise ValueError(f"STEP contains no solids: {path}")
    physical = cq.Compound.makeCompound(solids)
    document_box = bounds(model)
    solid_box = bounds(physical)
    vertices, _ = physical.tessellate(0.01, 0.1)
    mesh_box = np.ptp([v.toTuple() for v in vertices], axis=0) / 1000
    if not np.all(np.isfinite([document_box, solid_box, mesh_box])) or np.any(solid_box <= 0):
        raise ValueError(f"Invalid extents: {path}")
    return len(solids), document_box, solid_box, mesh_box


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("files", type=Path, nargs=len(FILES), help="Unpacked STEP files, in any order")
    args = parser.parse_args()
    paths = {hashlib.sha256(p.read_bytes()).hexdigest(): p for p in args.files}
    if set(paths) != set(FILES.values()):
        parser.error("Expected the documented reference files; check revision and SHA-256")
    output = csv.writer(sys.stdout, lineterminator="\n")
    output.writerow(["source", "solids", "axis", "document_m", "solid_m",
                     "mesh_m", "solid_mesh_delta_m", "source_sha256"])
    for name, sha in FILES.items():
        count, doc, solid, mesh = measure(paths[sha])
        for axis, d, s, m in zip("XYZ", doc, solid, mesh):
            output.writerow([name, count, axis, *(f"{n:.9f}" for n in (d, s, m, abs(s-m))), sha])


if __name__ == "__main__":
    main()
