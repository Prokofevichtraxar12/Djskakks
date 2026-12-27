"""Extract reference positions from the illustration; never set the scene's scale."""
import hashlib
import json
from pathlib import Path

import bpy
import numpy as np

HERE = Path(__file__).resolve().parent
scene = HERE.parent / "Obsidian.blend"
bpy.ops.wm.open_mainfile(filepath=str(scene), use_scripts=False)
objects = bpy.data.objects
scale = 0.100 / objects["ROCK 5B PCB"].dimensions.x
anchors = {}
for name in ("ROCK 5B PCB", "Pixhawk 6C Mini case", "Rock", "Servo placeholder"):
    obj = objects[name]
    corners = np.asarray(obj.bound_box)
    vertices = np.array([v.co[:] for v in obj.data.vertices])
    center = (vertices.max(axis=0) + vertices.min(axis=0)) / 2
    np.testing.assert_allclose(center, corners.mean(axis=0), atol=1e-6)
    transform = np.array(obj.matrix_world)
    anchors[name] = {
        "center_m": ((transform @ np.r_[center, 1])[:3] * scale).tolist(),
        "rotation": transform[:3, :3].tolist(),
    }
report = {"scene_sha256": hashlib.sha256(scene.read_bytes()).hexdigest(),
          "assumed_m_per_unit": scale, "anchors": anchors}
(HERE / "anchors.json").write_text(json.dumps(report, indent=2) + "\n")
