import unittest

import bpy
import manifold3d as md

from audit_scene import ROOT, check_reserves, compare, manifold, overlap, snapshot


class AuditTests(unittest.TestCase):
    def test_reserve_rejects_duplicate_solid(self):
        bpy.ops.wm.open_mainfile(filepath=str(ROOT / "Obsidian.blend"), use_scripts=False)
        graph = bpy.context.evaluated_depsgraph_get()
        objects = {f"Rib space {i}": snapshot(f"Rib space {i}", graph) for i in range(1, 5)}
        objects["Intruder"] = snapshot("Rib space 1", graph)
        bpy.context.view_layer.update()
        solids = {name: manifold(obj) for name, obj in objects.items()}
        with self.assertRaisesRegex(ValueError, "Obstructed rib space: Rib space 1 / Intruder"):
            check_reserves(objects, solids, graph)

    def test_touching_is_not_volume_overlap(self):
        cube = md.Manifold.cube()
        self.assertEqual(overlap(cube, cube.translate((1, 0, 0))), 0)

    def test_nested_solids_do_not_need_crossing_faces(self):
        outer = md.Manifold.cube((3, 3, 3))
        inner = md.Manifold.cube().translate((1, 1, 1))
        self.assertAlmostEqual(overlap(outer, inner), 1)
        self.assertAlmostEqual(overlap(inner, outer), 1)

    def test_hollow_shell_is_not_its_bounding_box(self):
        outer = md.Manifold.cube((5, 5, 5))
        cavity = md.Manifold.cube((3, 3, 3)).translate((1, 1, 1))
        self.assertEqual(overlap(outer - cavity, md.Manifold.cube().translate((2, 2, 2))), 0)

    def test_positive_is_always_reviewed(self):
        self.assertEqual(compare(0, 0), (0, "EMPTY"))
        self.assertEqual(compare(1, 1), (0, "REVIEW"))
        self.assertEqual(compare(9, 10)[1], "REVIEW")
        self.assertEqual(compare(10, 8)[1], "DISAGREE")
        self.assertEqual(compare(1, 0)[1], "DISAGREE")
        with self.assertRaises(ValueError):
            compare(float("nan"), 1)


if __name__ == "__main__":
    unittest.main()
