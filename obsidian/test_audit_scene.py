import unittest

import manifold3d as md

from audit_scene import compare, overlap


class AuditTests(unittest.TestCase):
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
