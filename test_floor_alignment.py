"""Floor alignment tests with synthetic data, no model or GPU required."""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from floor_alignment import fit_floor, floor_transform


class FloorAlignmentTests(unittest.TestCase):
    def setUp(self):
        self.poses = np.repeat(np.eye(4)[None], 3, axis=0)
        self.poses[:, 0, 3] = [0, 0.1, 0.2]
        x, z = np.meshgrid(np.linspace(-1, 1, 96), np.linspace(3, 1, 80))
        self.floor = np.stack((x, np.ones_like(x), z), axis=-1)
        self.points = self.floor[None] + self.poses[:, None, None, :3, 3]

    def test_tilted_floor_below_table(self):
        for degrees in [(0, 0, 0), (33, 0, -11), (-20, 5, 10)]:
            with self.subTest(degrees=degrees):
                rotation = Rotation.from_euler("xyz", degrees, degrees=True).as_matrix()
                points = self.points @ rotation.T
                # More than half the image is a parallel raised surface.
                points[:, :48] -= 0.4 * rotation[:, 1]
                points[:, -4:] = np.nan
                up, height = fit_floor(points, self.poses)
                np.testing.assert_allclose(up, -rotation[:, 1], atol=1e-6)
                origin = np.array([2, -0.3, 1.2])
                transform = floor_transform(up, height, origin)
                gltf = (self.floor @ rotation.T) * [1, -1, -1] + origin
                leveled = gltf @ transform[:3, :3].T + transform[:3, 3]
                np.testing.assert_allclose(leveled[..., 1], 0, atol=1e-6)
                self.assertAlmostEqual(np.linalg.det(transform[:3, :3]), 1)
                self.assertGreater(
                    (transform[:3, :3] @ origin + transform[:3, 3])[1], 0
                )

    def test_no_floor(self):
        wall = self.points[..., [0, 2, 1]]
        self.assertIsNone(fit_floor(wall, self.poses))
        self.assertIsNone(fit_floor(np.zeros_like(wall), self.poses))
        self.assertIsNone(fit_floor(self.points[:1], self.poses[:1]))


if __name__ == "__main__":
    unittest.main()
