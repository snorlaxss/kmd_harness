import unittest
from types import SimpleNamespace

import numpy as np

from work_area_prefilter import outside_masks


class WorkspaceDepthTest(unittest.TestCase):
    def setUp(self):
        self.mask = np.ones((10, 10), dtype=bool)
        self.camera = SimpleNamespace(fx=100, fy=100, cx=5, cy=5, width=10, height=10)
        self.bounds = dict(x_min=.35, x_max=.7, y_min=-.25, y_max=.25, z_min=.6, z_max=.7)
        self.tf = np.eye(4)
        self.tf[0, 3] = .5

    def classify(self, depth, tf):
        return outside_masks([self.mask], depth, .001, self.camera, tf, self.bounds, .05)

    def test_only_separated_cloud_is_removed(self):
        depth = np.full(self.mask.shape, 650)
        self.assertFalse(self.classify(depth, self.tf))
        depth[:] = 730
        self.assertFalse(self.classify(depth, self.tf))
        depth[:] = 900
        self.assertEqual(self.classify(depth, self.tf), {0})
        depth[5, 5] = 650
        self.assertFalse(self.classify(depth, self.tf))

    def test_missing_depth_or_transform_passes_to_pose_estimation(self):
        depth = np.full(self.mask.shape, 900)
        self.assertFalse(self.classify(depth, None))
        depth[:2] = 0
        self.assertFalse(self.classify(depth, self.tf))
