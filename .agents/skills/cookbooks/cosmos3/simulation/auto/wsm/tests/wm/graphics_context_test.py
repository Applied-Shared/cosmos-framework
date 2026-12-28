import os
import unittest

import numpy as np

from cosmos_auto.wm.graphics_utils import Polygon2D, render_geometries


@unittest.skipUnless(os.environ.get("RUN_GPU_TESTS") == "1", "requires an EGL GPU")
class GraphicsContextTest(unittest.TestCase):
    def test_cached_render_survives_resolution_switch(self):
        def frame(width, height):
            polygon = Polygon2D(
                [
                    (width * 0.65, height * 0.15, 10),
                    (width * 0.85, height * 0.15, 10),
                    (width * 0.85, height * 0.65, 10),
                    (width * 0.65, height * 0.65, 10),
                ],
                (1.0, 0.3, 0.0),
            )
            return render_geometries([polygon], height, width, 200, depth_gradient=False)

        expected = frame(3840, 2160)
        self.assertTrue(expected.any(), "Reference frame must contain the test geometry")
        self.assertTrue(frame(1920, 1536).any(), "The smaller frame must contain the test geometry")
        reused = frame(3840, 2160)
        differing_pixels = np.count_nonzero(np.any(expected != reused, axis=-1))
        self.assertEqual(differing_pixels, 0)
