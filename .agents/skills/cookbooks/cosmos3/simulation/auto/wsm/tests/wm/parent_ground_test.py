import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from cosmos_auto.wm import cli
from cosmos_auto.wm.wds_utils import write_to_tar


class ParentGroundTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.context_path = self.root / "parent_ground" / "context.json"
        self.context_path.parent.mkdir()
        self.archive = self.context_path.parent / "pose.tar"
        self.camera = "camera_front_tele_30fov"
        self.start = 15
        self.end = 35
        frame_count = 50
        self.poses = np.repeat(np.eye(4)[None], frame_count, axis=0)
        self.poses[:, 0, 3] = np.arange(frame_count)
        self.poses[:, 2, 3] = 1.5 + np.linspace(0, 3, frame_count) ** 2
        self.clip = self.poses[self.start : self.end]
        self.metadata = {
            "clip_id": "clip",
            "parent_segment_id": "parent",
            "start_frame": self.start,
            "parent_frame_count": frame_count,
        }
        self.sample = {
            "__key__": "parent",
            **{f"{index:06d}.pose.{self.camera}.npy": pose for index, pose in enumerate(self.poses)},
        }

    def load_context(self, clip_id="clip"):
        self.context_path.write_text(json.dumps(self.metadata), encoding="utf-8")
        write_to_tar(self.sample, self.archive)
        return cli._load_parent_ground_context(self.root, clip_id)

    def reference_planes(self, poses):
        return cli.precompute_ground_planes(poses, poses[0], smooth_window=cli._BELOW_LEVEL_SMOOTH_WINDOW)

    def assert_planes_equal(self, actual, expected):
        self.assertEqual(len(actual), len(expected))
        for field in ("normal", "ground_point"):
            np.testing.assert_array_equal([plane[field] for plane in actual], [plane[field] for plane in expected])

    def test_exact_window_matches_full_parent_planes(self):
        context = self.load_context()
        expected = self.reference_planes(self.poses)[self.start : self.end]
        legacy = self.reference_planes(self.clip)
        self.assertFalse(np.allclose(expected[0]["ground_point"], legacy[0]["ground_point"]))
        self.assert_planes_equal(cli._compute_clip_ground_planes(self.clip, self.camera, context), expected)

    def test_no_context_preserves_clip_only_planes(self):
        context = cli._load_parent_ground_context(self.root, "clip")
        self.assertIsNone(context)
        self.assert_planes_equal(
            cli._compute_clip_ground_planes(self.clip, self.camera, context), self.reference_planes(self.clip)
        )

    def test_rejects_context_for_another_clip(self):
        with self.assertRaisesRegex(ValueError, "clip ID"):
            self.load_context(clip_id="another-clip")

    def test_rejects_missing_parent_archive(self):
        self.context_path.write_text(json.dumps(self.metadata), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "requires both"):
            cli._load_parent_ground_context(self.root, "clip")

    def test_rejects_missing_context(self):
        write_to_tar(self.sample, self.archive)
        with self.assertRaisesRegex(ValueError, "requires both"):
            cli._load_parent_ground_context(self.root, "clip")

    def test_rejects_archive_for_another_parent(self):
        self.metadata["parent_segment_id"] = "another-parent"
        with self.assertRaisesRegex(ValueError, "another segment"):
            self.load_context()

    def test_rejects_misaligned_poses(self):
        self.metadata["start_frame"] += 1
        context = self.load_context()
        with self.assertRaisesRegex(ValueError, "do not match"):
            cli._compute_clip_ground_planes(self.clip, self.camera, context)

    def test_rejects_incomplete_parent_timeline(self):
        del self.sample[f"000001.pose.{self.camera}.npy"]
        context = self.load_context()
        with self.assertRaisesRegex(ValueError, "full timeline"):
            cli._compute_clip_ground_planes(self.clip, self.camera, context)

    def test_rejects_excessive_declared_frame_count(self):
        self.metadata["parent_frame_count"] = 10**12
        context = self.load_context()
        with self.assertRaisesRegex(ValueError, "full timeline"):
            cli._compute_clip_ground_planes(self.clip, self.camera, context)
