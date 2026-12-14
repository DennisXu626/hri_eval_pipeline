import unittest
import xml.etree.ElementTree as ET

import numpy as np

from mujoco_sensors import CV, forward_camera, intrinsics, overlay_xml, stereo_mount, transform


class GeometryTests(unittest.TestCase):
    def test_local_axis_overlay(self):
        xml = """<mujoco><worldbody><body name="torso_link"><geom name="test"/>
        <camera name="robot_head" pos=".1 0 .37" xyaxes="0 -1 0 0 0 1" fovy="75"/>
        </body></worldbody></mujoco>"""
        result = ET.fromstring(overlay_xml(xml))
        head, left, right = result.findall(".//camera")
        self.assertEqual(head.attrib, ET.fromstring(xml).find(".//camera").attrib)
        self.assertEqual(result.find(".//geom").attrib, {"name": "test"})
        self.assertEqual(left.get("xyaxes"), right.get("xyaxes"))
        self.assertEqual(left.get("resolution"), "1280 960")
        for camera, y in ((left, .025), (right, -.025)):
            np.testing.assert_allclose(np.fromstring(camera.get("pos"), sep=" "), [.1, y, .37])

    def test_scale_epipolar_and_reprojection(self):
        k = intrinsics()
        f = 480/np.tan(np.deg2rad(37.5))
        np.testing.assert_allclose(k, [[f, 0, 639.5], [0, f, 479.5], [0, 0, 1]])
        mounts = stereo_mount(np.zeros(3), [1, 0, 0, 0, 1, 0])
        self.assertAlmostEqual(np.linalg.norm(mounts[1][:3, 3]-mounts[0][:3, 3]), .05)
        a = np.deg2rad(8)
        expected = np.array([[1, 0, 0], [0, -np.cos(a), np.sin(a)], [0, -np.sin(a), -np.cos(a)]])
        for z in (.3, .6, 1.2, 2.):
            point = expected @ [.04, .02, z]
            uv = []
            for mount, offset in zip(mounts, (.025, -.025)):
                pose = forward_camera([], mount, ())
                np.testing.assert_allclose(pose[:3, :3], mount[:3, :3] @ np.diag([1, -1, -1]))
                xyz = pose[:3, :3].T @ (point - pose[:3, 3])
                uv.append((k @ xyz)[:2] / xyz[2])
                target = [639.5 + (.04+offset)*f/z, 479.5 + .02*f/z]
                self.assertLess(np.linalg.norm(uv[-1] - target), .5)
            disparity, vertical = uv[0] - uv[1]
            self.assertGreater(disparity, 0)
            self.assertLess(abs(vertical), .5)
            self.assertAlmostEqual(f*.05/disparity, z)

    def test_waist_motion(self):
        mount = transform(np.eye(3), [.1, 0, .37])
        chain = [(np.eye(4), [(0, [0, 0, 1], np.zeros(3), 0.)])]
        t = forward_camera(chain, mount, [np.pi/2])
        np.testing.assert_allclose(t[:3, 3], [0, .1, .37], atol=1e-14)
        np.testing.assert_allclose(t[:3, :3] @ CV, [[0, -1, 0], [1, 0, 0], [0, 0, 1]], atol=1e-14)
