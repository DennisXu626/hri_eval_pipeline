"""Evaluator-only stereo diagnostics. Private masks never enter the RPC."""
from contextlib import contextmanager
import json
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
from PIL import Image

from c2_worker import cad_depth, stereo_depth, stereo_pixels, stereo_sgbm
from c3_mujoco import C3MuJoCo, NEUTRAL_ARM
from c3_vision_client import frame, public_packet, unframe
from c3_vision_server import packet
from c3_tracking import geometry
from c3b_live_validate import ARCHIVE, PUBLIC, fixture, truth_pose
from hardware_contracts import HEAD, HEIGHT, WIDTH
from perception import robot_masks


def visibility(env):
    """Evaluator only. Cast a ray at each projected CAD pixel in both eyes."""
    model, data = env._model, env._data
    triangles = geometry("fork_v1")[1]
    mesh = triangles.reshape(-1, 3), np.arange(triangles.size//3).reshape(-1, 3)
    base = data.body("pelvis")
    results = []
    for camera in env._sensors.calibration(env.joints())[:2]:
        transform = np.asarray(camera.T_base_from_cam)
        depth = cad_depth(mesh, np.linalg.inv(transform) @ truth_pose(env), camera.K, 0., (HEIGHT, WIDTH))
        y, x = np.where(np.isfinite(depth))
        rays = np.column_stack([x, y, np.ones(len(x))]) @ np.linalg.inv(camera.K).T
        rotation = base.xmat.reshape(3, 3)
        directions = rays @ transform[:3, :3].T @ rotation.T
        origin = base.xpos + rotation @ transform[:3, 3]
        ids = np.empty(len(x), np.int32)
        mj.mj_multiRay(model, data, origin, directions.ravel(), np.asarray(env._options.geomgroup),
                       True, -1, ids, np.empty(len(x)), None, len(x), 3.)
        bodies = model.geom_bodyid[ids[ids >= 0]]
        results.append(dict(visible=int(sum(bodies == model.body("fork").id)), projected=len(x),
                            elbow=int(sum(bodies == model.body("right_elbow_link").id))))
    return results


@contextmanager
def segmentation(env, *, archived=False):
    """Keep MSAA on public RGB. Blending adjacent ID colors can invent out-of-range IDs."""
    if archived:
        # The reset comparisons must retain the original fixture's sampling.
        env._renderer.enable_segmentation_rendering()
        try:
            yield env._renderer
        finally:
            env._renderer.disable_segmentation_rendering()
        return
    quality = env._model.vis.quality
    samples = quality.offsamples
    try:
        quality.offsamples = 0
        renderer = mj.Renderer(env._model, height=HEIGHT, width=WIDTH)
    finally:
        quality.offsamples = samples
    with renderer:
        renderer.enable_segmentation_rendering()
        yield renderer


def visible_masks(env, *, archived=False):
    """Measure the geometry in both eyes after the public capture."""
    model = env._model
    geoms = np.flatnonzero(model.geom_bodyid == model.body("fork").id)
    masks = []
    with segmentation(env, archived=archived) as renderer:
        for eye in HEAD:
            renderer.update_scene(env._data, camera=eye, scene_option=env._options)
            ids, types = renderer.render().transpose(2, 0, 1)
            masks.append((types == mj.mjtObj.mjOBJ_GEOM) & np.isin(ids, geoms))
    return masks


class ResetStereoTests(unittest.TestCase):
    def test_r2_occlusion_and_live_capture_against_nominal_fixture(self):
        name = json.loads((PUBLIC / "manifest.json").read_bytes())["tasks"][0]
        asset, archived = fixture(name)
        paths = json.loads((PUBLIC / name).read_bytes())
        reference = []
        for eye in HEAD:
            stem = Path(paths[eye]).stem
            with Image.open(ARCHIVE / "c2_latest/private/ground_truth" / f"{stem}_{asset}.png") as mask:
                reference.append(np.asarray(mask) > 0)

        with C3MuJoCo() as env:
            # Reproduce r2 in the same model, with the same receiver, lighting and camera.
            old = (NEUTRAL_ARM[0], (-.8, -.30, 0., 1., 0., 0., 0.))
            with patch("c3_mujoco.NEUTRAL_ARM", old):
                env._reset(0)
                before = env.capture()
                blocked = visible_masks(env, archived=True)
            self.assertLess(blocked[0].sum(), .60 * reference[0].sum())
            self.assertLess(blocked[1].sum(), .90 * reference[1].sum())

            env._reset(0)
            live = env.capture()
            self.assertEqual(before.cameras, live.cameras)
            self.assertEqual(live.cameras, archived.cameras)
            request = public_packet(live, asset, "a"*32, "b"*32)
            decoded = packet(unframe(frame(request)))
            self.assertEqual(decoded.robot_state, live.joints.position_rad)
            self.assertEqual(decoded.T_base_from_left, archived.cameras[0].T_base_from_cam)
            self.assertEqual(decoded.K, archived.cameras[0].K)
            for eye, raw in zip(HEAD, live.rgb):
                env._renderer.update_scene(env._data, camera=eye, scene_option=env._options)
                self.assertEqual(getattr(decoded, eye).tobytes(), raw)
                np.testing.assert_allclose(getattr(decoded, eye), env._renderer.render(), atol=3, rtol=0)

            masks = visible_masks(env, archived=True)
            # Offline SGBM measures stereo support independently of simulator depth.
            depth = stereo_depth(stereo_sgbm, decoded.robot_head_left, decoded.robot_head_right,
                                 decoded.K, decoded.baseline_m)
            y, x, u = stereo_pixels(decoded, masks[0], depth)
            matched = masks[1][y, u].sum()
            self.assertGreater(matched, .90 * reference[0].sum())
            self.assertTrue((u < x).all())
            excluded = robot_masks(decoded, depth)
            for observed, expected, robot in zip(masks, reference, excluded):
                self.assertGreater((observed & expected).sum() / (observed | expected).sum(), .98)
                self.assertLess((observed & robot).sum(), .01 * observed.sum())
            print("C3 reset visible pixels L/R", *[[int(m.sum()) for m in pair]
                  for pair in (blocked, masks, reference)], "SGBM matched", int(matched),
                  "median disparity", float(np.median(x-u)), "FK overlap",
                  [int((m & r).sum()) for m, r in zip(masks, excluded)])
