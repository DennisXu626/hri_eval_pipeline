from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation

from c3_biomech import (MIRROR, SEGMENTS, ArmFrame, BiomechTrace, IndependentCoordinates,
                        Projection, Registration, Wrench, anatomical_proxy, asset_directory,
                        projection_model, proxy_moments, shifted_torque, utilization)
from c3_mujoco import C3MuJoCo
from c3_evaluate import PhysicsTrace
from ops.c3.stage_ms_human import dependency_name, derive, read_lock, xml_dependencies


class MappingTests(unittest.TestCase):
    def pinned_projection_fixture(self):
        lock = read_lock()
        if sys.version_info[:2] != (3, 13) or mj.__version__ != lock["mujoco"]:
            self.skipTest("Projection loader requires the pinned Python/MuJoCo stack")
        root = Path(self.enterContext(TemporaryDirectory(dir=Path(__file__).resolve().parents[1])))
        assets = root / "assets"
        derived = assets / "derived" / lock["entrypoint"]
        derived.parent.mkdir(parents=True)
        xml = b'<mujoco><option><flag contact="disable"/></option></mujoco>'
        derived.write_bytes(xml)
        manifest = dict(lock, files={derived.relative_to(assets).as_posix(): {
            "bytes": len(xml), "sha256": hashlib.sha256(xml).hexdigest(),
        }}, inventory={"derived": dict.fromkeys(("nq", "nv", "nu", "na", "ntendon", "neq"), 0)})
        manifest_path = assets / "manifest.json"
        raw = json.dumps(manifest).encode("utf-8")
        manifest_path.write_bytes(raw)
        approved_digest = hashlib.sha256(raw).hexdigest()
        lock_path = root / "lock.json"
        lock_path.write_text(json.dumps(dict(lock, muscles=0, manifest_sha256=approved_digest)), encoding="utf-8")
        self.enterContext(patch("c3_biomech.LOCK", lock_path))
        _, digest = projection_model(assets)
        self.assertEqual(digest, approved_digest)
        return assets, manifest_path, derived

    def test_projection_rejects_manifest_byte_tampering_against_approved_digest(self):
        assets, manifest, _ = self.pinned_projection_fixture()
        original = manifest.read_bytes()
        modified = original + b"\n"
        self.assertEqual(json.loads(original), json.loads(modified))
        manifest.write_bytes(modified)
        with self.assertRaisesRegex(ValueError, "manifest SHA-256 does not match"):
            projection_model(assets)

    def test_projection_rejects_same_size_file_byte_tampering(self):
        assets, _, derived = self.pinned_projection_fixture()
        original = derived.read_bytes()
        # Whitespace changes leave the XML valid. Keep the same length to exercise the digest.
        modified = original.replace(b"<flag ", b"<flag\t")
        self.assertNotEqual(modified, original)
        self.assertEqual(len(modified), len(original))
        derived.write_bytes(modified)
        with self.assertRaisesRegex(ValueError, "file SHA-256 mismatch"):
            projection_model(assets)

    def test_reflection_in_registered_frames_and_shift_preserves_wrench(self):
        left = Rotation.from_rotvec([.1, -.2, .5]).as_matrix()
        right = Rotation.from_rotvec([-.3, .2, -.4]).as_matrix()
        source, target = np.array([1., 2., 3.]), np.array([-.3, 4., 2.])
        mapping = Registration(source, left, target, right)
        p, f, t = np.array([.3, -.4, .2]), np.array([5., 1., -9.]), np.array([.2, .3, .4])
        point = mapping.point(source + left @ p)
        force, torque = mapping.polar(left @ f), mapping.axial(left @ t)
        np.testing.assert_allclose(point, target + right @ MIRROR @ p, atol=1e-14)
        np.testing.assert_allclose(force, right @ MIRROR @ f, atol=1e-14)
        np.testing.assert_allclose(torque, -right @ MIRROR @ t, atol=1e-14)
        turn = Rotation.from_rotvec([.4, -.3, .2]).as_matrix()
        reflected = mapping.rotation(left @ turn @ left.T)
        np.testing.assert_allclose(reflected, right @ MIRROR @ turn @ MIRROR @ right.T, atol=1e-14)
        self.assertAlmostEqual(np.linalg.det(reflected), 1.)
        original = shifted_torque(torque, force, point, target)
        relocated = target + np.array([-.2, .6, -.7])
        moved = shifted_torque(torque, force, point, relocated)
        np.testing.assert_allclose(shifted_torque(moved, force, relocated, target), original, atol=1e-14)
        np.testing.assert_allclose(original, mapping.axial(left @ (np.cross(p, f) + t)), atol=1e-14)

    def test_proxy_analytic_elbow_moment_pure_wrist_torque_and_proximal_contact(self):
        positions = np.zeros((20, 3))
        positions[2:4, 0] = .3
        positions[4:, 0] = .55
        axes = np.array([[1., 0., 0.], [0., 1., 0.], [0., 0., 1.],
                         [0., 1., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]])
        frame = ArmFrame(11, positions, np.tile(np.eye(3), (20, 1, 1)), np.eye(3))
        point = np.array([.6, 0., 0.])
        force, zero = np.array([0., 0., -10.]), np.zeros(3)
        hand = Wrench(4, point-positions[4], point, force, zero)
        np.testing.assert_allclose(proxy_moments(replace(frame, contacts=(hand,)), axes),
                                   [0., 6., 0., 3., 0., .5, 0.], atol=1e-14)
        torque = replace(hand, force=zero, torque=np.array([0., .7, -.2]))
        np.testing.assert_allclose(proxy_moments(replace(frame, contacts=(torque,)), axes),
                                   [0., .7, -.2, .7, 0., .7, -.2], atol=1e-14)
        proximal = replace(hand, segment=1)
        np.testing.assert_allclose(proxy_moments(replace(frame, contacts=(proximal,)), axes)[3:], 0.)
        np.testing.assert_array_equal(utilization(np.array([0., 1., 2., 2.5]), 0., 2.),
                                      [1., 0., 1., 1.5])

    def test_collector_keeps_fixed_contacts_out_of_articulated_loading(self):
        def solved_force(_model, _data, _index, result):
            result[:] = [10., 0., 0., 0., 0., 0.]

        with C3MuJoCo(render=False) as env, patch("c3_biomech.mj.mj_contactForce", side_effect=solved_force):
            model, data = env._model, env._data
            fork_geom = model.body("fork").geomadr[0]
            for segment, name in enumerate(("clavicle", "shoulder01"), len(SEGMENTS)):
                with self.subTest(segment=name):
                    geom = model.geom(f"human_{name}.L_collision").id
                    mesh = model.geom_dataid[geom]
                    start, count = model.mesh_vertadr[mesh], model.mesh_vertnum[mesh]
                    vertices = model.mesh_vert[start:start+count]
                    world = vertices @ data.geom_xmat[geom].reshape(3, 3).T + data.geom_xpos[geom]
                    top = np.argmax(world[:, 2])
                    local = (Rotation.from_quat(model.geom_quat[geom], scalar_first=True).apply(vertices[top])
                             + model.geom_pos[geom])
                    contact = SimpleNamespace(efc_address=0, geom=np.array([fork_geom, geom]),
                                              frame=np.array([[0., 0., -1.], [0., 1., 0.], [1., 0., 0.]]),
                                              pos=world[top], dist=-.001)
                    source = SimpleNamespace(xpos=data.xpos, xmat=data.xmat, contact=(contact,))
                    trace = BiomechTrace(env)
                    trace.sample(model, source, 1)
                    self.assertIsNone(trace.error)
                    frame, = trace.rows
                    evidence = anatomical_proxy(trace.rows, trace.arm)
                    np.testing.assert_array_equal(evidence["external_joint_moment_proxy_nm"], np.zeros((1, 7)))
                    self.assertEqual(evidence["contact_onset_ms"], 1)
                    self.assertEqual(evidence["peak_contact_force_n"], 10.)
                    np.testing.assert_allclose(evidence["resultant_impulse_ns"], [0., 0., -.01])
                    load, = frame.contacts
                    self.assertEqual(load.segment, segment)
                    np.testing.assert_allclose(load.local_point, local, atol=1e-12)
                    # Unsupported contacts are rejected before any target pose or skin is accessed.
                    projection = Projection.__new__(Projection)
                    registration = Registration(np.zeros(3), np.eye(3), np.zeros(3), np.eye(3))
                    self.assertEqual(projection.transfer(frame, registration), (None, [], None, None))

    def test_compiled_polynomial_reduction_and_curvature(self):
        model = mj.MjModel.from_xml_string("""
        <mujoco><compiler angle="radian"/><worldbody>
          <body><joint name="driver" range="-2 2" ref=".1"/><geom size=".1" mass="1"/>
            <body pos="1 0 0"><joint name="driven" range="-.5 .5" ref=".2"/>
              <geom size=".1" mass="1"/></body></body>
        </worldbody><equality><joint joint1="driven" joint2="driver" polycoef="0 1 .05 0 0"/>
        </equality></mujoco>""")
        coordinates = IndependentCoordinates(model, 1e-8)
        q, jac, velocity, acceleration = coordinates.expand(np.array([.3]), np.array([.4]), np.array([.5]))
        np.testing.assert_allclose(q, [.3, .402])
        np.testing.assert_allclose(jac[:, 0], [1., 1.02])
        np.testing.assert_allclose(velocity, [.4, .408])
        np.testing.assert_allclose(acceleration, [.5, .526])
        self.assertAlmostEqual(coordinates.equality_error(q), 0.)
        for bound in (coordinates.low, coordinates.high):
            self.assertEqual(coordinates.violations(coordinates.expand(bound)[0]), 0)
        self.assertGreater(coordinates.violations(coordinates.expand(np.array([.6]))[0]), 0)

    def test_source_trace_reconstructs_receiver_angles_without_external_assets(self):
        with C3MuJoCo(render=False) as env:
            trace = PhysicsTrace(env, biomechanics=True)
            env._physics_listener = trace.sample
            self.assertIsNone(env.wait_tick())
            captured = trace._biomech_trace
            with patch("c3_biomech.projection_model", side_effect=AssertionError("asset access")):
                evidence = anatomical_proxy(captured.rows, captured.arm)
            np.testing.assert_allclose(evidence["joint_position_rad"][-1], env._receiver.arm_q, atol=1e-12)
            np.testing.assert_allclose(evidence["joint_velocity_rad_s"], 0., atol=1e-12)
            self.assertIsNone(evidence["inferred_muscle_activation"])
            self.assertIsNone(evidence["inferred_tendon_tension_n"])
            self.assertEqual(evidence["timestamp_ms"], list(range(1, 21)))

    def test_staging_validates_dependency_paths_and_locks_exact_four_xml_blobs(self):
        lock = read_lock()
        self.assertEqual(len(lock["git_blobs"]), 4)
        for traversal in ("../a", "Geometry/../a", "C:/mesh", "/absolute", "a\\b", "a//b",
                          "Geometry/NUL.stl", "Geometry/a.stl:payload"):
            with self.subTest(traversal=traversal), self.assertRaises(ValueError):
                dependency_name(traversal)
        expected = b'<mujoco><include file="Asset/Asset_Upperbody.xml"/></mujoco>'
        self.assertEqual(list(xml_dependencies(expected, "root.xml", lock["entrypoint"])),
                         ["Asset/Asset_Upperbody.xml"])
        scene_texture = b'<mujoco><texture file="Asset/marble.png"/></mujoco>'
        self.assertEqual(list(xml_dependencies(scene_texture, "Asset/Asset_Others.xml", lock["entrypoint"])),
                         ["Asset/marble.png"])
        for source in (b'<mujoco><compiler meshdir="Geometry"/></mujoco>',
                       b'<!DOCTYPE xml [ <!ENTITY a "value"> ]><mujoco/>',
                       b'<mujoco><mesh file="Something/mesh.stl"/></mujoco>', scene_texture):
            with self.subTest(source=source), self.assertRaises(ValueError):
                list(xml_dependencies(source, "root.xml", lock["entrypoint"]))
        with self.assertRaises(ValueError):
            xml = scene_texture.replace(b"marble.png", b"other.png")
            list(xml_dependencies(xml, "Asset/Asset_Others.xml", lock["entrypoint"]))

    def test_staging_compiles_original_then_removes_only_environment_in_fixture(self):
        entry = read_lock()["entrypoint"]
        root = b"""<mujoco><compiler angle="radian"/><size nkey="1"/>
          <worldbody><geom name="floor" type="plane" size="1 1 .1"/>
            <body name="pelvis" pos="0 0 1"><joint name="hinge" range="-1 1"/>
              <geom size=".1"/><site name="insertion" pos=".1 0 0"/></body>
            <include file="Body_Manipulation/Body_Waterbottle.xml"/>
            <body name="table"><geom size=".1"/></body><camera name="scene"/>
          </worldbody><keyframe><key qpos="0 0 0 0 0 0 0"/></keyframe></mujoco>"""
        with TemporaryDirectory(dir=Path(__file__).resolve().parents[1]) as folder:
            working = Path(folder)
            upstream = working / "upstream"
            xml = upstream / entry
            body = upstream / "Body_Manipulation/Body_Waterbottle.xml"
            body.parent.mkdir(parents=True)
            xml.write_bytes(root)
            joints = "".join(f'<joint name="object{i}" type="{kind}" axis="{axis}"/>'
                             for i, (kind, axis) in enumerate(
                                 (kind, axis) for kind in ("slide", "hinge")
                                 for axis in ("1 0 0", "0 1 0", "0 0 1")))
            body.write_text(f'<mujoco><body name="waterbottle">{joints}<geom size=".1"/>'
                            '<site name="Object"/></body></mujoco>', encoding="utf-8")
            counts = derive(working, {"entrypoint": entry, "muscles": 0}, mj)
            self.assertEqual(xml.read_bytes(), root)
            self.assertEqual(counts["upstream"]["nq"], 7)
            self.assertEqual(counts["derived"]["nq"], 1)
            self.assertEqual(counts["derived"]["sites"], ["insertion"])
            self.assertFalse((working / "derived/Body_Manipulation/Body_Waterbottle.xml").exists())

    @unittest.skipUnless(asset_directory().exists(), "pinned MS-Human asset path is absent")
    def test_staged_model_manifest_pin_and_compiled_references(self):
        model, digest = projection_model()
        self.assertEqual(digest, read_lock()["manifest_sha256"])
        self.assertEqual((model.nq, model.nv, model.nu, model.na, model.neq), (42, 42, 81, 81, 14))
        for name in ("elv_angle_r", "elbow_flexion_r", "deviation_r", "ip_flexion", "5md_flexion"):
            self.assertGreaterEqual(model.joint(name).id, 0)
