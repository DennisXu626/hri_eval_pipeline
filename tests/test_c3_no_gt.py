import ast
from pathlib import Path
import unittest
from unittest.mock import patch

import mujoco as mj
import numpy as np

from c3_mujoco import C3MuJoCo
from c3_robot import C3HandController
from hardware_contracts import HardwareObservation


class C3NoGroundTruthTest(unittest.TestCase):
    def test_ast_rejects_legacy_and_native_contact_guards(self):
        root = Path(__file__).resolve().parent
        if root.name == "tests":
            root = root.parent
        prohibited = {"contracts", "Observation", "Action", "AuthorizedForkPolicy",
                      "MuJoCoForkHandoverEnv", "WorkcellEnv", "workcell_env", "mujoco_env", "PickupFlow"}
        for source in sorted(root.glob("c3_*.py")):
            tree = ast.parse(source.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    self.assertFalse(set(node.module.split(".")) & prohibited, source)
                if isinstance(node, ast.alias):
                    self.assertFalse(set(node.name.split(".")) & prohibited, source)
                if isinstance(node, ast.Name):
                    self.assertNotIn(node.id, prohibited, source)
                if isinstance(node, ast.keyword) and node.arg in {"contact_guard", "return_contacts"}:
                    self.assertIsInstance(node.value, ast.Constant)
                    self.assertIs(node.value.value, False)

    def test_both_native_guards_never_run(self):
        with C3MuJoCo(render=False) as env, patch.object(C3HandController, "update", autospec=True,
                side_effect=C3HandController.update) as update, patch.object(C3HandController, "contacts",
                side_effect=AssertionError("private contact guard invoked")) as guard:
            env.wait_tick()
            self.assertEqual(update.call_count, 40)
            self.assertEqual({call.args[0] for call in update.call_args_list}, set(env._hand.values()))
            for call in update.call_args_list:
                self.assertEqual(call.kwargs, {"contact_guard": False, "return_contacts": False})
            guard.assert_not_called()

    def test_neutral_reset_invariant_to_fork_pose(self):
        with C3MuJoCo() as env:
            first = env.capture()
            self.assertIs(type(first), HardwareObservation)
            self.assertFalse(first.fingertips)
            model = env._model
            fork = model.joint("fork_free").qposadr[0]
            model.qpos0[fork + 1] -= .015
            model.qpos0[fork + 3:fork + 7] = [np.cos(.3), 0, 0, np.sin(.3)]
            env._reset(seed=9)
            data = env._data
            self.assertAlmostEqual(data.qpos[fork + 1], -.315)
            self.assertAlmostEqual(data.qpos[fork + 6], np.sin(.3))
            self.assertEqual(first.joints, env.joints())
            self.assertEqual(env.timestamp_s, 0.)
            self.assertEqual(env.pads(), ())
            # Original neutral robot posture has zero robot contact pairs.
            model_ids = [model.body_rootid[model.geom_bodyid[g]] for g in range(model.ngeom)]
            root = model.body("pelvis").id
            self.assertFalse(any(root in (model_ids[c.geom1], model_ids[c.geom2]) for c in data.contact))
