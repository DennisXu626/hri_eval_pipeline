from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from c3_demo_render import FRAME_MS, Profile, Storage, action_lines, encoder, evidence_frame, frame_evidence, verify_video


class DemoSyncTests(unittest.TestCase):
    def test_decision_timestamp_keeps_two_millisecond_shift_distinct_from_reset(self):
        rows = [dict(at_ms=0, completed_ms=0, action="RESET", source="frozen", result="executed"),
                dict(at_ms=2, completed_ms=20, action="SHIFT TARGET", source="frozen", result="executed")]
        self.assertEqual([line[0] for line in action_lines(rows, 1)], ["00.000  RESET"])
        self.assertEqual([line[0] for line in action_lines(rows, 20)],
                         ["00.000  RESET", "00.002  SHIFT TARGET"])

    def test_one_millisecond_and_frame_boundary_events(self):
        rows = [[k, k+1, [], [], 0] for k in range(40)]
        rows[19][2:4] = [["SHARP_APPROACH"], ["fork_tine_3"]]
        rows[20][2:4] = [["SHARP_CONTACT"], ["fork_tine_2"]]
        loads = [[None, 0.] for _ in rows]
        loads[19] = [8., .008]
        loads[20] = [2., .002]
        self.assertEqual(evidence_frame(19) * FRAME_MS, 20)
        self.assertEqual(evidence_frame(20) * FRAME_MS, 40)
        self.assertTrue(all(0 < FRAME_MS * evidence_frame(k)-k <= FRAME_MS for k in range(40)))
        first, second = (frame_evidence(rows, loads, t) for t in (20, 40))
        self.assertEqual(first, dict(peak_point_n=8., summed_normal_impulse_ns=.008, exposure_ms=1,
                                     exposed_tines=["fork_tine_3"], unresolved=0))
        self.assertEqual(second["exposed_tines"], ["fork_tine_2"])
        self.assertEqual(second["peak_point_n"], 2.)
        rows[24][0] = 23
        with self.assertRaisesRegex(ValueError, "discontinuous"):
            frame_evidence(rows, loads, 40)
        with self.assertRaises(ValueError):
            frame_evidence(rows, loads, 39)

    def test_video_decodes_and_each_frame_has_the_master_timestamp(self):
        profile = replace(Profile.load(), width=320, height=180, reserve_bytes=0)
        with TemporaryDirectory() as temp:
            storage = Storage(Path(temp), profile, enforce_output=False)
            filename = "clock.mp4"
            with encoder(storage, filename, 4) as emit:
                for i in range(4):
                    emit(Image.new("RGB", (320, 180), (30, 50*i, 40)))
            report = verify_video(storage.path(filename), 4, profile)
            self.assertEqual(report, dict(frame_count=4, fps=50, duration_ms=80, codec="h264",
                                          width=320, height=180, decoded=True))
            with self.assertRaises(ValueError):
                verify_video(storage.path(filename), 5, profile)


if __name__ == "__main__":
    unittest.main()
