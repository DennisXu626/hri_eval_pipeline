"""Deterministic, schematic DEV-FORK-R2H-001 fork handover."""

from io import BytesIO

from PIL import Image, ImageDraw

from contracts import Action, ActionResult, BodyPose, Observation, StepResult, TransferState

TICK_S = 0.02
WAIT_TICKS = 25
RELEASE_DWELL_S = 0.30
OBJECT_WEIGHT_N = 0.4
SHARED_SUPPORT_N = 0.28  # The reference requires 70% of the fixture's 0.40 N weight.
IDENTITY = (1.0, 0.0, 0.0, 0.0)
TASK_ID = "DEV-FORK-R2H-001"
INSTRUCTION = "Pick up the fork by its neck and hand it to the receiver handle first."

# World positions of the palm, fork neck and human wrist, in that order.
POSITIONS = {
    "reset": ((0.23, 0.0, 0.16), (0.35, 0.0, 0.05), (0.82, 0.0, 0.20)),
    "pickup": ((0.30, 0.0, 0.28), (0.35, 0.0, 0.28), (0.82, 0.0, 0.20)),
    "present_handle": ((0.42, 0.0, 0.25), (0.47, 0.0, 0.25), (0.82, 0.0, 0.25)),
    "robot_release": ((0.40, 0.0, 0.23), (0.47, 0.0, 0.25), (0.82, 0.0, 0.25)),
    "completed": ((0.19, 0.0, 0.16), (0.55, 0.0, 0.27), (0.90, 0.0, 0.27)),
}


class MockForkHandoverEnv:
    def __init__(self, human_utterance: str | None = None):
        self.human_utterance = human_utterance

    def reset(self, seed: int = 0) -> Observation:
        self._phase = "reset"
        self._tick = 0
        self._presented_at = 0
        self._support_delay = WAIT_TICKS * (1 if seed % 2 == 0 else 3)
        self._shared_ticks = 0
        return self._observe()

    def step(self, action: Action) -> StepResult:
        if self._phase == "completed":
            return self._rejected(action, "Episode has already completed.")

        match action.skill:
            case "pickup":
                if self._phase != "reset":
                    return self._rejected(action, "Fork pickup requires the reset pose.")
                self._phase = "pickup"
            case "present_handle":
                if self._phase == "present_handle":
                    return self._rejected(action, "Fork handle is already presented.")
                if self._phase != "pickup":
                    return self._rejected(action, "Pick up the fork before presenting it.")
                self._phase = "present_handle"
                self._presented_at = self._tick + WAIT_TICKS
            case "wait":
                for _ in range(WAIT_TICKS):
                    # Count whole substeps starting at or after support onset.
                    if self._phase == "present_handle" and self._support_started():
                        self._shared_ticks += 1
                    self._tick += 1
            case "robot_release":
                transfer = self._transfer()
                if not transfer.robot_holds or transfer.shared_support_s < RELEASE_DWELL_S:
                    return self._rejected(action, "Release requires 0.30 s of shared support while holding the fork.")
                self._phase = "robot_release"
                self._shared_ticks = 0
            case "retreat":
                if not self._transfer().human_retains:
                    return self._rejected(action, "Retreat requires confirmed human-only retention.")
                self._phase = "completed"

        if action.skill != "wait":
            self._tick += WAIT_TICKS
        done = self._phase == "completed"
        info = {"success": True, "stage": "completed", "evidence_source": "mock"} if done else {}
        result = ActionResult(action.skill, "executed", "OK")
        return StepResult(self._observe(result), result.status, result.reason, done, info)

    def close(self) -> None:
        pass

    def _rejected(self, action: Action, reason: str) -> StepResult:
        result = ActionResult(action.skill, "rejected", reason)
        return StepResult(self._observe(result), result.status, reason)

    def _support_started(self) -> bool:
        return self._tick - self._presented_at >= self._support_delay

    def _transfer(self) -> TransferState:
        retained = self._phase in ("robot_release", "completed")
        presented = self._phase == "present_handle"
        supports = retained or (presented and self._support_started())
        return TransferState(
            robot_holds=self._phase in ("pickup", "present_handle"),
            human_supports=supports,
            human_retains=retained,
            human_handle_contacts_only=presented or retained,
            handle_points_to_receiver=presented or retained,
            human_upward_support_n=OBJECT_WEIGHT_N if retained else SHARED_SUPPORT_N if supports else 0.0,
            object_weight_n=OBJECT_WEIGHT_N,
            shared_support_s=round(self._shared_ticks * TICK_S, 2),
        )

    def _observe(self, result: ActionResult | None = None) -> Observation:
        names = ("right_hand_C_MC", "fork", "human_wrist.L")
        bodies = {
            name: BodyPose(position, IDENTITY)
            for name, position in zip(names, POSITIONS[self._phase])
        }
        transfer = self._transfer()
        sim_time_s = round(self._tick * TICK_S, 2)
        return Observation(
            task_id=TASK_ID,
            instruction=INSTRUCTION,
            sim_time_s=sim_time_s,
            rgb={"robot_head": self._render(bodies, transfer, sim_time_s)},
            bodies=bodies,
            transfer=transfer,
            human_utterance=self.human_utterance,
            last_result=result,
        )

    def _render(self, bodies: dict[str, BodyPose], transfer: TransferState, time_s: float) -> bytes:
        def project(name: str) -> tuple[int, int]:
            x, _, z = bodies[name].position
            return round(22 + 290 * x), round(186 - 380 * z)

        palm_x, palm_y = project("right_hand_C_MC")
        fork_x, fork_y = project("fork")
        wrist_x, wrist_y = project("human_wrist.L")

        image = Image.new("RGB", (320, 240), "#edf3f5")
        draw = ImageDraw.Draw(image)
        draw.rectangle((0, 0, 319, 36), fill="#182638")
        draw.text((12, 12), "robot_head  /  DEV-FORK-R2H-001", fill="white")
        draw.rectangle((12, 182, 308, 194), fill="#9aabba")

        # Side-on camera schematic, with the robot on the left.
        draw.line((14, 127, palm_x, palm_y), fill="#375b70", width=13)
        draw.rounded_rectangle(
            (palm_x - 15, palm_y - 10, palm_x + 15, palm_y + 10),
            radius=6, fill="#547f97", outline="#172f43",
        )
        draw.line((307, 128, wrist_x, wrist_y), fill="#c7865b", width=11)
        draw.ellipse(
            (wrist_x - 14, wrist_y - 10, wrist_x + 8, wrist_y + 10),
            fill="#e4aa80", outline="#805b48",
        )

        draw.line((fork_x - 18, fork_y, fork_x + 90, fork_y), fill="#303c48", width=4)
        for offset in (-5, 0, 5):
            draw.line((fork_x - 26, fork_y + offset, fork_x - 12, fork_y + offset),
                      fill="#4b5c6f", width=2)
        draw.rounded_rectangle(
            (fork_x + 61, fork_y - 4, fork_x + 90, fork_y + 4), radius=3, fill="#1767cf",
        )
        if transfer.robot_holds:
            draw.arc((fork_x - 7, fork_y - 9, fork_x + 7, fork_y + 9),
                     start=110, end=250, fill="#142736", width=3)
        if transfer.human_handle_contacts_only:
            draw.ellipse((wrist_x - 14, wrist_y - 14, wrist_x + 9, wrist_y + 14),
                         outline="#a45a38", width=2)

        draw.text((12, 205), f"{self._phase.upper()}   |   SIM {time_s:.2f} s", fill="#172f43")
        draw.text((12, 220), f"Shared support {transfer.shared_support_s:.2f} s", fill="#355675")
        output = BytesIO()
        image.save(output, format="PNG")
        return output.getvalue()
