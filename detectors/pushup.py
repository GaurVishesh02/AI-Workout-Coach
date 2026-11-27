from core.base_exercise import BaseExercise


class PushUpDetector(BaseExercise):
    DOWN_THRESHOLD = 80  # ✅ Changed
    UP_THRESHOLD = 150  # ✅ Changed
    MIN_VISIBILITY = 0.5  # ✅ Changed

    LEFT_SHOULDER = 11
    LEFT_ELBOW = 13
    LEFT_WRIST = 15
    RIGHT_SHOULDER = 12
    RIGHT_ELBOW = 14
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_ANKLE = 27
    RIGHT_ANKLE = 28

    def __init__(self):
        super().__init__()
        self._active_side = None

    def reset(self) -> None:
        self.reps = 0
        self.stage = None
        self._active_side = None

    def process(self, landmarks) -> dict:
        side, key_landmarks_visible = self.select_side(
            landmarks,
            (self.LEFT_SHOULDER, self.LEFT_ELBOW, self.LEFT_WRIST, self.LEFT_HIP),
            (self.RIGHT_SHOULDER, self.RIGHT_ELBOW, self.RIGHT_WRIST, self.RIGHT_HIP),
            preferred_side=self._active_side,
            min_visibility=self.MIN_VISIBILITY,
        )
        self._active_side = side

        if side == "left":
            shoulder_idx = self.LEFT_SHOULDER
            elbow_idx = self.LEFT_ELBOW
            wrist_idx = self.LEFT_WRIST
            hip_idx = self.LEFT_HIP
            ankle_idx = self.LEFT_ANKLE
        else:
            shoulder_idx = self.RIGHT_SHOULDER
            elbow_idx = self.RIGHT_ELBOW
            wrist_idx = self.RIGHT_WRIST
            hip_idx = self.RIGHT_HIP
            ankle_idx = self.RIGHT_ANKLE

        elbow_angle = self.calculate_angle(
            self.get_point(landmarks, shoulder_idx),
            self.get_point(landmarks, elbow_idx),
            self.get_point(landmarks, wrist_idx),
        )

        if key_landmarks_visible:
            if self.stage is None:
                if elbow_angle < self.DOWN_THRESHOLD:
                    self.stage = "down"
                elif elbow_angle > self.UP_THRESHOLD:
                    self.stage = "up"

            elif self.stage == "up":
                if elbow_angle < self.DOWN_THRESHOLD:
                    self.stage = "down"

            elif self.stage == "down":
                if elbow_angle > self.UP_THRESHOLD:
                    self.stage = "up"
                    self.reps += 1
                    print(f"✅ REP: {self.reps} | ANGLE: {elbow_angle:.1f}°")

        body_visible = key_landmarks_visible and self.is_visible(
            landmarks, ankle_idx, min_visibility=self.MIN_VISIBILITY
        )

        if not body_visible:
            body_alignment = "N/A"
            hip_status = "N/A"
        else:
            shoulder = self.get_point(landmarks, shoulder_idx)
            hip = self.get_point(landmarks, hip_idx)
            ankle = self.get_point(landmarks, ankle_idx)

            body_angle = self.calculate_angle(shoulder, hip, ankle)

            if body_angle > 160:
                body_alignment = "Straight"
                hip_status = "LEVEL"
            else:
                body_alignment = "Slight Bend" if body_angle > 140 else "Poor Form"
                dx = ankle[0] - shoulder[0]
                dy = ankle[1] - shoulder[1]
                denom = dx * dx + dy * dy
                if denom > 0:
                    t = max(0.0, min(1.0, ((hip[0] - shoulder[0]) * dx + (hip[1] - shoulder[1]) * dy) / denom))
                    expected_hip_y = shoulder[1] + t * dy
                else:
                    expected_hip_y = (shoulder[1] + ankle[1]) / 2
                hip_status = "SAGGING" if hip[1] > expected_hip_y else "PIKED UP"

        return {
            "reps": self.reps,
            "elbow_angle": int(elbow_angle),
            "body_alignment": body_alignment,
            "hip_status": hip_status,
        }
