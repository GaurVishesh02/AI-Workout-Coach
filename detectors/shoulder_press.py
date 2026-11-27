from core.base_exercise import BaseExercise


class ShoulderPressDetector(BaseExercise):
    UP_THRESHOLD = 140  # ✅ Changed from 160
    DOWN_THRESHOLD = 110  # ✅ Changed from 90
    MIN_VISIBILITY = 0.5  # ✅ Changed from 0.7

    LEFT_SHOULDER = 11
    LEFT_ELBOW = 13
    LEFT_WRIST = 15
    RIGHT_SHOULDER = 12
    RIGHT_ELBOW = 14
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24
    LEFT_KNEE = 25
    RIGHT_KNEE = 26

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
            (self.LEFT_SHOULDER, self.LEFT_ELBOW, self.LEFT_WRIST),
            (self.RIGHT_SHOULDER, self.RIGHT_ELBOW, self.RIGHT_WRIST),
            preferred_side=self._active_side,
            min_visibility=self.MIN_VISIBILITY,
        )
        self._active_side = side

        if side == "left":
            shoulder_idx = self.LEFT_SHOULDER
            elbow_idx = self.LEFT_ELBOW
            wrist_idx = self.LEFT_WRIST
            hip_idx = self.LEFT_HIP
        else:
            shoulder_idx = self.RIGHT_SHOULDER
            elbow_idx = self.RIGHT_ELBOW
            wrist_idx = self.RIGHT_WRIST
            hip_idx = self.RIGHT_HIP

        elbow_angle = self.calculate_angle(
            self.get_point(landmarks, shoulder_idx),
            self.get_point(landmarks, elbow_idx),
            self.get_point(landmarks, wrist_idx),
        )
        is_overhead = landmarks[wrist_idx].y < landmarks[shoulder_idx].y

        if key_landmarks_visible:
            if self.stage is None:
                if elbow_angle < self.DOWN_THRESHOLD:
                    self.stage = "down"
                elif elbow_angle > self.UP_THRESHOLD and is_overhead:
                    self.stage = "up"

            elif self.stage == "down":
                if elbow_angle > self.UP_THRESHOLD and is_overhead:
                    self.stage = "up"

            elif self.stage == "up":
                if elbow_angle < self.DOWN_THRESHOLD:
                    self.stage = "down"
                    self.reps += 1
                    print(f"✅ REP: {self.reps} | ANGLE: {elbow_angle:.1f}°")

        if not key_landmarks_visible:
            extension_status = "N/A"
        elif not is_overhead and elbow_angle >= self.DOWN_THRESHOLD:
            extension_status = "START POSITION"
        elif elbow_angle >= self.UP_THRESHOLD and is_overhead:
            extension_status = "FULL EXTENSION"
        elif elbow_angle >= 125 and is_overhead:
            extension_status = "NEARLY EXTENDED"
        elif elbow_angle >= self.DOWN_THRESHOLD:
            extension_status = "PRESSING"
        else:
            extension_status = "START POSITION"

        if self.is_visible(landmarks, shoulder_idx, hip_idx, min_visibility=self.MIN_VISIBILITY):
            back_angle = 180.0 - self.torso_lean_angle(landmarks, shoulder_idx, hip_idx)
            if back_angle >= 160:
                back_arch_status = "Neutral"
            elif back_angle >= 140:
                back_arch_status = "Slight Arch"
            else:
                back_arch_status = "Excessive Arch"
        else:
            back_arch_status = "N/A"

        return {
            "reps": self.reps,
            "elbow_angle": int(elbow_angle),
            "extension_status": extension_status,
            "back_arch_status": back_arch_status,
        }
