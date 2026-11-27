from core.base_exercise import BaseExercise


class LungesDetector(BaseExercise):
    DOWN_THRESHOLD = 90  # ✅ Changed
    UP_THRESHOLD = 140  # ✅ Changed
    MIN_VISIBILITY = 0.5  # ✅ Changed

    LEFT_HIP = 23
    LEFT_KNEE = 25
    LEFT_ANKLE = 27
    RIGHT_HIP = 24
    RIGHT_KNEE = 26
    RIGHT_ANKLE = 28
    LEFT_SHOULDER = 11
    RIGHT_SHOULDER = 12

    def __init__(self):
        super().__init__()
        self._active_side = None

    def reset(self) -> None:
        self.reps = 0
        self.stage = None
        self._active_side = None

    def process(self, landmarks) -> dict:
        left_ok = self.is_visible(
            landmarks, self.LEFT_HIP, self.LEFT_KNEE, self.LEFT_ANKLE,
            min_visibility=self.MIN_VISIBILITY,
        )
        right_ok = self.is_visible(
            landmarks, self.RIGHT_HIP, self.RIGHT_KNEE, self.RIGHT_ANKLE,
            min_visibility=self.MIN_VISIBILITY,
        )

        left_knee_angle = self.calculate_angle(
            self.get_point(landmarks, self.LEFT_HIP),
            self.get_point(landmarks, self.LEFT_KNEE),
            self.get_point(landmarks, self.LEFT_ANKLE),
        )
        right_knee_angle = self.calculate_angle(
            self.get_point(landmarks, self.RIGHT_HIP),
            self.get_point(landmarks, self.RIGHT_KNEE),
            self.get_point(landmarks, self.RIGHT_ANKLE),
        )

        key_landmarks_visible = left_ok or right_ok

        if left_ok and right_ok:
            if self.stage == "down" and self._active_side in ("left", "right"):
                side = self._active_side
            else:
                side = "left" if left_knee_angle <= right_knee_angle else "right"
        elif left_ok:
            side = "left"
        elif right_ok:
            side = "right"
        else:
            side = "left" if landmarks[self.LEFT_KNEE].visibility >= landmarks[self.RIGHT_KNEE].visibility else "right"

        self._active_side = side

        if side == "left":
            front_knee_angle = left_knee_angle
            front_hip_idx = self.LEFT_HIP
            shoulder_idx_for_torso = self.LEFT_SHOULDER
        else:
            front_knee_angle = right_knee_angle
            front_hip_idx = self.RIGHT_HIP
            shoulder_idx_for_torso = self.RIGHT_SHOULDER

        if key_landmarks_visible:
            if self.stage is None:
                if front_knee_angle < self.DOWN_THRESHOLD:
                    self.stage = "down"
                elif front_knee_angle > self.UP_THRESHOLD:
                    self.stage = "up"

            elif self.stage == "up":
                if front_knee_angle < self.DOWN_THRESHOLD:
                    self.stage = "down"

            elif self.stage == "down":
                if front_knee_angle > self.UP_THRESHOLD:
                    self.stage = "up"
                    self.reps += 1
                    print(f"✅ REP: {self.reps} | ANGLE: {front_knee_angle:.1f}°")

        torso_visible = self.is_visible(
            landmarks, shoulder_idx_for_torso, front_hip_idx, min_visibility=self.MIN_VISIBILITY
        )
        if torso_visible:
            torso_angle = 180.0 - self.torso_lean_angle(landmarks, shoulder_idx_for_torso, front_hip_idx)
        else:
            torso_angle = 0.0

        both_torso_visible = self.is_visible(
            landmarks,
            self.LEFT_SHOULDER, self.RIGHT_SHOULDER, self.LEFT_HIP, self.RIGHT_HIP,
            min_visibility=self.MIN_VISIBILITY,
        )

        if both_torso_visible:
            shoulder_mid_x = (landmarks[self.LEFT_SHOULDER].x + landmarks[self.RIGHT_SHOULDER].x) / 2
            hip_mid_x = (landmarks[self.LEFT_HIP].x + landmarks[self.RIGHT_HIP].x) / 2
            shoulder_mid_y = (landmarks[self.LEFT_SHOULDER].y + landmarks[self.RIGHT_SHOULDER].y) / 2
            hip_mid_y = (landmarks[self.LEFT_HIP].y + landmarks[self.RIGHT_HIP].y) / 2

            shoulder_width = abs(landmarks[self.LEFT_SHOULDER].x - landmarks[self.RIGHT_SHOULDER].x)
            torso_height = abs(shoulder_mid_y - hip_mid_y)

            if torso_height > 0 and shoulder_width / torso_height > 0.35:
                lateral_ratio = abs(shoulder_mid_x - hip_mid_x) / shoulder_width
                balance_status = "BALANCED" if lateral_ratio <= 0.35 else "OFF BALANCE"
            else:
                balance_status = "BALANCED" if torso_angle >= 150 else "OFF BALANCE"
        elif torso_visible:
            balance_status = "BALANCED" if torso_angle >= 150 else "OFF BALANCE"
        else:
            balance_status = "N/A"

        return {
            "reps": self.reps,
            "front_knee_angle": int(front_knee_angle),
            "torso_angle": int(torso_angle),
            "balance_status": balance_status,
        }
