import math
from core.base_exercise import BaseExercise


class BicepsCurlDetector(BaseExercise):
    UP_THRESHOLD = 50
    DOWN_THRESHOLD = 140
    MIN_VISIBILITY = 0.5

    LEFT_SHOULDER = 11
    LEFT_ELBOW = 13
    LEFT_WRIST = 15
    RIGHT_SHOULDER = 12
    RIGHT_ELBOW = 14
    RIGHT_WRIST = 16
    LEFT_HIP = 23
    RIGHT_HIP = 24

    def __init__(self):
        super().__init__()

    def reset(self) -> None:
        self.reps = 0
        self.stage = None

    def process(self, landmarks) -> dict:
        left_ok = self.is_visible(
            landmarks, self.LEFT_SHOULDER, self.LEFT_ELBOW, self.LEFT_WRIST,
            min_visibility=self.MIN_VISIBILITY,
        )
        right_ok = self.is_visible(
            landmarks, self.RIGHT_SHOULDER, self.RIGHT_ELBOW, self.RIGHT_WRIST,
            min_visibility=self.MIN_VISIBILITY,
        )

        left_angle = self.calculate_angle(
            self.get_point(landmarks, self.LEFT_SHOULDER),
            self.get_point(landmarks, self.LEFT_ELBOW),
            self.get_point(landmarks, self.LEFT_WRIST),
        )
        right_angle = self.calculate_angle(
            self.get_point(landmarks, self.RIGHT_SHOULDER),
            self.get_point(landmarks, self.RIGHT_ELBOW),
            self.get_point(landmarks, self.RIGHT_WRIST),
        )

        key_landmarks_visible = left_ok or right_ok

        if left_ok and right_ok:
            if left_angle <= right_angle:
                elbow_angle = left_angle
                shoulder_idx, elbow_idx = self.LEFT_SHOULDER, self.LEFT_ELBOW
            else:
                elbow_angle = right_angle
                shoulder_idx, elbow_idx = self.RIGHT_SHOULDER, self.RIGHT_ELBOW
        elif left_ok:
            elbow_angle = left_angle
            shoulder_idx, elbow_idx = self.LEFT_SHOULDER, self.LEFT_ELBOW
        elif right_ok:
            elbow_angle = right_angle
            shoulder_idx, elbow_idx = self.RIGHT_SHOULDER, self.RIGHT_ELBOW
        else:
            if landmarks[self.LEFT_ELBOW].visibility >= landmarks[self.RIGHT_ELBOW].visibility:
                elbow_angle = left_angle
                shoulder_idx, elbow_idx = self.LEFT_SHOULDER, self.LEFT_ELBOW
            else:
                elbow_angle = right_angle
                shoulder_idx, elbow_idx = self.RIGHT_SHOULDER, self.RIGHT_ELBOW

        if key_landmarks_visible:
            if self.stage is None:
                if elbow_angle < self.UP_THRESHOLD:
                    self.stage = "up"
                elif elbow_angle > self.DOWN_THRESHOLD:
                    self.stage = "down"

            elif self.stage == "down":
                if elbow_angle < self.UP_THRESHOLD:
                    self.stage = "up"

            elif self.stage == "up":
                if elbow_angle > self.DOWN_THRESHOLD:
                    self.stage = "down"
                    self.reps += 1
                    print(f"✅ REP: {self.reps} | ANGLE: {elbow_angle:.1f}°")

        if key_landmarks_visible:
            sx, sy = self.get_point(landmarks, shoulder_idx)
            ex, ey = self.get_point(landmarks, elbow_idx)
            upper_arm_len = math.hypot(ex - sx, ey - sy)
            drift_ratio = abs(ex - sx) / upper_arm_len if upper_arm_len > 0 else 0.0
            shoulder_status = "STABLE" if drift_ratio <= 0.35 else "ELBOW DRIFTING"
        else:
            shoulder_status = "N/A"

        both_torso_visible = self.is_visible(
            landmarks,
            self.LEFT_SHOULDER, self.RIGHT_SHOULDER, self.LEFT_HIP, self.RIGHT_HIP,
            min_visibility=self.MIN_VISIBILITY,
        )
        left_torso_visible = self.is_visible(
            landmarks, self.LEFT_SHOULDER, self.LEFT_HIP, min_visibility=self.MIN_VISIBILITY
        )
        right_torso_visible = self.is_visible(
            landmarks, self.RIGHT_SHOULDER, self.RIGHT_HIP, min_visibility=self.MIN_VISIBILITY
        )

        if both_torso_visible:
            dx = ((landmarks[self.LEFT_SHOULDER].x + landmarks[self.RIGHT_SHOULDER].x) / 2) - (
                (landmarks[self.LEFT_HIP].x + landmarks[self.RIGHT_HIP].x) / 2
            )
            dy = ((landmarks[self.LEFT_SHOULDER].y + landmarks[self.RIGHT_SHOULDER].y) / 2) - (
                (landmarks[self.LEFT_HIP].y + landmarks[self.RIGHT_HIP].y) / 2
            )
            torso_angle_from_vertical = self._safe_angle(dx, dy)
            swing_status = "NO SWING" if torso_angle_from_vertical <= 15 else "SWINGING"
        elif left_torso_visible:
            torso_angle_from_vertical = self.torso_lean_angle(landmarks, self.LEFT_SHOULDER, self.LEFT_HIP)
            swing_status = "NO SWING" if torso_angle_from_vertical <= 15 else "SWINGING"
        elif right_torso_visible:
            torso_angle_from_vertical = self.torso_lean_angle(landmarks, self.RIGHT_SHOULDER, self.RIGHT_HIP)
            swing_status = "NO SWING" if torso_angle_from_vertical <= 15 else "SWINGING"
        else:
            swing_status = "N/A"

        return {
            "reps": self.reps,
            "elbow_angle": int(elbow_angle),
            "shoulder_status": shoulder_status,
            "swing_status": swing_status,
        }

    def _safe_angle(self, dx, dy):
        return math.degrees(math.atan2(abs(dx), abs(dy))) if dy != 0 else 0.0
