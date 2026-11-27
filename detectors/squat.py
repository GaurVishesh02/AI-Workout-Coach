from core.base_exercise import BaseExercise


class SquatDetector(BaseExercise):
    DOWN_THRESHOLD = 90  # ✅ Changed
    UP_THRESHOLD = 150  # ✅ Changed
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
        self._min_knee_angle = None
        self._reached_depth = False

    def reset(self):
        self.reps = 0
        self.stage = None
        self._active_side = None
        self._min_knee_angle = None
        self._reached_depth = False

    def process(self, landmarks):
        side, key_landmark_visible = self.select_side(
            landmarks,
            (self.LEFT_HIP, self.LEFT_KNEE, self.LEFT_ANKLE),
            (self.RIGHT_HIP, self.RIGHT_KNEE, self.RIGHT_ANKLE),
            preferred_side=self._active_side,
            min_visibility=self.MIN_VISIBILITY,
        )
        self._active_side = side

        if side == "left":
            hip_idx, knee_idx, ankle_idx, shoulder_idx = (
                self.LEFT_HIP, self.LEFT_KNEE, self.LEFT_ANKLE, self.LEFT_SHOULDER
            )
        else:
            hip_idx, knee_idx, ankle_idx, shoulder_idx = (
                self.RIGHT_HIP, self.RIGHT_KNEE, self.RIGHT_ANKLE, self.RIGHT_SHOULDER
            )

        knee_angle = self.calculate_angle(
            self.get_point(landmarks, hip_idx),
            self.get_point(landmarks, knee_idx),
            self.get_point(landmarks, ankle_idx),
        )

        if self.is_visible(landmarks, shoulder_idx, hip_idx, min_visibility=self.MIN_VISIBILITY):
            back_angle = 180.0 - self.torso_lean_angle(landmarks, shoulder_idx, hip_idx)
        else:
            back_angle = 0.0

        if key_landmark_visible:
            if self.stage is None:
                if knee_angle < self.DOWN_THRESHOLD:
                    self.stage = "down"
                    self._reached_depth = True
                    self._min_knee_angle = knee_angle
                elif knee_angle > self.UP_THRESHOLD:
                    self.stage = "up"
                    self._reached_depth = False
                    self._min_knee_angle = None

            elif self.stage == "up":
                if knee_angle < self.UP_THRESHOLD:
                    if self._min_knee_angle is None or knee_angle < self._min_knee_angle:
                        self._min_knee_angle = knee_angle
                else:
                    self._min_knee_angle = None
                    self._reached_depth = False

                if knee_angle < self.DOWN_THRESHOLD:
                    self.stage = "down"
                    self._reached_depth = True

            elif self.stage == "down":
                if self._min_knee_angle is None or knee_angle < self._min_knee_angle:
                    self._min_knee_angle = knee_angle
                if knee_angle > self.UP_THRESHOLD:
                    self.stage = "up"
                    self.reps += 1
                    self._reached_depth = False
                    self._min_knee_angle = None
                    print(f"✅ REP: {self.reps} | ANGLE: {knee_angle:.1f}°")

        if not key_landmark_visible:
            depth_status = "N/A"
        elif knee_angle >= self.UP_THRESHOLD:
            depth_status = "STANDING"
        elif self._reached_depth or knee_angle <= self.DOWN_THRESHOLD:
            depth_status = "GOOD DEPTH"
        elif (
            self._min_knee_angle is not None
            and self._min_knee_angle < self.UP_THRESHOLD - 15
            and knee_angle > self._min_knee_angle + 6
        ):
            depth_status = "TOO HIGH"
        else:
            depth_status = "SQUATTING"

        return {
            "reps": self.reps,
            "knee_angle": int(knee_angle),
            "back_angle": int(back_angle),
            "depth_status": depth_status
        }
