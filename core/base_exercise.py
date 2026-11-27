import math
from abc import ABC, abstractmethod

class BaseExercise(ABC):
    def __init__(self):
        self.reps = 0
        self.stage= None
        
    def calculate_angle(self, a, b, c):
        ax, ay = a[0] - b[0], a[1] - b[1]
        cx, cy = c[0] - b[0], c[1] - b[1]
        
        dot= ax* cx + ay * cy
        
        mag_a = math.sqrt(ax ** 2 + ay ** 2)
        mag_c = math.sqrt(cx ** 2 + cy ** 2)
        
        if mag_a * mag_c == 0:
            return 0.0
        
        cos_angle = max(-1.0, min(1.0, dot / (mag_a * mag_c)))
        
        return math.degrees(math.acos(cos_angle))
                
    def get_point(self, landmarks, idx):
        p = landmarks[idx]
        return (p.x, p.y)

    def is_visible(self, landmarks, *indices, min_visibility=0.5):
        return all(landmarks[idx].visibility >= min_visibility for idx in indices)

    def torso_lean_angle(self, landmarks, shoulder_idx, hip_idx):
        """Return torso angle in degrees from vertical (0 = upright, 90 = horizontal)."""
        dx = landmarks[shoulder_idx].x - landmarks[hip_idx].x
        dy = landmarks[shoulder_idx].y - landmarks[hip_idx].y
        if dy == 0:
            return 90.0 if dx != 0 else 0.0
        return math.degrees(math.atan2(abs(dx), abs(dy)))

    def select_side(self, landmarks, left_indices, right_indices, preferred_side=None, min_visibility=0.5):
        """Pick 'left' or 'right' prioritizing fully-visible sides and avoiding mid-rep jitter."""
        left_ok = self.is_visible(landmarks, *left_indices, min_visibility=min_visibility)
        right_ok = self.is_visible(landmarks, *right_indices, min_visibility=min_visibility)

        if left_ok and right_ok:
            if preferred_side in ("left", "right"):
                return preferred_side, True
            left_avg = sum(landmarks[i].visibility for i in left_indices) / len(left_indices)
            right_avg = sum(landmarks[i].visibility for i in right_indices) / len(right_indices)
            return ("left" if left_avg >= right_avg else "right"), True

        if left_ok:
            return "left", True
        if right_ok:
            return "right", True

        left_avg = sum(landmarks[i].visibility for i in left_indices) / len(left_indices)
        right_avg = sum(landmarks[i].visibility for i in right_indices) / len(right_indices)
        return ("left" if left_avg >= right_avg else "right"), False
        
    @abstractmethod
    def process(self, landmarks):
        pass
    
    @abstractmethod
    def reset(self):
        pass