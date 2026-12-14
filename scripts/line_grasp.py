"""Contact-gated, no-slip point grasp for a Panda parallel jaw. Distances in metres."""
from dataclasses import dataclass

import numpy as np


@dataclass
class Pinch:
    # Panda pad_1: 8.5 mm half-width/height and 1.5 mm inset from finger joint.
    pad_half: float = .0085
    pad_inset: float = .0015
    max_radius: float = .006
    max_speed: float = .18
    closed_gap: float = .009
    dwell: int = 3
    ready: int = 0
    offset: np.ndarray | None = None

    def observe(self, point, center, rotation, fingers, relative_speed):
        """Check the designated vertex, never substitute an unrelated layer or vertex."""
        if self.offset is not None:
            raise RuntimeError("release before reacquiring")
        local = rotation.T @ (point - center)
        left, right = np.asarray(fingers) + self.pad_inset
        inside = (abs(local[0]) <= self.pad_half and abs(local[2] + .0005) <= self.pad_half
                  and -right < local[1] < left)
        aligned = inside and np.linalg.norm(local) <= self.max_radius and relative_speed <= self.max_speed
        self.ready = self.ready + 1 if aligned and left + right <= self.closed_gap else 0
        if self.ready >= self.dwell:
            self.offset = local.copy()
        return self.offset is not None

    def target(self, center, rotation):
        if self.offset is None:
            raise RuntimeError("no cloth between the fingers")
        return center + rotation @ self.offset

    def release(self):
        self.offset = None
        self.ready = 0
