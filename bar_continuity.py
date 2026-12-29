import math
from optical_flow import is_vmoving


def angle_difference(a, b):

    d = abs(a - b) % 180

    return min(d, 180 - d)


class BarContinuity:

    def __init__(self, track_id, candidate, frame_id):

        self.id = track_id
        self.ref = candidate
        self.last_frame = frame_id

        self.start_y = candidate[1]
        self.proven = False


    def cost(self, c, frame_id):

        gap = max(1, frame_id - self.last_frame)

        distance = math.hypot(
            c[0] - self.ref[0],
            c[1] - self.ref[1]
        )

        angle = angle_difference(c[3], self.ref[3])

        length_diff = abs(c[2] - self.ref[2])

        limit = (
            max(12, 0.35 * self.ref[2]) * min(gap, 3)
            + 0.5 * length_diff
        )

        if distance > limit or angle > 25:
            return None

        return (
            distance / limit
            + 0.4 * angle / 25
            + 0.15 * length_diff / max(c[2], self.ref[2], 1)
            - 0.1 * c[4]
            - 0.1 * is_vmoving(c)
        )


    def update(self, c, frame_id):

        self.ref = c
        self.last_frame = frame_id

        if abs(c[1] - self.start_y) >= 0.10 * c[2]:
            self.proven = True