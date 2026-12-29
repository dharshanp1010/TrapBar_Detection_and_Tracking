import math

import numpy as np
from scipy.signal import savgol_filter


class BarVelocity:

    def __init__(self, fps, metres_per_pixel=None):

        if fps <= 0:
            raise ValueError("Video FPS must be positive.")

        if metres_per_pixel is not None and metres_per_pixel <= 0:
            raise ValueError("Metres per pixel must be positive.")

        self.fps = fps
        self.metres_per_pixel = metres_per_pixel
        self.max_gap = max(1, round(0.20 * fps))
        self.frames = []

    def add(self, tracked):

        self.frames.append(dict(tracked))

    def displacement(self, prev, cur):

        angle = abs(cur[3] - prev[3]) % 180
        angle = min(angle, 180 - angle)

        length = max(prev[2], cur[2])
        if length <= 0 or angle > 15:
            return None

        ratio = min(prev[2], cur[2]) / length
        r = math.radians(prev[3])

        if abs(math.cos(r)) >= 0.85:
            # Adapt the source barbell's line-height projection.
            dx = cur[0] - prev[0]

            if ratio < 0.70 or abs(dx) > 0.4 * length:
                return None

            return prev[1] - cur[1] + dx * math.tan(r)

        # A near-vertical line is not suitable for horizontal projection.
        if ratio < 0.85:
            return None

        return prev[1] - cur[1]

    def trajectory(self):

        n = len(self.frames)
        height = np.full(n, np.nan)
        segment = np.full(n, -1, dtype=int)
        count = np.zeros(n, dtype=int)

        history = {}
        last = None
        seg = -1

        for f, current in enumerate(self.frames):

            if not current:
                continue

            # Never join trajectories across a long tracking interruption.
            if last is None or f - last > self.max_gap:

                seg += 1
                height[f] = 0.0
                segment[f] = seg
                history = {
                    i: (f, c) for i, c in current.items()
                }
                count[f] = len(current)
                last = f
                continue

            estimates = []

            for i, c in current.items():

                if i not in history:
                    continue

                old_f, old_c = history[i]
                gap = f - old_f

                if gap > self.max_gap:
                    continue

                dy = self.displacement(old_c, c)

                if dy is not None:
                    estimates.append(
                        (i, gap, height[old_f] + dy, c[2])
                    )

            all_estimates = estimates
            # Prefer consecutive-frame observations over gap recovery.
            direct = [e for e in estimates if e[1] == 1]
            if direct:
                estimates = direct

            if not estimates:
                continue

            values = np.array([e[2] for e in estimates])
            centre = np.median(values)

            tolerance = max(
                2.0, 0.05 * np.median([e[3] for e in estimates])
            )

            inliers = [
                e for e in estimates
                if abs(e[2] - centre) <= tolerance
            ]

            # Require a majority when multiple sections disagree.
            if len(inliers) <= len(estimates) / 2:
                continue

            height[f] = np.median([e[2] for e in inliers])
            segment[f] = seg
            count[f] = len(inliers)
            last = f

            # Refresh other recovered IDs if they agree with the trajectory.
            valid_ids = {
                e[0] for e in all_estimates
                if abs(e[2] - height[f]) <= tolerance
            }

            # A stale ID can be anchored again, but never across a long gap.
            for i, c in current.items():
                if (i in valid_ids or i not in history
                        or f - history[i][0] > self.max_gap):
                    history[i] = (f, c)

        return height, segment, count

    def finish(self):

        height, segment, count = self.trajectory()
        measured = np.isfinite(height)
        velocity = np.full(len(height), np.nan)

        for seg in np.unique(segment[segment >= 0]):

            valid = np.flatnonzero(segment == seg)
            indices = np.arange(valid[0], valid[-1] + 1)

            # Interpolate only inside a continuous segment.
            y = np.interp(indices, valid, height[valid])
            segment[indices] = seg

            # Same time-based Savitzky-Golay window as the source.
            window = max(3, round(self.fps * 13 / 30) | 1)
            window = min(window, len(y) if len(y) % 2 else len(y) - 1)

            if window >= 3:
                y = savgol_filter(y, window, 2)

            height[indices] = y

            # Do not differentiate across separate segments.
            velocity[indices[1:]] = np.diff(y) * self.fps

        velocity_m = np.full(len(height), np.nan)

        if self.metres_per_pixel is not None:
            velocity_m = velocity * self.metres_per_pixel

        return height, velocity, velocity_m, segment, measured, count
