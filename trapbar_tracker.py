import math
from collections import deque

from trapbar_detector import TrapBarDetector
from optical_flow import is_vmoving
from bar_continuity import BarContinuity, angle_difference
from path_selector import match_paths
from static_lines import is_static


def duplicate(a, b):

    if angle_difference(a[3], b[3]) > 12:
        return False

    r = math.radians(a[3])

    dx = b[0] - a[0]
    dy = b[1] - a[1]

    along = dx * math.cos(r) + dy * math.sin(r)
    across = abs(-dx * math.sin(r) + dy * math.cos(r))

    overlap = (
        min(a[2] / 2, along + b[2] / 2)
        - max(-a[2] / 2, along - b[2] / 2)
    )

    return (
        across <= max(4, 0.05 * min(a[2], b[2]))
        and overlap >= 0.6 * min(a[2], b[2])
    )


class TrapBarTracker:

    def __init__(self, fps):

        self.detector = TrapBarDetector()

        self.tracks = []
        self.lost_tracks = []

        self.next_id = 1
        self.frame_id = -1

        self.max_gap = max(1, int(1.5 * fps))

        self.history = deque(
            maxlen=max(1, int(60 * fps))
        )

    def step(self, frame):

        self.frame_id += 1

        raw = self.detector.detect(frame)

        candidates = []

        # Duplicate rejection
        for c in sorted(raw, key=lambda c: c[4], reverse=True):

            if not any(duplicate(c, q) for q in candidates):
                candidates.append(c)

        # Static detection
        self.history.append(candidates)

        static_candidates = [
            c for c in candidates
            if not is_vmoving(c)
            and is_static(c, self.history)
        ]

        candidates = [
            c for c in candidates
            if c not in static_candidates
        ]

        # Preserve missing proven tracks
        active_tracks = []

        for track in self.tracks:

            expired = (
                self.frame_id - track.last_frame
                > self.max_gap
            )

            static = any(
                duplicate(track.ref, c)
                for c in static_candidates
            )

            if expired or static:

                if track.proven:
                    self.lost_tracks.append(track)

            else:
                active_tracks.append(track)

        self.tracks = active_tracks

        # Match active tracks
        matches = match_paths(
            self.tracks,
            candidates,
            self.frame_id
        )

        visible = []
        used = set()

        for track, index in zip(self.tracks, matches):

            if index is None:
                continue

            c = candidates[index]

            track.update(c, self.frame_id)

            visible.append((track, c))
            used.add(index)

        # Collect unmatched detections
        remaining = [
            j for j in range(len(candidates))
            if j not in used
        ]

        remaining_candidates = [
            candidates[j] for j in remaining
        ]

        # Recover lost tracks
        lost_matches = match_paths(
            self.lost_tracks,
            remaining_candidates,
            self.frame_id
        )

        recovered = []

        for track, index in zip(
            self.lost_tracks, lost_matches
        ):

            if index is None:
                continue

            if len(self.tracks) >= 3:
                break

            j = remaining[index]
            c = candidates[j]

            track.update(c, self.frame_id)

            self.tracks.append(track)
            recovered.append(track)

            visible.append((track, c))
            used.add(j)

        self.lost_tracks = [
            track for track in self.lost_tracks
            if track not in recovered
        ]

        # Collect detections still unmatched
        remaining = [
            j for j in range(len(candidates))
            if j not in used
        ]

        remaining.sort(
            key=lambda j: (
                candidates[j][4]
                + 0.2 * is_vmoving(candidates[j])
            ),
            reverse=True
        )

        # Create new tracks only after recovery
        for j in remaining:

            if len(self.tracks) + len(self.lost_tracks) >= 3:
                break

            c = candidates[j]

            track = BarContinuity(
                self.next_id, c, self.frame_id
            )

            self.next_id += 1

            self.tracks.append(track)
            visible.append((track, c))

        return raw, [
            (track.id, c) for track, c in visible
        ]