import math
from functools import lru_cache


def match_paths(tracks, candidates, frame_id):

    costs = [
        [track.cost(c, frame_id) for c in candidates]
        for track in tracks]

    def consistent(i, j, k, l):

        t1 = tracks[i]
        t2 = tracks[k]

        if not t1.proven or not t2.proven:
            return True

        if t1.last_frame != t2.last_frame:
            return True

        if frame_id - t1.last_frame > 3:
            return True

        c1 = candidates[j]
        c2 = candidates[l]

        previous_dx = t1.ref[0] - t2.ref[0]
        previous_dy = t1.ref[1] - t2.ref[1]

        current_dx = c1[0] - c2[0]
        current_dy = c1[1] - c2[1]

        error = math.hypot(
            current_dx - previous_dx,
            current_dy - previous_dy)

        tolerance = max(
            12,
            0.25 * max(t1.ref[2], t2.ref[2]))

        return error <= tolerance

    @lru_cache(None)
    def solve(i, used, assigned):

        if i == len(tracks):
            return 0.0, ()

        cost, path = solve(
            i + 1, used, assigned
        )

        best_cost = 1.6 + cost
        best_path = (None,) + path

        for j in range(len(candidates)):

            if used & (1 << j):
                continue

            if costs[i][j] is None:
                continue

            if not all(
                consistent(i, j, k, l)
                for k, l in assigned
            ):
                continue

            cost, path = solve(
                i + 1,
                used | (1 << j),
                assigned + ((i, j),)
            )

            total = costs[i][j] + cost

            if total < best_cost:

                best_cost = total
                best_path = (j,) + path

        return best_cost, best_path

    return solve(0, 0, ())[1]