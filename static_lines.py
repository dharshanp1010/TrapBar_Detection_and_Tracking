
from bar_continuity import angle_difference
from optical_flow import is_vmoving


STATIC_MIN_OBS = 30
STATIC_DX = 0.10
STATIC_DY = 0.03
STATIC_SEP = 0.06


def is_static(c, history):

    if is_vmoving(c):
        return False

    length = c[2]

    bx = max(3, STATIC_DX * length)
    by = max(2, STATIC_DY * length)

    count = 0

    for candidates in history:

        stationary = any(
            abs(c[0] - q[0]) <= bx
            and abs(c[1] - q[1]) <= by
            and angle_difference(c[3], q[3]) <= 12
            and not is_vmoving(q)
            for q in candidates
        )

        moving = any(
            abs(q[1] - c[1]) > STATIC_SEP * length
            and is_vmoving(q)
            for q in candidates
        )

        if stationary and moving:
            count += 1

    return count >= STATIC_MIN_OBS
