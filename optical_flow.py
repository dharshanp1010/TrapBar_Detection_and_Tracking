import cv2
import numpy as np
import math


FLOW_SCALE = 0.25
FLOW_SAMPLES = 25
V_FLOW_MIN = 0.3
VH_RATIO = 1.5


def compute_flow(prev, cur):

    prev = cv2.resize(
        prev, None,
        fx=FLOW_SCALE,
        fy=FLOW_SCALE,
        interpolation=cv2.INTER_AREA)

    cur = cv2.resize(
        cur, None,
        fx=FLOW_SCALE,
        fy=FLOW_SCALE,
        interpolation=cv2.INTER_AREA)

    flow = cv2.calcOpticalFlowFarneback(
        prev, cur, None,
        0.5, 3, 15, 3, 5, 1.2, 0)

    return flow / FLOW_SCALE


def line_flow(flow, cx, cy, ln, ang):

    if flow is None:
        return 0.0, 0.0

    a = math.radians(ang)

    ux, uy = math.cos(a), math.sin(a)
    nx, ny = -uy, ux

    ts = np.linspace(-0.4, 0.4, FLOW_SAMPLES) * ln

    xs, ys = [], []

    for off in (-4.0, 0.0, 4.0):

        xs.append(cx + ts * ux + off * nx)
        ys.append(cy + ts * uy + off * ny)

    xs = np.concatenate(xs) * FLOW_SCALE
    ys = np.concatenate(ys) * FLOW_SCALE

    hh, ww = flow.shape[:2]

    ok = (
        (xs >= 0) & (xs < ww) &
        (ys >= 0) & (ys < hh)
    )

    if ok.sum() < 5:
        return 0.0, 0.0

    v = flow[
        ys[ok].astype(int),
        xs[ok].astype(int)
    ]

    vy = abs(float(np.median(v[:, 1])))
    vx = abs(float(np.median(v[:, 0])))

    return vy, vx


def is_vmoving(c):

    vy, vx = c[5], c[6]

    return vy >= V_FLOW_MIN and vy >= VH_RATIO * vx