import cv2
import numpy as np
import math
from collections import deque
from pathlib import Path
from ultralytics import YOLO
from optical_flow import compute_flow, line_flow


class TrapBarDetector:

    def __init__(self):

        self.model = YOLO(
            Path(__file__).resolve().parent / "models" / "trapbar_best.pt"
        )

        self.gray = deque(maxlen=3)

        self.clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

    def detect(self, frame):

        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        g = self.clahe.apply(g)

        self.gray.append(g)

        n = len(self.gray)

        i0 = max(0, n - 3)
        i1 = max(0, n - 2)

        stack = np.stack([
            self.gray[i0],
            self.gray[i1],
            self.gray[-1]
        ], axis=2)

        flow = compute_flow(
            self.gray[-2], g
        ) if n > 1 else None

        result = self.model.predict(
            stack,
            imgsz=640,
            conf=0.25,
            iou=0.3,
            max_det=10,
            device=0,
            verbose=False
        )[0]

        obb = result.obb

        if obb is None or len(obb) == 0:
            return []

        boxes = obb.xywhr.cpu().numpy()
        scores = obb.conf.cpu().numpy()

        candidates = []

        for (cx, cy, w, h, r), cf in zip(boxes, scores):

            ln = max(float(w), float(h))

            ang = math.degrees(float(r))

            if h > w:
                ang += 90

            vy, vx = line_flow(flow, cx, cy, ln, ang)

            candidates.append((
                float(cx),
                float(cy),
                ln,
                ang,
                float(cf),
                vy,
                vx
            ))

        return candidates
