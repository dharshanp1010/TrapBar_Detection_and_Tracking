import argparse
import csv
import math
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from bar_velocity import BarVelocity
from trapbar_tracker import TrapBarTracker


WIDTH, HEIGHT = 1280, 720
WINDOW = "Trap bar tracking"
GREEN = (0, 255, 0)


def draw_tracks(frame, tracked):
    for track_id, section in tracked:
        cx, cy, length, angle = section[:4]
        radians = math.radians(angle)
        dx = length / 2 * math.cos(radians)
        dy = length / 2 * math.sin(radians)
        start = (round(cx - dx), round(cy - dy))
        end = (round(cx + dx), round(cy + dy))

        cv2.line(frame, start, end, GREEN, 3, cv2.LINE_AA)
        label = (round(cx), max(20, round(cy) - 10))
        cv2.putText(frame, f"ID {track_id}", label, cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, GREEN, 2, cv2.LINE_AA)


def fit_to_window(frame):
    height, width = frame.shape[:2]
    scale = min(WIDTH / width, HEIGHT / height)
    resized = cv2.resize(frame, (round(width * scale), round(height * scale)))
    pad_x = WIDTH - resized.shape[1]
    pad_y = HEIGHT - resized.shape[0]
    return cv2.copyMakeBorder(
        resized, pad_y // 2, pad_y - pad_y // 2,
        pad_x // 2, pad_x - pad_x // 2, cv2.BORDER_CONSTANT
    )


def save_velocity(video, velocity):
    height, speed, speed_m, segment, observed, count = velocity.finish()
    output_dir = Path("outputs")
    output_dir.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    path = output_dir / f"{Path(video).stem}_velocity_{timestamp}.csv"

    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["frame", "time_s", "segment", "relative_height_px",
                         "velocity_px_s", "velocity_m_s", "observed", "sections_used"])
        for i in range(len(height)):
            writer.writerow([i, i / velocity.fps, segment[i], height[i], speed[i],
                             speed_m[i], int(observed[i]), count[i]])

    print(f"Saved {path}")
    valid = speed[np.isfinite(speed)]
    if not valid.size:
        print("No valid velocity samples.")
        return

    print(f"Mean absolute velocity: {np.abs(valid).mean():.3f} px/s")
    print(f"Peak upward velocity: {valid.max(initial=0):.3f} px/s")
    print(f"Peak downward velocity: {valid.min(initial=0):.3f} px/s")


def main():
    parser = argparse.ArgumentParser(description="Track trap bar sections and save velocity.")
    parser.add_argument("video", help="Path to the input video")
    args = parser.parse_args()

    capture = cv2.VideoCapture(args.video)
    # writer = None
    try:
        if not capture.isOpened():
            raise SystemExit(f"Cannot open video: {args.video}")

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise SystemExit("Invalid video FPS.")

        tracker = TrapBarTracker(fps)
        velocity = BarVelocity(fps)
        delay = max(1, round(1000 / fps))
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        # writer = cv2.VideoWriter("tracking.mp4", cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT))

        while True:
            success, frame = capture.read()
            if not success:
                break

            _, tracked = tracker.step(frame)
            velocity.add(tracked)
            draw_tracks(frame, tracked)
            display = fit_to_window(frame)
            # writer.write(display)
            cv2.imshow(WINDOW, display)
            if cv2.waitKey(delay) & 0xFF in (ord("q"), ord("Q")):
                break
    finally:

        capture.release()
        cv2.destroyAllWindows()

    save_velocity(args.video, velocity)


if __name__ == "__main__":
    main()
