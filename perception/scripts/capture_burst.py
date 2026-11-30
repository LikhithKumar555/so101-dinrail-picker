"""Burst of a STATIC scene for measuring the camera (step R.1) - run this on WINDOWS.

  Windows PowerShell:
    python capture_burst.py --out D:\\so101_data\\camera_burst

Uses only OpenCV + NumPy (no project packages), like the other capture scripts. Same camera
settings as the calibration and the sheet test: 1280 x 720, autofocus off.

Why a burst: every pixel sees the same light in every frame, so whatever changes from frame to
frame is noise. Its variance at each grey level gives the sensor's noise curve (photon transfer).
The average of the burst is a noise-free photo for measuring blur and colour.

Set-up:
  - the printed test sheet FLAT on the table, the whole sheet in view, 30 - 40 cm away
    (the same scale as the sheet test; the checkerboard must be found: green text)
  - normal room light, no direct sun on the sheet (white paper must not be clipped: the
    "clipped" readout should stay below 1 %)
  - nothing moves: no hands, no shadows, do not touch the laptop. SPACE starts a countdown,
    so the key press itself does not shake the camera.
Keys:
  SPACE  countdown, then capture --frames frames into a new folder burst_<time>/
  q      quit
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np

COLS, ROWS = 7, 4                                    # inner corners of the sheet's checkerboard


def fourcc_text(cap) -> str:
    v = int(cap.get(cv2.CAP_PROP_FOURCC))
    return "".join(chr((v >> 8 * i) & 0xFF) for i in range(4)).strip("\x00") or "?"


def camera_properties(cap) -> dict:
    names = ["FRAME_WIDTH", "FRAME_HEIGHT", "FPS", "EXPOSURE", "AUTO_EXPOSURE", "GAIN",
             "BRIGHTNESS", "CONTRAST", "AUTO_WB", "WB_TEMPERATURE", "AUTOFOCUS", "FOCUS"]
    props = {n: float(cap.get(getattr(cv2, "CAP_PROP_" + n))) for n in names}
    props["FOURCC"] = fourcc_text(cap)
    return props


def board_found(gray) -> bool:
    small = cv2.resize(gray, None, fx=0.5, fy=0.5)
    ok, _ = cv2.findChessboardCorners(small, (COLS, ROWS), flags=cv2.CALIB_CB_FAST_CHECK)
    return bool(ok)


def main(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(a.camera, cv2.CAP_DSHOW)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, a.width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, a.height)
    cap.set(cv2.CAP_PROP_AUTOFOCUS, 0)               # a changing focus changes blur and intrinsics
    if not cap.isOpened():
        raise SystemExit(f"camera {a.camera} not found")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"camera {a.camera}: {w} x {h}, stream format {fourcc_text(cap)}")
    if (w, h) != (a.width, a.height):
        print(f"WARNING: asked for {a.width} x {a.height}, got {w} x {h} - the calibration needs the same size")

    while True:
        ok, frame = cap.read()
        if not ok:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        found = board_found(gray)
        clipped = 100.0 * np.mean(frame.max(axis=2) >= 254)
        view = frame.copy()
        colour = (0, 200, 0) if found and clipped < 1.0 else (0, 0, 255)
        cv2.putText(view, f"board {'found' if found else 'NOT found'}   mean {gray.mean():5.1f}   "
                    f"clipped {clipped:4.1f} %", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colour, 2)
        cv2.putText(view, "SPACE: countdown + burst    q: quit", (10, h - 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        cv2.imshow("burst", view)
        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        if key != ord(" "):
            continue
        if not found:
            print("checkerboard not found - move the camera or the sheet")
            continue

        # countdown: let the laptop stop shaking from the key press, and auto exposure settle
        t_end = time.time() + a.delay
        while time.time() < t_end:
            ok, frame = cap.read()
            view = frame.copy()
            cv2.putText(view, f"hands off: {t_end - time.time():3.1f} s", (10, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)
            cv2.imshow("burst", view)
            cv2.waitKey(1)
        # (no exposure lock: on this webcam DirectShow's manual mode jumped to a wrong exposure
        #  in the middle of a burst - 500 % brightness change. Auto exposure drifts < 1.3 % within
        #  a burst, and measure_camera_model.py removes that drift.)

        folder = out / time.strftime("burst_%Y%m%d_%H%M%S")
        folder.mkdir()
        frames, stamps = [], []
        while len(frames) < a.frames:
            ok, frame = cap.read()
            if ok:
                frames.append(frame)
                stamps.append(time.time())
        for i, f in enumerate(frames):            # PNG: lossless, the noise must stay as it is
            cv2.imwrite(str(folder / f"frame_{i:03d}.png"), f)
        means = [float(f.mean()) for f in frames]
        meta = {"frames": len(frames), "seconds": round(stamps[-1] - stamps[0], 3),
                "frame_means": [round(m, 3) for m in means],
                "camera": camera_properties(cap)}
        (folder / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"saved {len(frames)} frames to {folder}  ({meta['seconds']} s, "
              f"brightness {min(means):.1f} .. {max(means):.1f})")
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", required=True)
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--frames", type=int, default=30)
    p.add_argument("--delay", type=float, default=3.0, help="countdown before the burst [s]")
    main(p.parse_args())
