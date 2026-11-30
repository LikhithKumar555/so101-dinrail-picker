"""One-episode demo of the camera-driven pick-and-place (simulation, headless).

  python perception/scripts/demo.py                    # writes demo_output/
  docker compose run --rm demo                         # the same inside Docker

The fixed camera takes an overhead image, the YOLO detector finds the blocks, each detection is
turned into a 3D pose with the hand-eye-calibrated camera, and the arm picks the three blocks
(5.2 / 8.2 / 12.2 mm) with its own IK and places them on the DIN rail. Nothing about the blocks
is read from the simulator, except to score the result.

Output: pick_place.gif (front view, 3x speed) and detections.png (the first overhead image with
the detected top faces, their measured width, and the chosen block). Exit code 0 only if all
three blocks are placed.
"""
import argparse
import sys
from pathlib import Path

import cv2
import mujoco
import numpy as np
from PIL import Image

from run_camera_pick_place import H, W, load_handeye_camera
from so101_perception.pose_estimation import BlockLocalizer
from so101_sim.pick_place import GRIPPER_PARKED, SimRobot, pick_and_place
from so101_sim.scene import (BLOCK_HEIGHT, BLOCKS, PARK_Q, SLOT_SITES, body_pose, load_scene,
                             placement_error, ready_q, reset)

ROOT = Path(__file__).resolve().parents[2]
WIDTHS_MM = np.array([b.width for b in BLOCKS]) * 1000


class FrameRecorder:
    """Renders the 'front' camera every 1/fps simulated seconds (called after each physics step)."""

    def __init__(self, model, fps=8, size=(320, 240)):
        self.renderer = mujoco.Renderer(model, height=size[1], width=size[0])
        self.period, self.next_t, self.frames = 1.0 / fps, 0.0, []

    def __call__(self, model, data):
        if data.time >= self.next_t:
            self.renderer.update_scene(data, camera="front")
            # no shadows / reflections: 3x faster on a CPU renderer (Docker has no GPU)
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_SHADOW] = 0
            self.renderer.scene.flags[mujoco.mjtRndFlag.mjRND_REFLECTION] = 0
            self.frames.append(self.renderer.render().copy())
            self.next_t += self.period

    def save_gif(self, path: Path, speedup: float = 3.0):
        imgs = [Image.fromarray(f) for f in self.frames]
        imgs[0].save(path, save_all=True, append_images=imgs[1:], loop=0,
                     duration=int(1000 * self.period / speedup))


def block_type(p, width_tol_mm: float) -> int:
    """Two cues for the block type: the measured width decides when it is unambiguous,
    otherwise the detector's class (same rule as run_camera_pick_place.py)."""
    d = np.abs(WIDTHS_MM - p.width_mm)
    return int(np.argmin(d)) if d.min() < width_tol_mm else p.cls


def top_face_px(cam, p) -> np.ndarray:
    """Corners of the measured top face (base frame) projected into the image."""
    c, s = np.cos(p.yaw), np.sin(p.yaw)
    along, across = np.array([c, s, 0.0]), np.array([-s, c, 0.0])
    centre = p.position + [0.0, 0.0, BLOCK_HEIGHT / 2]
    hl, hw = p.length_mm / 2000, p.width_mm / 2000
    pts = [centre + a * hl * along + b * hw * across for a, b in ((1, 1), (1, -1), (-1, -1), (-1, 1))]
    return cam.project(np.array(pts)).reshape(-1, 2)


def _text(img, text, org, scale=0.5):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (25, 25, 25), 1, cv2.LINE_AA)


def draw_detections(image, cam, poses, chosen) -> np.ndarray:
    """Detected top faces with the width measured in 3D under each block; green = picked first."""
    out = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    for p in poses:
        colour = (48, 200, 0) if p is chosen else (230, 140, 40)        # BGR: green / blue
        px = np.round(top_face_px(cam, p)).astype(np.int32)
        cv2.polylines(out, [px], True, colour, 2, cv2.LINE_AA)
        _text(out, f"{p.width_mm:.1f} mm", (int(px[:, 0].mean()) - 22, int(px[:, 1].max()) + 18))
    bar = out[:36].copy()
    cv2.rectangle(bar, (0, 0), (out.shape[1], 36), (255, 255, 255), -1)
    out[:36] = cv2.addWeighted(bar, 0.75, out[:36], 0.25, 0)
    cv2.putText(out, "Detected blocks, width measured in 3D (green: picked first)", (12, 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (25, 25, 25), 1, cv2.LINE_AA)
    return out


def main(a) -> int:
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    model, data = load_scene()
    reset(model, data, rng=np.random.default_rng(a.seed), arm_pose="park")
    renderer = mujoco.Renderer(model, height=H, width=W)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0                                    # the camera does not see slot markers
    cam = load_handeye_camera(model, data, ROOT / a.handeye)
    localizer = BlockLocalizer(ROOT / a.weights, cam, imgsz=960, conf=0.5)
    recorder = FrameRecorder(model)
    robot = SimRobot(model, data, on_step=recorder)
    robot.wait(0.5)

    n_ok = 0
    for i, (block, slot) in enumerate(zip(BLOCKS, SLOT_SITES)):
        robot.move_joints(PARK_Q, 1.5)                      # arm out of the camera's view
        robot.wait(0.3)
        renderer.update_scene(data, camera="overhead", scene_option=opt)
        image = renderer.render().copy()
        poses = localizer(image)
        cands = [p for p in poses if block_type(p, a.width_tol_mm) == i and not p.on_rail]
        chosen = max(cands, key=lambda p: p.confidence) if cands else None
        if i == 0:
            cv2.imwrite(str(out / "detections.png"), draw_detections(image, cam, poses, chosen))
        if chosen is None:
            print(f"{block.name:<10}: not detected")
            continue
        T_true = body_pose(model, data, block.name)
        e_xy = np.linalg.norm(chosen.position[:2] - T_true[:2, 3]) * 1000
        robot.move_gripper(GRIPPER_PARKED, 0.2)
        robot.move_joints(ready_q(), 1.5)
        ok, msg = pick_and_place(robot, block, slot, T_block=chosen.T_base_block())
        robot.move_joints(ready_q(), 1.0)
        e = placement_error(model, data, block.name, slot)
        n_ok += ok
        print(f"{block.name:<10} ({WIDTHS_MM[i]:4.1f} mm) -> {slot}: {'placed' if ok else 'FAILED'}  "
              f"perception error {e_xy:.2f} mm, placement error across the rail {e['across'] * 1000:+.2f} mm")
    robot.move_joints(PARK_Q, 1.5)
    renderer.close()

    recorder.save_gif(out / "pick_place.gif")
    print(f"\nPlaced {n_ok}/{len(BLOCKS)} blocks (simulation, seed {a.seed}).")
    print(f"wrote {out / 'pick_place.gif'} ({len(recorder.frames)} frames) and {out / 'detections.png'}")
    return 0 if n_ok == len(BLOCKS) else 1


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--seed", type=int, default=0, help="block placement of the episode")
    p.add_argument("--out", default="demo_output", help="output folder")
    p.add_argument("--weights", default="models/blocks_obb.pt")
    p.add_argument("--handeye", default="perception/calibration/handeye_sim.yaml")
    p.add_argument("--width-tol-mm", type=float, default=1.5,
                   help="max difference between measured and nominal block width")
    sys.exit(main(p.parse_args()))
