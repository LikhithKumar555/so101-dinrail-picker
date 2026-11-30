"""Ideal vs realistic simulation of the camera-driven pick-and-place (step R.2).

A Realism profile switches error sources on, one at a time or together:

  camera            the measured webcam model (R.1) applied to every rendered image
  joint_offset_deg  joint calibration error: each arm joint's encoder zero is off by a random
                    amount (std in degrees, new for every episode) - like an imprecise homing
  handeye           the camera pose comes from the simulated hand-eye calibration (4.4) instead
                    of being known exactly
  calibration       what the cell does about the joint errors (R.3), per episode = per homing:
                    "none"   camera pose from 4.4, rail position from the CAD model
                    "teach"  ordinary hand-eye calibration run WITH the mis-zeroed arm, rail taught
                    "full"   hand-eye calibration that also estimates the pitch-joint errors
                             (kinematic_calibration), errors compensated, rail taught

Pairing: every profile sees the same episodes (block placements), the same joint-offset
DIRECTIONS (the size scales with joint_offset_deg) and the same camera-noise random numbers. So
differences between profiles come from the switched sources, not from different luck.
"""
from dataclasses import dataclass

import mujoco
import numpy as np
import yaml

from so101_perception.camera_model import CameraModel
from so101_perception.handeye import calibrate_eye_to_hand
from so101_perception import kinematic_calibration as kc
from so101_perception.pose_estimation import BlockPose, Camera, camera_from_mujoco
from so101_sim.kinematics import ARM_JOINTS
from so101_sim.pick_place import GRIPPER_PARKED, SimRobot, pick_and_place
from so101_sim.scene import (BLOCKS, PARK_Q, SLOT_SITES, body_pose, load_scene, placement_error,
                             ready_q, reset, scene_kinematics, slot_pose)

W, H = 960, 720
WIDTH_TOL_MM = 1.5          # measured width within this of a nominal width -> trust the geometry


@dataclass
class Realism:
    name: str
    camera: CameraModel | None = None
    joint_offset_deg: float = 0.0
    handeye: bool = False
    calibration: str = "none"

    def describe(self) -> str:
        cal = {"none": "hand-eye calibrated camera pose" if self.handeye else "exact camera pose",
               "teach": "hand-eye calibration with the real arm + rail taught",
               "full": "hand-eye + joint-error calibration, errors compensated + rail taught"}[self.calibration]
        parts = [f"camera '{self.camera.name}'" if self.camera else "clean images",
                 f"joint offsets {self.joint_offset_deg:g} deg" if self.joint_offset_deg else "exact joints", cal]
        return ", ".join(parts)


def episode_rng(seed: int, episode: int, stream: int, *extra) -> np.random.Generator:
    """Independent random stream per (episode, purpose): profiles stay paired."""
    return np.random.default_rng([seed, episode, stream, *extra])


def joint_offsets(seed: int, episode: int, std_deg: float) -> np.ndarray:
    """Per-joint encoder zero errors [rad]. The standard-normal draw is the same for every std,
    so a sweep over std_deg scales the SAME errors (paired sweep)."""
    z = episode_rng(seed, episode, 1).standard_normal(len(ARM_JOINTS))
    return np.radians(std_deg) * z


class CalibrationRig:
    """The scene with the checkerboard on the gripper, the camera, and a fixed calibration program
    (built once per process). Captured views are cached per (seed, episode, error size): the
    'teach' and 'full' profiles evaluate the SAME images, like two ways of processing one
    calibration recording."""

    def __init__(self, n_views: int = 20, program_seed: int = 7):
        from so101_perception.handeye_sim import build_handeye_model
        self.model, _ = build_handeye_model()
        self.data = mujoco.MjData(self.model)
        self.renderer = mujoco.Renderer(self.model, height=H, width=W)
        self.opt = mujoco.MjvOption()
        self.opt.sitegroup[:] = 0
        mujoco.mj_forward(self.model, self.data)
        self.cam = camera_from_mujoco(self.model, self.data, "overhead", W, H)
        self.kin = scene_kinematics()
        self.program = kc.calibration_program(n_views, program_seed, self.model, self.data,
                                              self.renderer, self.kin, self.opt)
        self._views = {}

    def views(self, seed: int, episode: int, offset: np.ndarray):
        key = (seed, episode, tuple(np.round(offset, 12)))
        if key not in self._views:
            self._views[key] = kc.capture_views(self.program, self.model, self.data, self.renderer, self.opt,
                                                offset, episode_rng(seed, episode, 3))
        return self._views[key]

    def run(self, mode: str, seed: int, episode: int, offset: np.ndarray):
        """-> (camera pose X in the robot's believed frame, estimated joint errors)"""
        qs, pts = self.views(seed, episode, offset)
        if mode == "full":
            cal = kc.calibrate(qs, pts, self.cam.K, self.cam.dist, self.kin)
            return cal.T_base_cam, cal.joint_offset
        A = [self.kin.link_frames(q)[-1] for q in qs]
        he = calibrate_eye_to_hand(A, pts, kc.HANDEYE_BOARD, self.cam.K, self.cam.dist)
        return he.T_base_cam, np.zeros(5)


_RIG = None


def calibration_rig() -> CalibrationRig:
    global _RIG
    if _RIG is None:
        _RIG = CalibrationRig()
    return _RIG


def load_handeye_pose(path) -> np.ndarray:
    return np.array(yaml.safe_load(open(path).read())["T_base_cam"])


class OraclePerception:
    """A perfect detector: every block found, its image position exact. Without the trained
    detector, it isolates the robot's own errors. Like a real camera it reports in the frame of the
    camera pose the cell USES (self.camera): with a calibrated camera pose, a perfect image
    measurement still lands where that pose puts it - the robot's believed frame."""

    def __init__(self):
        self.camera = None
        self.model = self.data = self.true_camera = None

    def bind(self, model, data, true_camera=None):
        self.model, self.data, self.true_camera = model, data, true_camera

    def __call__(self, image) -> list:
        to_used = np.eye(4)
        if self.camera is not None and self.true_camera is not None:
            to_used = self.camera.T_base_cam @ np.linalg.inv(self.true_camera.T_base_cam)
        poses = []
        for cls, b in enumerate(BLOCKS):
            T = to_used @ body_pose(self.model, self.data, b.name)
            yaw = (np.arctan2(T[1, 0], T[0, 0]) + np.pi / 2) % np.pi - np.pi / 2
            poses.append(BlockPose(cls, b.name, 1.0, T[:3, 3].copy(), yaw, False, 45.0, b.width * 1000))
        return poses


def choose_block(poses: list, cls: int):
    """The detection for block type cls: the detector's class and the measured width are two
    independent cues; the geometry wins when it is unambiguous (picking the WRONG block is the
    worst failure - it also blocks the slot of the other one)."""
    widths = np.array([b.width for b in BLOCKS]) * 1000

    def block_type(p):
        d = np.abs(widths - p.width_mm)
        return int(np.argmin(d)) if d.min() < WIDTH_TOL_MM else p.cls
    cands = [p for p in poses if block_type(p) == cls and not p.on_rail]
    return max(cands, key=lambda p: p.confidence) if cands else None


def run_episode(realism: Realism, episode: int, seed: int, perception, handeye_T=None) -> list:
    """One episode (all three blocks) under a realism profile. Returns one row per block."""
    model, data = load_scene()
    reset(model, data, rng=np.random.default_rng(seed + episode), arm_pose="park")
    renderer = mujoco.Renderer(model, height=H, width=W)
    opt = mujoco.MjvOption()
    opt.sitegroup[:] = 0                                # the camera does not see slot markers
    true_cam = camera_from_mujoco(model, data, "overhead", W, H)
    offset = joint_offsets(seed, episode, realism.joint_offset_deg)
    residual, taught, estimated = offset, None, np.zeros(5)
    if realism.calibration == "none":
        cam = Camera(true_cam.K, true_cam.dist, handeye_T) if realism.handeye else true_cam
    else:
        X, estimated = calibration_rig().run(realism.calibration, seed, episode, offset)
        cam = Camera(true_cam.K, true_cam.dist, X)
        residual = offset - estimated                  # the controller subtracts the estimate
        taught = kc.teach_rail(model, data, scene_kinematics(), list(SLOT_SITES), (SLOT_SITES[0], SLOT_SITES[-1]),
                               slot_pose, residual, episode_rng(seed, episode, 4))
    perception.camera = cam
    if hasattr(perception, "bind"):
        perception.bind(model, data, true_cam)
    robot = SimRobot(model, data, joint_offset=residual)
    robot.wait(0.5)

    rows = []
    for k, (block, slot) in enumerate(zip(BLOCKS, SLOT_SITES)):
        row = {"profile": realism.name, "episode": episode, "block": block.name,
               "offset_norm_deg": round(float(np.degrees(np.linalg.norm(offset))), 3),
               "residual_pitch_deg": round(float(np.degrees(np.linalg.norm(residual[1:4]))), 4)}
        robot.move_joints(PARK_Q, 1.5)                  # look: arm out of view
        robot.wait(0.3)
        renderer.update_scene(data, camera="overhead", scene_option=opt)
        image = renderer.render().copy()
        if realism.camera is not None:
            image = realism.camera.apply(image, episode_rng(seed, episode, 2, k))
        est = choose_block(perception(image), k)
        if est is None:
            rows.append({**row, "success": 0, "stage": "perception", "message": "not detected"})
            continue
        T_true = body_pose(model, data, block.name)
        T_est = est.T_base_block()
        nearest = min(BLOCKS, key=lambda b: np.linalg.norm(body_pose(model, data, b.name)[:2, 3] - T_est[:2, 3]))
        wrong_block = nearest.name != block.name
        yaw_true = np.arctan2(T_true[1, 0], T_true[0, 0])
        row["perception_err_xy_mm"] = round(float(np.linalg.norm(T_est[:2, 3] - T_true[:2, 3]) * 1000), 3)
        row["perception_err_yaw_deg"] = round(float(abs(np.degrees((est.yaw - yaw_true + np.pi / 2) % np.pi - np.pi / 2))), 3)
        robot.move_gripper(GRIPPER_PARKED, 0.2)        # act
        robot.move_joints(ready_q(), 1.5)
        ok, msg = pick_and_place(robot, block, slot, T_block=T_est,
                                 T_slot=None if taught is None else taught[slot])
        robot.move_joints(ready_q(), 1.0)
        e = placement_error(model, data, block.name, slot)
        moved = np.linalg.norm(body_pose(model, data, block.name)[:2, 3] - T_true[:2, 3])
        # where it went wrong: picked the wrong block / block never left the table / placing
        if ok:
            stage = "placed"
        elif wrong_block:
            stage = "wrong block"
        elif moved < 0.01 or msg.startswith(("cannot reach above block", "cannot reach grasp", "cannot lift")):
            stage = "grasp"
        else:
            stage = "place"
        rows.append({**row, "success": int(ok), "stage": stage, "message": msg,
                     "place_err_across_mm": round(float(e["across"] * 1000), 3),
                     "place_err_along_mm": round(float(e["along"] * 1000), 3),
                     "place_err_yaw_deg": round(float(np.degrees(e["yaw"])), 3)})
    renderer.close()
    return rows


# ------------------------------------------------------------------------------------- statistics
def cluster_bootstrap(values_by_cluster: np.ndarray, reps: int = 2000, seed: int = 0) -> tuple:
    """Mean over clusters (episodes) with a 95 % percentile CI from resampling whole clusters.
    values_by_cluster: (n_clusters, ...) array; the statistic is the overall mean."""
    v = np.asarray(values_by_cluster, float)
    rng = np.random.default_rng(seed)
    n = len(v)
    boot = np.array([v[rng.integers(0, n, n)].mean() for _ in range(reps)])
    return float(v.mean()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
