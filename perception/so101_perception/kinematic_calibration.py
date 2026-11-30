"""Kinematic calibration of joint zero errors together with the hand-eye calibration (step R.3).

After homing, every joint's encoder zero may be off by delta_j: the robot believes it is at q but
stands at q + delta. A camera sees the checkerboard on the gripper where it REALLY is, so the
hand-eye equation becomes

    X * B_i = A(q_i + delta) * Y      X camera pose, Y board on the gripper, A forward kinematics

and the joint errors can be estimated together with X and Y (least squares on reprojection error).

Not all of them, though. An error of the FIRST joint (shoulder_pan, axis vertical) rotates the
whole arm about a line that is fixed in the base: the camera cannot tell it from a camera that
stands rotated about that line - X absorbs it exactly. An error of the LAST joint (wrist_roll)
rotates the board about an axis fixed in the gripper - Y absorbs it. Those two are unobservable
("gauge freedoms") and are held at 0; observability() shows it numerically.

What follows for the cell: the estimated X is then the camera pose in the robot's BELIEVED frame.
As long as every target is also expressed in that frame - blocks through this camera, the rail
by teaching it with the robot itself (teach_rail) - the unobservable pan error cancels out.
"""
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import least_squares

from so101_perception.calibration import Board, find_corners
from so101_perception.handeye import calibrate_eye_to_hand, inv, pose_to_vec, vec_to_pose
from so101_perception.handeye_sim import HANDEYE_BOARD, set_arm
from so101_sim.ik import solve_ik, top_down_pose
from so101_sim.scene import TABLE_Z

GAUGE = (0, 4)          # shoulder_pan, wrist_roll: absorbed by X / Y, not observable
FREE = (1, 2, 3)        # shoulder_lift, elbow_flex, wrist_flex: estimated


@dataclass
class KinematicCalibration:
    T_base_cam: np.ndarray      # X: camera pose (in the robot's believed frame)
    T_gripper_board: np.ndarray  # Y
    joint_offset: np.ndarray    # estimated delta per joint [rad]; 0 for the gauge joints
    joint_offset_std: np.ndarray  # 1-sigma uncertainty from the covariance [rad]
    rms_px: float
    n_views: int


def calibration_program(n: int, seed: int, model, data, renderer, kin, opt, margin_px: int = 40,
                        max_tries: int = 600) -> list:
    """A fixed calibration program: n joint configurations, chosen once (like a taught program on
    a real cell). Random reachable top-down poses, tilted by ~8 deg for rotation diversity, kept
    only if the nominal arm shows the whole board at least margin_px inside the image - so a few
    degrees of joint error later still leave it in view."""
    rng = np.random.default_rng(seed)
    qs, tries = [], 0
    while len(qs) < n and tries < max_tries:
        tries += 1
        p = [rng.uniform(0.17, 0.27), rng.uniform(-0.08, 0.06), TABLE_Z + rng.uniform(0.12, 0.18)]
        yaw = rng.choice([0.0, np.pi / 2, -np.pi / 2]) + rng.uniform(-0.4, 0.4)
        res = solve_ik(kin, top_down_pose(p, yaw), restarts=2)
        if not res.success:
            continue
        q = np.clip(res.q + np.radians(rng.normal(0, 8, 5)), kin.joint_limits[:, 0], kin.joint_limits[:, 1])
        c = _corners(model, data, renderer, opt, q, rng, 0.0)
        if c is None:
            continue
        c = c.reshape(-1, 2)
        if (c.min() > margin_px and c[:, 0].max() < renderer.width - margin_px
                and c[:, 1].max() < renderer.height - margin_px):
            qs.append(q)
    return qs


def _corners(model, data, renderer, opt, q_true, rng, noise_dn):
    set_arm(model, data, q_true)
    renderer.update_scene(data, camera="overhead", scene_option=opt)
    img = renderer.render().astype(np.float32)
    if noise_dn:
        img += rng.normal(0, noise_dn, img.shape)
    return find_corners(cv2.cvtColor(np.clip(img, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY), HANDEYE_BOARD)


def capture_views(program: list, model, data, renderer, opt, true_offset=None, rng=None,
                  noise_dn: float = 2.0):
    """Run the calibration program on the robot. It commands q (its belief); with a zero error the
    arm REALLY stands at q + true_offset, and that is what the camera images.
    Returns (believed q list, corners list) for the views where the board was found."""
    rng = rng or np.random.default_rng(0)
    offset = np.zeros(5) if true_offset is None else np.asarray(true_offset, float)
    qs, pts = [], []
    for q in program:
        c = _corners(model, data, renderer, opt, q + offset, rng, noise_dn)
        if c is not None:
            qs.append(q)
            pts.append(c)
    return qs, pts


def _residuals(params, qs, image_points, obj, K, dist, kin, free):
    X, Y = vec_to_pose(params[:6]), vec_to_pose(params[6:12])
    delta = np.zeros(5)
    delta[list(free)] = params[12:]
    res = []
    for q, ip in zip(qs, image_points):
        T_cam_board = inv(X) @ kin.link_frames(q + delta)[-1] @ Y
        rvec = cv2.Rodrigues(T_cam_board[:3, :3])[0]
        proj, _ = cv2.projectPoints(obj, rvec, T_cam_board[:3, 3], K, dist)
        res.append((proj.reshape(-1, 2) - np.asarray(ip).reshape(-1, 2)).ravel())
    return np.concatenate(res)


def _per_view_rms(res: np.ndarray, n_views: int) -> np.ndarray:
    r = res.reshape(n_views, -1, 2)
    return np.sqrt(np.mean(np.sum(r ** 2, axis=2), axis=1))


def calibrate(qs: list, image_points: list, K, dist, kin, board: Board = HANDEYE_BOARD,
              free=FREE, outlier_px: float = 3.0, max_offset_deg: float = 10.0) -> KinematicCalibration:
    """Hand-eye calibration that also estimates the joint zero errors of the `free` joints.

    1. start: the ordinary eye-to-hand solution (4.4) and its inlier views. It assumes delta = 0,
       so with large joint errors it may call good views outliers - they get a second chance in 3.
    2. least squares over X, Y, delta with a robust loss (soft L1: a bad view - e.g. a mirrored
       corner order - counts linearly, not squared) and physical bounds: a homing error is a few
       degrees, never more than max_offset_deg
    3. every view that fits the new model within outlier_px is (re-)admitted; repeat
    4. safety net: if the result does not explain the views better than the ordinary calibration,
       the ordinary one is returned (delta = 0)"""
    A = [kin.link_frames(q)[-1] for q in qs]
    he = calibrate_eye_to_hand(A, image_points, board, K, dist)
    obj = board.object_points().astype(np.float64)
    nf = len(free)
    p = np.concatenate([pose_to_vec(he.T_base_cam), pose_to_vec(he.T_gripper_board), np.zeros(nf)])
    lim = np.radians(max_offset_deg)
    lb = np.r_[np.full(12, -np.inf), np.full(nf, -lim)]
    ub = np.r_[np.full(12, np.inf), np.full(nf, lim)]
    every = list(range(len(qs)))
    use = [i for i in every if i not in he.rejected]
    if len(use) < 8:
        use = every
    args = lambda idx: ([qs[i] for i in idx], [image_points[i] for i in idx], obj, K, dist, kin, free)
    for _ in range(4):
        p = least_squares(_residuals, p, method="trf", loss="soft_l1", f_scale=1.0, bounds=(lb, ub),
                          args=args(use)).x
        view_rms = _per_view_rms(_residuals(p, *args(every)), len(every))
        new_use = [i for i in every if view_rms[i] < outlier_px]
        if new_use == use or len(new_use) < 6:
            break
        use = new_use
    # final plain least squares on the inliers: residuals and Jacobian for RMS and covariance
    sol = least_squares(_residuals, p, method="trf", bounds=(lb, ub), args=args(use))
    p = sol.x
    rms = float(np.sqrt(np.mean(sol.fun.reshape(-1, 2) ** 2) * 2))
    if rms > max(2 * he.rms_px, 1.0):
        return KinematicCalibration(he.T_base_cam, he.T_gripper_board, np.zeros(5), np.zeros(5),
                                    he.rms_px, he.n_views)
    sigma2 = float(sol.fun @ sol.fun) / max(len(sol.fun) - len(p), 1)     # pixel noise variance
    cov = sigma2 * np.linalg.pinv(sol.jac.T @ sol.jac)
    delta, delta_std = np.zeros(5), np.zeros(5)
    delta[list(free)] = p[12:]
    delta_std[list(free)] = np.sqrt(np.diag(cov)[12:])
    return KinematicCalibration(vec_to_pose(p[:6]), vec_to_pose(p[6:12]), delta, delta_std, rms, len(use))


def observability(qs: list, image_points: list, cal: KinematicCalibration, K, dist, kin,
                  board: Board = HANDEYE_BOARD) -> dict:
    """Which parameters can the views determine? Singular values of the reprojection Jacobian with
    ALL five joint errors free (relative to the largest). A (near) zero singular value is a
    direction in parameter space the images cannot see; its vector says which joints it involves."""
    obj = board.object_points().astype(np.float64)
    p = np.concatenate([pose_to_vec(cal.T_base_cam), pose_to_vec(cal.T_gripper_board), cal.joint_offset])
    J = least_squares(_residuals, p, args=(qs, image_points, obj, K, dist, kin, range(5)),
                      max_nfev=1).jac
    J = J / np.linalg.norm(J, axis=0)                     # column scaling: units do not matter
    _, s, Vt = np.linalg.svd(J, full_matrices=False)
    return {"singular": s / s[0], "null_joint_weights": [np.abs(v[12:]) / np.linalg.norm(v) for v in Vt[-2:]]}


def teach_rail(model, data, kin, slot_names: list, ref_slots: tuple, slot_pose_true, residual_offset,
               rng=None, teach_err_mm: float = 0.2) -> dict:
    """Teach the rail like a 'user frame' on an industrial robot.

    The operator jogs the gripper until its TCP sits on the rail reference points (the first and
    last slot) - physically, so the TRUE pose is right up to teach_err_mm. The robot stores what it
    BELIEVES its TCP pose is (its joints are off by residual_offset). From the two taught points it
    builds the rail line in its believed frame and places every slot along it from the rail's own
    geometry (CAD: slot positions relative to the rail). The operator also aligns the jaws with the
    rail, so the believed tool yaw at the teach points is stored too: it carries the wrist-roll
    error, which no camera calibration can see (the board mount absorbs it). Returns slot name ->
    believed 4x4 pose."""
    rng = rng or np.random.default_rng(0)
    T_true = {s: slot_pose_true(model, data, s) for s in slot_names}
    taught, taught_yaw = [], []
    for s in ref_slots:
        p = T_true[s][:3, 3] + np.r_[rng.normal(0, teach_err_mm / 1000, 2), 0.0]
        yaw = np.arctan2(T_true[s][1, 0], T_true[s][0, 0])
        res = solve_ik(kin, top_down_pose(p, yaw), restarts=3)
        if not res.success:
            raise RuntimeError(f"cannot reach the teach point {s}")
        q_believed = res.q - np.asarray(residual_offset)   # the joints really are at res.q
        T_b = kin.forward_kinematics(q_believed)
        taught.append(T_b[:3, 3])
        taught_yaw.append(np.arctan2(-T_b[0, 1], T_b[1, 1]))    # jaw yaw (top_down_pose convention)
    # rail frame: origin at the first reference, x along the rail (horizontal), z up
    def frame(p0, p1):
        e = np.r_[(p1 - p0)[:2], 0.0]
        e /= np.linalg.norm(e)
        R = np.column_stack([e, np.cross([0, 0, 1.0], e), [0, 0, 1.0]])
        return R, p0
    R_t, o_t = frame(T_true[ref_slots[0]][:3, 3], T_true[ref_slots[1]][:3, 3])
    R_b, o_b = frame(taught[0], taught[1])
    wrap = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
    yaw_of = lambda R: np.arctan2(R[1, 0], R[0, 0])
    # tool yaw the robot believes it had at each teach point vs the yaw the rail line implies there
    d_yaw = np.mean([wrap(ty - yaw_of(R_b @ R_t.T @ T_true[r][:3, :3])) for r, ty in zip(ref_slots, taught_yaw)])
    c, s_ = np.cos(d_yaw), np.sin(d_yaw)
    Rz = np.array([[c, -s_, 0], [s_, c, 0], [0, 0, 1.0]])
    out = {}
    for s, T in T_true.items():
        T_rail = np.eye(4)                                  # slot in the rail frame (CAD)
        T_rail[:3, :3] = R_t.T @ T[:3, :3]
        T_rail[:3, 3] = R_t.T @ (T[:3, 3] - o_t)
        T_b = np.eye(4)
        T_b[:3, :3] = Rz @ R_b @ T_rail[:3, :3]
        T_b[:3, 3] = o_b + R_b @ T_rail[:3, 3]
        T_b[2, 3] = T[2, 3] + (np.mean([t[2] for t in taught]) - np.mean([T_true[r][2, 3] for r in ref_slots]))
        out[s] = T_b
    return out
