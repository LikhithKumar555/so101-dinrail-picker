"""Kinematic calibration (R.3): which joint errors the camera can see, how well they are recovered,
and the rail taught as a user frame."""
import numpy as np
import pytest

from so101_perception import kinematic_calibration as kc
from so101_perception.gap_study import OraclePerception, Realism, calibration_rig, run_episode
from so101_sim.ik import solve_ik, top_down_pose
from so101_sim.scene import SLOT_SITES, load_scene, reset, scene_kinematics, slot_pose

OFFSET = np.radians([1.5, -2.0, 1.5, 1.0, -1.0])       # a bad homing: 1-2 deg on every joint


@pytest.fixture(scope="module")
def rig():
    return calibration_rig()


@pytest.fixture(scope="module")
def calibrated(rig):
    qs, pts = rig.views(1000, 0, OFFSET)
    return qs, pts, kc.calibrate(qs, pts, rig.cam.K, rig.cam.dist, rig.kin)


def test_program_keeps_the_board_in_view_despite_joint_errors(rig):
    qs, _ = rig.views(1000, 0, OFFSET)
    assert len(rig.program) == 20 and len(qs) >= 18


def test_pan_and_roll_errors_are_unobservable(rig, calibrated):
    """Two directions the images cannot see: a pan error is a rotation of the whole arm about the
    base z axis - the camera pose X absorbs it; a roll error rotates the board about the last
    axis - the board mount Y absorbs it. Everything else is well determined."""
    qs, pts, cal = calibrated
    obs = kc.observability(qs, pts, cal, rig.cam.K, rig.cam.dist, rig.kin)
    s = obs["singular"]
    assert s[-1] < 1e-6 and s[-2] < 1e-6 and s[-3] > 1e-4
    weights = np.sum(obs["null_joint_weights"], axis=0)
    assert weights[[0, 4]].min() > 0.3 and weights[[1, 2, 3]].max() < 0.05


def test_pitch_joint_errors_are_recovered(calibrated):
    _, _, cal = calibrated
    err = np.degrees(cal.joint_offset - OFFSET)
    assert np.all(np.abs(err[list(kc.FREE)]) < 0.25)
    assert np.all(cal.joint_offset[list(kc.GAUGE)] == 0)
    assert cal.rms_px < 1.0 and cal.n_views >= 18
    # the reported uncertainty is honest: the errors lie within a few sigma
    assert np.all(np.abs(err[list(kc.FREE)]) < 5 * np.degrees(cal.joint_offset_std[list(kc.FREE)]) + 0.02)


def test_zero_error_gives_zero_estimate(rig):
    qs, pts = rig.views(1000, 0, np.zeros(5))
    cal = kc.calibrate(qs, pts, rig.cam.K, rig.cam.dist, rig.kin)
    assert np.all(np.abs(np.degrees(cal.joint_offset)) < 0.1)


def _land(kin, T, residual):
    """Command the believed slot pose: IK in the robot's belief, the joints really are at q + residual.
    -> (real TCP position, real TCP yaw)"""
    yaw = np.arctan2(T[1, 0], T[0, 0])
    res = solve_ik(kin, top_down_pose(T[:3, 3], yaw), restarts=3)
    assert res.success
    R = kin.forward_kinematics(res.q + residual)
    return R[:3, 3], np.arctan2(-R[0, 1], R[1, 1])            # jaw yaw, as in top_down_pose


def _yaw_err_deg(a, T):
    return abs(np.degrees((a - np.arctan2(T[1, 0], T[0, 0]) + np.pi) % (2 * np.pi) - np.pi))


def test_teach_rail_without_error_reproduces_the_cad_slots():
    model, data = load_scene()
    reset(model, data, arm_pose="ready")
    kin = scene_kinematics()
    slots = list(SLOT_SITES)
    taught = kc.teach_rail(model, data, kin, slots, (slots[0], slots[-1]), slot_pose, np.zeros(5),
                           teach_err_mm=0.0)
    for s in slots:
        T = slot_pose(model, data, s)
        assert np.linalg.norm(taught[s][:3, 3] - T[:3, 3]) < 1e-4
        assert np.allclose(taught[s][:3, :3], T[:3, :3], atol=1e-4)


def test_teach_rail_puts_the_gripper_on_the_true_slot():
    """With a 2 deg joint error the CAD slot pose is missed by millimetres; the taught slot pose,
    commanded through the same wrong joints, lands on the real slot (the error cancels)."""
    model, data = load_scene()
    reset(model, data, arm_pose="ready")
    kin = scene_kinematics()
    slots = list(SLOT_SITES)
    residual = np.radians([2.0, 0.0, 0.0, 0.0, 0.0])        # pan: the joint the camera cannot see
    taught = kc.teach_rail(model, data, kin, slots, (slots[0], slots[-1]), slot_pose, residual,
                           teach_err_mm=0.0)
    for s in slots:
        T = slot_pose(model, data, s)
        cad_miss = np.linalg.norm((_land(kin, T, residual)[0] - T[:3, 3])[:2])
        taught_miss = np.linalg.norm((_land(kin, taught[s], residual)[0] - T[:3, 3])[:2])
        assert cad_miss > 4e-3 and taught_miss < 0.5e-3


def test_teach_rail_stores_the_wrist_roll_error():
    """A 5 deg wrist-roll error turns the gripper (and the block) 5 deg on the rail. The operator
    aligned the jaws with the rail while teaching, so the taught slot yaw cancels it."""
    model, data = load_scene()
    reset(model, data, arm_pose="ready")
    kin = scene_kinematics()
    slots = list(SLOT_SITES)
    residual = np.radians([0.0, 0.0, 0.0, 0.0, 5.0])
    taught = kc.teach_rail(model, data, kin, slots, (slots[0], slots[-1]), slot_pose, residual,
                           teach_err_mm=0.0)
    for s in slots:
        T = slot_pose(model, data, s)
        assert _yaw_err_deg(_land(kin, T, residual)[1], T) > 4.5
        assert _yaw_err_deg(_land(kin, taught[s], residual)[1], T) < 0.2


def test_full_calibration_rescues_an_episode():
    """Episode 3 at 3 deg: without calibration no block reaches the rail; with the full calibration
    every block is placed."""
    none = run_episode(Realism("j3", joint_offset_deg=3.0), 3, 1000, OraclePerception())
    full = run_episode(Realism("j3_cal", joint_offset_deg=3.0, calibration="full"), 3, 1000, OraclePerception())
    assert [r["success"] for r in none] == [0, 0, 0]
    assert [r["success"] for r in full] == [1, 1, 1]
    assert all(abs(r["residual_pitch_deg"]) < 0.5 for r in full)
