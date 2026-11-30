"""The realism layer of the gap study: error sources are applied as specified, and profiles stay paired."""
import numpy as np
import pytest

from so101_perception.camera_model import CameraModel
from so101_perception.gap_study import (OraclePerception, Realism, choose_block, cluster_bootstrap,
                                        joint_offsets, run_episode)
from so101_perception.pose_estimation import BlockPose
from so101_sim.kinematics import ARM_JOINTS
from so101_sim.pick_place import SimRobot
from so101_sim.scene import BLOCKS, load_scene, ready_q, reset


def test_joint_offset_moves_the_real_joint_but_not_the_belief():
    model, data = load_scene()
    reset(model, data, arm_pose="ready")
    offset = np.radians([1.0, -2.0, 1.5, 0.5, -1.0])
    robot = SimRobot(model, data, joint_offset=offset)
    q = ready_q() + np.radians([5, 3, -4, 2, 10])
    robot.move_joints(q, 1.0)
    robot.wait(1.0)
    real = np.array([data.qpos[model.joint(j).qposadr[0]] for j in ARM_JOINTS])
    assert np.allclose(robot.q_cmd, q)                              # the planner believes q
    assert np.allclose(real - q, offset, atol=np.radians(0.3))      # the joints stand at q + offset


def test_joint_offsets_scale_the_same_errors():
    """Paired sweep: 2 deg gives exactly twice the errors of 1 deg, and 0 gives none."""
    one, two = joint_offsets(5, 3, 1.0), joint_offsets(5, 3, 2.0)
    assert np.allclose(two, 2 * one) and not np.allclose(one, 0)
    assert np.allclose(joint_offsets(5, 3, 0.0), 0)
    assert not np.allclose(joint_offsets(5, 4, 1.0), one)           # other episode, other errors


def test_choose_block_trusts_the_measured_width():
    mk = lambda cls, w, conf: BlockPose(cls, BLOCKS[cls].name, conf, np.zeros(3), 0.0, False, 45.0, w)
    poses = [mk(0, 8.1, 0.9), mk(1, 12.3, 0.8)]          # detector classes wrong, widths clear
    assert choose_block(poses, 1).width_mm == 8.1
    assert choose_block(poses, 2).width_mm == 12.3
    assert choose_block(poses, 0) is None


def test_ideal_episode_places_all_blocks():
    rows = run_episode(Realism("ideal"), 0, 1000, OraclePerception())
    assert [r["success"] for r in rows] == [1, 1, 1]
    assert all(r["stage"] == "placed" and r["perception_err_xy_mm"] < 0.01 for r in rows)


class Spy(OraclePerception):
    """Oracle perception that keeps the images it was shown and the simulation state at that time."""

    def __init__(self):
        super().__init__()
        self.images, self.states = [], []

    def __call__(self, image):
        self.images.append(image)
        self.states.append(self.data.qpos.copy())
        return super().__call__(image)


def test_camera_model_is_applied_and_profiles_are_paired():
    noisy = CameraModel.poisson_gaussian(9.0, 0.0, blur_px=0.5)
    a, b, c = Spy(), Spy(), Spy()
    run_episode(Realism("ideal"), 0, 1000, a)
    run_episode(Realism("ideal"), 0, 1000, b)
    run_episode(Realism("camera", camera=noisy), 0, 1000, c)
    # the physics must repeat exactly (pairing). GPU rendering (e.g. OpenGL through WSLg/DirectX)
    # is not always bit-exact: allow +-1 DN on a few pixels - far below the camera noise
    assert all(np.array_equal(x, y) for x, y in zip(a.states, b.states))
    for x, y in zip(a.images, b.images):
        d = np.abs(x.astype(int) - y)
        assert d.max() <= 1 and (d > 0).mean() < 1e-3
    first_clean, first_noisy = a.images[0].astype(float), c.images[0].astype(float)
    assert 1.5 < np.std(first_noisy - first_clean) < 4.5                      # noise ~3 DN on top


def test_large_joint_errors_fail_at_placing_and_are_labelled():
    rows = run_episode(Realism("joints", joint_offset_deg=4.0), 2, 1000, OraclePerception())
    assert any(r["success"] == 0 for r in rows)
    assert {r["stage"] for r in rows} <= {"placed", "grasp", "place", "wrong block"}
    assert all(r["offset_norm_deg"] > 0 for r in rows)


def test_cluster_bootstrap():
    m, lo, hi = cluster_bootstrap(np.full(20, 50.0))
    assert m == lo == hi == 50.0
    m, lo, hi = cluster_bootstrap(np.r_[np.zeros(10), np.full(10, 100.0)])
    assert m == 50.0 and 25 < lo < 50 < hi < 75
