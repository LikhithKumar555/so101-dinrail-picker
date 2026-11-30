# SO-101 DIN-Rail Picker

[![CI](https://github.com/LikhithKumar555/so101-dinrail-picker/actions/workflows/ci.yml/badge.svg)](https://github.com/LikhithKumar555/so101-dinrail-picker/actions/workflows/ci.yml)

A low-cost SO-101 robot arm that finds DIN-rail terminal blocks with a camera and places them on a
rail. I built and tested the whole software stack in simulation first, down to the serial protocol
of the servos, so that it can run on a real arm without changes.

![The arm seats three terminal blocks on the rail](media/pick_place.gif)

<sub>MuJoCo simulation, about 2x speed. Blocks of 5.2, 8.2 and 12.2 mm width on a TS35 rail. In this clip the
block positions come from the simulator; the camera-driven version is in the demo below.</sub>

## What I built

- Forward and inverse kinematics for the 5-joint arm, written from scratch in NumPy and checked
  against MuJoCo (error below 1e-9 m).
- A block detector (YOLO26n-OBB) trained only on synthetic images that I rendered, and the geometry
  that turns each detection into a 3D grasp pose.
- Camera calibration of a real webcam, and eye-to-hand calibration between camera and arm.
- A ROS 2 Jazzy stack: URDF, MoveIt 2, a C++ safety monitor, and my own C++ ros2_control driver for
  the Feetech servo bus, tested against an emulator of the servos.
- A study of what breaks when the simulation gets realistic, and a calibration that fixes it.

## Results

| What | Result | Source |
|---|---|---|
| Camera-driven pick and place | 60 of 60 blocks seated | sim |
| Block detector, 1383 blocks in synthetic test images | 99.2 % recall, 0.12 mm median centre error | sim |
| Same detector on a printed 1:1 test sheet | 84.9 % graspable with a phone camera, 51.5 % with a laptop webcam | real |
| Webcam calibration | 0.305 px reprojection error | real |
| My IK vs MoveIt 2 with pick_ik, 157 reachable poses | 157/157 at 0.07 mm vs 154/157 at 0.56 mm | sim |
| My ros2_control driver on the emulated servo bus | 100 Hz control loop, 0.66° rms tracking error | sim |
| Realistic simulation (measured webcam noise, 1° joint zero error) | 41.7 % placed; 100 % after estimating the joint errors | sim |

"Graspable" means the pose error is small enough for the gripper: at most 3 mm and 5°.

## How it works

```mermaid
flowchart LR
    cam[Fixed camera] --> det[YOLO detector]
    det --> pose[3D pose<br/>ray to plane + hand-eye]
    pose --> ik[My IK]
    ik --> ctrl[ros2_control<br/>100 Hz]
    ctrl --> drv[C++ driver<br/>so101_hardware]
    drv --> bus[Feetech serial bus]
    bus --> sim[Emulated servos<br/>+ MuJoCo]
    bus -.-> arm[Real SO-101<br/>same code]
```

The camera looks down at the table. The detector finds each block's top face, and every corner of
that box becomes a viewing ray that I intersect with the plane of the block's top. That gives the
block's position, angle and its width in millimetres, which decides the block type. My IK then plans
straight-line approach and place moves.

On the hardware side, the driver talks the Feetech protocol over a serial port. Right now the other
end of that port is an emulator of six STS3215 servos (motor, gearbox, encoder, firmware
protections) coupled to MuJoCo. A real arm only needs a different port name and its own joint
calibration.

## Run it

```bash
docker compose run --rm demo
```

This builds the image the first time (about 4 minutes), runs one camera-driven episode on the CPU
and writes `demo_output/pick_place.gif` and `demo_output/detections.png`. The full setup with
Python and ROS 2 is in [docs/DETAILS.md](docs/DETAILS.md#quick-start).

## Things that went wrong

**A joint limit the encoder cannot show.** MoveIt refused to plan on the emulated bus. The arm rests
on its mechanical stop at -100°, and that angle lies between two encoder steps, so the nearest
reading was just outside the URDF limit. I moved the limit by three encoder steps.

**Stick-slip when unfolding.** After power-up the gripper lies on the table. A direct joint move
pressed it into the table until it broke loose and jumped 0.66 rad, and the trajectory controller
aborted. The homing tool now lifts the shoulder first, like a real robot unfolding.

**The Windows clock.** ROS dropped transforms because the WSL2 clock jumped back about 9 s, 11 to 13
times a minute. The Windows clock was 9.19 s off, and two time services kept correcting each other.
Resyncing Windows and keeping only one time service fixed it.

**The camera was not the problem.** I expected camera noise to hurt most in the realistic
simulation. It cost nothing. A 1° zero error per joint, about what a homing can leave, halved the
success rate. A rigid camera calibration cannot absorb errors that change the shape of the arm, so
I extended the hand-eye calibration to also estimate them, and taught the rail position with the
gripper. That brought it back to 100 % in simulation.

More of these, with the numbers, are in [docs/DETAILS.md](docs/DETAILS.md#engineering-notes).

## Related work

- Robots mounting terminal blocks on DIN rails: Fraunhofer IPA and WAGO showed force-controlled
  snap-on mounting with standard robots, and [Lämmle et al. (2026)](https://arxiv.org/abs/2602.14561)
  learn the snap-fit in MuJoCo and transfer it to a UR10e. They focus on the joining force; I look at
  the camera and calibration side on a low-cost arm and do not model the snap-fit.
- Joint zero offsets: [Van Wyk et al. (NIST)](https://arxiv.org/abs/1908.07273) show that offsets of a
  fraction of a degree dominate positioning error. Recent SO-101 papers mention per-arm offsets
  ([VLA-REPLICA](https://arxiv.org/abs/2605.20774)) but do not measure their effect on placing; the
  sweep in this repo does (simulation).
- Camera models in simulation: [Elmquist et al.](https://arxiv.org/abs/2211.08599) found colour and
  exposure matter more than noise. On my printed sheet both the tone curve and the noise mattered.
- Emulated hardware: the same idea as the "digital twin prototype"
  ([Barbie and Hasselbring, 2024](https://arxiv.org/abs/2408.13866)), here for the Feetech servo bus.

More papers and how they relate: [docs/DETAILS.md](docs/DETAILS.md#related-work).

## Limitations

- No real arm yet. Everything except the webcam calibration and the printed-sheet test is simulation.
- A flat printed sheet cannot test block height, side faces or shadows. With the laptop webcam the
  detector only reached 51.5 %: most of that gap is the webcam's image quality, which I measured
  later and which reproduces the result in simulation. Printed blue blocks are the weakest case.
- The realistic simulation does not yet include block mass and friction, rail tolerances, camera
  latency or lighting changes. Joint errors are modelled as zero offsets only.

## Next steps

- Run the same URDF and driver on a real SO-101 mounted on a TurtleBot 4 (university project course).
- Retrain the detector with the measured webcam model and wider colour variation.
- The remaining error sources above, then imitation learning (ACT) on the real arm.

## Repository

```
sim/            MuJoCo scene, kinematics, IK, pick and place, servo model and bus emulator
perception/     calibration, synthetic data, detector, 3D pose, hand-eye, realism study
ros2_ws/src/    ROS 2 packages: description, bringup, MoveIt config, safety, C++ bus library and driver
models/         the trained detector (5.7 MB)
experiments/    raw results (CSV) and decision records
docs/           DETAILS.md, the full write-up
```

Plan and status of every phase: [ROADMAP.md](ROADMAP.md).

## Credits and licences

- SO-101 URDF and meshes: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) (Apache-2.0)
- SO-101 MJCF: [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0)
- Ultralytics YOLO: AGPL-3.0
- MoveIt 2 and pick_ik: BSD-3-Clause
- Code in this repository: see [LICENSE](LICENSE)
