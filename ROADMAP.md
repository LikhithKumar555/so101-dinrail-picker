# Roadmap

The order in which I built the project, and what comes next. Numbers and details are in
[docs/DETAILS.md](docs/DETAILS.md). All results are from simulation unless marked real.

## Done

| Step | What | Result |
|---|---|---|
| 0 | Setup: WSL2, ROS 2 Jazzy, MuJoCo, GPU rendering | |
| 1 | MuJoCo model and my own forward kinematics | matches MuJoCo to below 1e-9 m |
| 2 | Jacobian, damped least-squares IK, workspace study, DIN-rail scene, scripted pick and place | 60/60 blocks seated |
| 3 | ROS 2: URDF, ros2_control with mock hardware, custom message, C++ safety monitor | 9 gtest tests |
| 4.1 | Calibration of a real laptop webcam | 0.305 px (real) |
| 4.2 | Synthetic dataset and YOLO26n-OBB block detector | 99.2 % recall |
| 4.3 | Pixel to 3D block pose | 98.6 % graspable |
| 4.4 | Eye-to-hand calibration with RANSAC | 1.0 mm error on the table |
| 4.5 | Camera-driven pick and place; MoveIt 2 benchmark against my IK | 60/60 seated; my IK 157/157, pick_ik 154/157 |
| 4.2b | Real-camera test with a printed 1:1 sheet | 84.9 % graspable with a phone, 51.5 % with the laptop webcam (real) |
| 7v | Virtual hardware: servo model, Feetech bus emulator, C++ bus library, own ros2_control driver | 100 Hz, 0.66° rms tracking |
| R | Realism study: measured webcam model, ideal vs realistic simulation, joint-error calibration | 41.7 % placed, 100 % after the calibration |
| 6 | Release: GitHub Actions CI, one-command Docker demo, README | CI green, demo runs from a fresh clone |

## Changes to the original plan

- **Imitation learning (ACT) is postponed.** Training on a 4 GB laptop GPU is slow, I already work
  with LeRobot and imitation learning in another project, and it makes more sense on a real arm.
- **No own real arm for now.** An SO-101 will be mounted on a TurtleBot 4 in a university project
  course. I keep the URDF, the driver and the launch files clean so they can be reused there.
- **The realism study stops after the joint calibration.** The remaining error sources are listed below.

## Next

- Real arm: the same driver with `hardware:=feetech port:=/dev/ttyACM0 timeout_ms:=5` and the arm's
  own joint calibration (`zero_steps`, `direction` per joint), then a real hand-eye calibration and
  a comparison of real and simulated results.
- Remaining error sources: block mass and friction, rail tolerances, camera latency, lighting
  changes, and the servo model inside the pick and place.
- Retrain the detector with the measured webcam model and wider colour variation.
- Imitation learning (ACT), compared with the classic pipeline, on the real arm.
