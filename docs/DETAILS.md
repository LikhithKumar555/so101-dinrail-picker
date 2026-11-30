# Details

The full write-up behind the [README](../README.md): every result, how each part works, and the
problems I ran into. All numbers are from simulation and synthetic images unless marked (real).
Plan and status of all phases: [ROADMAP.md](../ROADMAP.md).

## All results

| Area | Result |
|---|---|
| Forward kinematics (own, NumPy) | Matches MuJoCo to < 1e-9 m on 500 random poses; matches ROS `robot_state_publisher` and the official URDF |
| Jacobian + damped-least-squares IK | Jacobian validated against `mj_jacSite` and finite differences |
| Scripted pick-and-place (ground-truth poses) | 60/60 blocks seated: 20 episodes × 3 widths, ±1 cm / ±10° randomisation; max error 1.4 mm along / 0.7 mm across the rail |
| C++ safety monitor (ROS 2) | Overheat, sustained overload, under-voltage and telemetry dropout all stop motion; latched fault, reset only when safe; 9 gtest unit tests |
| Camera calibration (real laptop webcam) | 0.305 px RMS reprojection error, 24 images (1 outlier rejected automatically) |
| Block detector, YOLO26n-OBB (synthetic test set, 300 images / 1383 blocks) | Recall 99.2 %, precision 98.8 %, width class correct 99.7 %, centre error 0.12 mm median (0.51 mm p95), rotation error 0.14° median (0.59° p95), 5.9 ms per image on an RTX 3050 Ti |
| Pixel -> 3D block pose (100 new scenes, 415 blocks, true camera pose) | Found 99.5 % (1 false detection), width class correct 99.8 %, xy error 0.12 / 0.46 mm (median / p95), yaw error 0.12° median (0.53° p95); 98.6 % graspable (≤ 3 mm, ≤ 5°) |
| Eye-to-hand calibration (answer known in sim) | 20 views, 0 outliers, 1.34 px RMS: camera position error 2.19 mm, rotation error 0.345° -> block localisation error on the table 1.00 mm mean (1.38 mm max) |
| Camera-driven pick-and-place (detector + hand-eye-calibrated camera + own IK) | 60/60 blocks seated (20/20 per width), nothing about the blocks read from the simulator; perception error (xy) 0.69 mm median, 1.01 mm max |
| Real-camera test (real): printed 1:1 sheet, 12 blocks, threshold fixed before the photos | Phone (31 photos): 84.9 % graspable, fused class 100 %, xy error 0.75 / 1.72 mm (median / p95); laptop webcam (28 photos): 51.5 % graspable, 1.15 / 3.08 mm; synthetic baseline of the same sheet: 91–92 %; 0 false detections after the size check |
| IK benchmark, 200 top-down poses (157 reachable) | Own DLS IK: 157/157 (100 %), 0.071 mm median error, 4.6 ms; MoveIt 2 + pick_ik: 154/157 (98.1 %), 0.563 mm, 7.5 ms, but fails in 52 ms vs 1046 ms |
| STS3215 servo model (from the datasheet) | DC motor + 1:345 gearbox: k_t 0.785 N·m/A, R 3.04 Ω, dry + viscous friction, reflected rotor inertia, 12-bit encoder, internal P controller, I²R heating; reproduces the datasheet's stall torque, no-load speed and rated current; overheat protection switches torque off at 70 °C |
| Virtual Feetech bus (pseudo-terminal, 1 Mbps wire timing, MuJoCo behind it) | Python client 502 Hz, p99 5.8 ms; own C++17 bus library against it: 499 Hz, 0 timeouts, p99 6.0 ms |
| Own ros2_control driver (`so101_hardware`) on the virtual bus | 100 Hz, 2 bus transactions per cycle (1.2 ms wire time); trajectory tracking 0.66° rms while moving (max 2.2°), ≤ 0.72° at rest (gravity sag); MoveIt 2 Plan & Execute over the serial protocol; bus loss -> driver stops in 50 ms, safety monitor stops motion independently; 43 C++ (gtest) / 64 Python tests in total |
| Webcam model check: sim with the measured laptop-webcam model vs real laptop photos of the printed sheet | Dry run with the measured model: 49.2 % graspable (sim) vs 51.5 % real; with a guessed sensor the dry run gave 90.3 % (sim) |
| Gap study, camera-driven pick-and-place, ideal vs realistic sim (detector, 120 blocks per setup) | Ideal 100 % placed; realistic (webcam model + 1° joint zero error + calibrated camera pose) 41.7 %; joint error alone 46.7 %, webcam model alone 100 % -> joint calibration dominates (sim) |
| Kinematic calibration (hand-eye calibration that also estimates the joint zero errors + rail taught as a user frame) | Realistic sim back to 100 % placed (120/120), 0.63 mm median placement error across the rail; 100 % at 1°, 2° and 3° joint error, where nothing done gives 46.7 / 10.8 / 5.0 % (sim) |


---

## How it works

### 1. Kinematics: `sim/so101_sim/`
- **Forward kinematics** as a product of homogeneous transforms (fixed link offset × joint rotation
  via Rodrigues' formula), with the parameters read from the MJCF. The math is my own code.
- **Geometric Jacobian** (`J_v = z_i × (p_tcp − p_i)`, `J_w = z_i`) and damped-least-squares IK
  with step clamping, joint-limit clipping and random restarts.
- **5-DoF insight:** top-down grasps at any yaw are still possible, because the three pitch joints
  are parallel (3 position + 1 pitch + 1 yaw = 5 constraints).
- **Workspace-driven cell design:** I mapped the dexterous workspace for top-down grasps. The TCP
  can only reach about 8 cm above the base (wrist-flex limit), so the arm stands on an 8 cm riser
  to gain about 15 cm of usable height.

### 2. Scripted pick-and-place: `sim/so101_sim/pick_place.py`
Approach, descent and retreat are straight Cartesian lines, with IK solved every 5 mm and a
smoothstep timing law. The gripper pre-shapes to the block width + 10 mm so the swinging jaw
can't hit neighbouring blocks, uses a measured in-hand offset (the fixed jaw sits 21 mm from
the TCP), and releases gently (open slightly, back off 2 mm, lift).
Debugging lessons are documented in the commits: contact logging found a sign error, and too few
solver iterations made blocks "walk" on the rail (a simulation artefact, not a controller bug).

### 3. ROS 2 stack (ROS 2 Jazzy): `ros2_ws/src/`
| Package | What it does |
|---|---|
| `so101_description` | URDF imported reproducibly from SO-ARM100, own `tcp_link` matching the sim TCP (the official frame differs by 2 cm), RViz launch |
| `so101_bringup` | ros2_control with `hardware:=mock` or `hardware:=feetech` (virtual or real bus), joint trajectory controller and gripper controller; `go_to_pose.py` (homing), `record_tracking.py` |
| `feetech_bus` | C++17 Feetech STS protocol library: packets, checksums, sign-magnitude registers, raw `termios` serial port, timeouts, stale-reply handling; `feetech_cli` |
| `so101_hardware` | C++ ros2_control `SystemInterface` plugin for the SO-101 on a Feetech bus (see section 10) |
| `so101_interfaces` | `ServoTelemetry` message: load, temperature and voltage per servo |
| `so101_safety` | C++ safety monitor: debounced overload, temperature, voltage, fail-safe telemetry timeout; latched fault; stop-category-2-style stop through the controller manager; reset only when safe. The rules live in a ROS-free class covered by gtest |
| `so101_moveit_config` | MoveIt 2: SRDF with a generated collision matrix, OMPL planning, pick_ik as IK plugin, `compare_ik_moveit.py` benchmark client |

The fake telemetry node uses a first-order thermal model (temperature rise ∝ load²), so faults can
be injected and tested before any hardware exists.

### 4. Perception: `perception/so101_perception/`
- **Calibration:** pinhole + Brown-Conrady model, results saved in ROS camera_info YAML format.
  Bad photos are removed by a homography pre-filter and per-view outlier rejection.
- **Synthetic data:** 3000 images of the MuJoCo scene, rendered at 960 × 720, with domain
  randomisation: lighting, table colour, camera pose and FOV, block count, position, rotation and
  colour, arm pose and occlusions, blur and noise. Labels are exact oriented boxes of each block's
  top face, which give the grasp centre and angle directly.
- **Detector:** YOLO26n-OBB (2.4 M parameters), fine-tuned from pretrained weights, 60 epochs
  (about 2 h on a 4 GB laptop GPU).
- **Evaluation for grasping:** besides mAP, it reports recall, the width-class confusion matrix,
  and centre error in mm and rotation error in degrees, converted per block from its known 45 mm length.

![Synthetic training images with automatic labels](../media/synthetic_examples.png)

### 5. Pixel -> 3D pose: `pose_estimation.py`
Each detected box corner is turned into a viewing ray (undistorted with the calibrated intrinsics)
and intersected with the plane of the block's top face, at a known height above the table.
That gives the grasp centre, yaw and the measured width in mm. Using the wrong plane (the table
instead of the top face) would shift every block by about 7.5 mm, so the plane choice matters.

![Detections back-projected to 3D poses](../media/pose_estimation_example.png)

### 6. Eye-to-hand calibration: `handeye.py`, `handeye_sim.py`
The arm carries a 7 × 4 checkerboard (15 mm squares) on a bracket through random poses in front of
the fixed camera. For each pose, FK gives the gripper pose `A_i` and solvePnP gives the board pose
`B_i`; the unknown camera pose `X` and board offset `Y` satisfy `X B_i = A_i Y`.
A closed-form start (Park–Martin) is refined with Levenberg–Marquardt on reprojection error,
and RANSAC rejects bad views. A study sweeps the number of views and the joint noise
(encoder / backlash error), and reports the error that matters: block position error on the table.
Low rotation diversity between views makes the problem degenerate, so the poses are chosen to vary orientation.

### 7. Camera-driven pick-and-place: `run_camera_pick_place.py`
Arm to a look pose -> overhead image -> detector -> 3D pose with the hand-eye-calibrated camera ->
own IK -> pick-and-place. The block type comes from two independent cues: the detector's class and
the measured width (accepted if within ±1.5 mm of a nominal width). The simulator is only used to
score the result.

**Error budget:** with the true camera pose the detector + back-projection error is 0.12 mm (median);
with the *calibrated* camera it grows to 0.69 mm. So the hand-eye calibration dominates the
perception error (about 1 mm on the table), and it is still well inside the gripper's
tolerance (3 mm, 5°). This is where to improve first on a real arm: more views, more rotation diversity.
The median hides outliers: the worst pose estimate was 8.5 mm off (max over 415 blocks), which is
why the graspable rate (98.6 %) is reported as well.

### 8. MoveIt 2 vs own IK: `so101_moveit_config/`, `sim/scripts/ik_benchmark.py`
KDL, MoveIt's default IK plugin, fails on this arm because it expects full 6-DoF poses; pick_ik
handles the 5-DoF arm. Both solvers get the same 200 random top-down poses, and both are scored by
the same judge: my FK applied to each returned solution.
- 43 of 200 poses are unreachable for both (outside the dexterous workspace of a 5-DoF arm).
- My solver iterates to a tighter tolerance (0.07 mm vs 0.56 mm) and is faster when it succeeds.
- pick_ik fails 20× faster (52 ms vs 1046 ms, my solver runs 10 restarts before giving up),
  which matters for reachability checks in grasp planning.

![MoveIt 2 Plan & Execute in RViz](../media/moveit_rviz.png)

### 9. Real-camera test: `print_sheet.py`, `evaluate_sheet_test.py`, `analyze_sheet_errors.py`
A printed A4 sheet carries a 7 x 4 checkerboard and 12 block top views at known positions (4 per width).
Per photo: checkerboard + `solvePnP` (IPPE + LM, mirrored corner order detected) with the real
intrinsics gives the paper plane; detector + back-projection give each block's pose; the result is
scored against the printed layout. A synthetic dry run of the same sheet with the same camera model
is the baseline, and the detection threshold was fixed from the dry run before any real photo
(`experiments/sheet_test_decision.md`).

| | Laptop dry run | Laptop real | Phone dry run | Phone real |
|---|---|---|---|---|
| Found | 90.3 % | 54.8 % | 91.4 % | 85.2 % |
| Detector class correct | 86.8 % | 46.7 % | 86.3 % | 89.3 % |
| Fused class (metric width) | 100 % | 100 % | 100 % | 100 % |
| xy error median / p95 | 0.36 / 1.07 mm | 1.15 / 3.08 mm | 0.34 / 1.10 mm | 0.75 / 1.72 mm |
| Graspable (<= 3 mm, <= 5 deg, right class) | 90.3 % | 51.5 % | 91.4 % | 84.9 % |

What the test showed, and what was done about it:
- **Metric size check:** every detection is in millimetres, so boxes that cannot be a block
  (45 mm long, 5-12 mm wide) are rejected - it removed all checkerboard false detections and lost no block.
- **The detector's class is biased on a flat print:** every class error is "one size too small"
  (28/28 in the dry run), because a print lacks the side faces that made 3D blocks look wider in training.
  The metric width is unaffected and decides the class: 100 % correct in every run.
- **Image quality was most of the laptop gap:** with a phone the real-vs-synthetic gap shrank from
  -39 to -7 points; dark-grey blocks went from 0-46 % to 97-100 % found.
- **What is left is colour:** printed blue blocks are found in only 6-23 % (97-100 % in the dry run) -
  printer ink is not the rendered blue. Fix: wider colour randomisation in the training data.
- **Position error is mostly systematic** (phone: 0.77 mm per block, same in every photo, vs 0.59 mm
  scatter) and grows with the distance from the checkerboard. A best-fit print scale of about -0.7 % in
  y (the same direction with both cameras) explains 60 % of it - the printer, not the pipeline.
- **Calibration lesson:** with board photos only in the image centre, a full distortion model moved the
  image corners by 1600 px (extrapolation); `calibrate_camera.py` now checks the model over the whole
  image, and the phone uses `--dist-model k1` (9 px). The sheet result barely changed (planar target:
  board and blocks share the plane, so intrinsic errors largely cancel).

![Real phone photo: printed truth (green) and detections with their error](../media/sheet_test_phone_example.png)

**Honest limitation:** a flat print cannot test block height, side faces, shadows or shiny plastic;
the detector, pose and hand-eye numbers above it come from simulation.

### 10. Virtual hardware: `sim/so101_sim/feetech/`, `feetech_bus`, `so101_hardware`
The goal: the software that would drive a real arm, tested byte for byte, without buying one.
```
MoveIt 2 / demo scripts
  -> JointTrajectoryController (ros2_control, 100 Hz)
  -> so101_hardware  (C++ plugin: SYNC_READ state, SYNC_WRITE goals)
  -> feetech_bus     (C++: Feetech STS protocol over a raw serial port)
  -> /tmp/so101_bus  (pseudo-terminal)      | a real arm: /dev/ttyACM0, same code
  -> Python emulator of 6 STS3215 servos (register map, protections, 1 Mbps wire timing)
  -> servo physics model -> torque on the MuJoCo joints
```
- **Servo model (7v.1):** each STS3215 is a DC motor behind a 1:345 gearbox. The motor constants come
  from the datasheet (stall torque, no-load speed, rated current), friction from the rated operating
  point, the reflected rotor inertia (J·N²) enters MuJoCo as joint armature. The internal P controller
  explains a load-dependent position error e = τ_load / K_p; I²R heating and the overload and
  overheat protections behave like the firmware's.
- **Virtual bus (7v.2):** a pseudo-terminal in raw mode, so bytes like 0x03 and 0x0D pass unchanged;
  every reply is delayed by its wire time at 1 Mbps; the physics runs against the wall clock.
  Latency and lost replies can be injected (`--latency-ms`, `--drop-rate`).
- **C++ bus library (7v.3):** no exceptions in the loop (status codes), `poll()` timeouts, and before each
  request the input is flushed, so a late reply to an earlier request is never taken as the answer.
- **ros2_control plugin (7v.4):** one control cycle = one SYNC_READ of registers 56–63 (position,
  velocity, load, voltage, temperature of all 6 servos, 0.98 ms) + one SYNC_WRITE of the goals
  (0.26 ms). Lifecycle: *configure* checks every servo; *activate* is a safe start (goal := present
  position, read back, then torque on); *deactivate* and bus errors leave the servos holding their last
  goal. Telemetry for the safety monitor is published from its own thread, so the control loop never
  waits on DDS. The joint calibration (`zero_steps`, `direction`) is a parameter per joint, so a real
  arm only needs its own values and `port:=/dev/ttyACM0`.

![Servo model against the datasheet, P-control sag and overheat protection](../media/servo_model.png)

**Tracking over the virtual bus** (demo trajectory, 100 Hz): the error grows with joint speed
(following error of a P-controlled servo plus one cycle of delay), shoulder and elbow keep a small
static offset under gravity, and steps of 0.088° show the 12-bit encoder.
With mock hardware, the same plot is a flat zero line.

| Joint | rms error | max error | final error |
|---|---|---|---|
| shoulder_pan | 0.20° | 0.65° | 0.09° |
| shoulder_lift | 0.74° | 2.17° | 0.04° |
| elbow_flex | 0.83° | 2.11° | 0.72° |
| wrist_flex | 0.26° | 0.85° | 0.16° |
| wrist_roll | 0.45° | 1.38° | 0.00° |

![Reference vs measured joint angles over the virtual Feetech bus](../media/ros2_control_feetech_tracking.png)

Run it (three terminals):
```bash
python sim/scripts/run_virtual_bus.py --viewer                              # venv: 6 virtual servos
ros2 launch so101_moveit_config demo.launch.py hardware:=feetech            # ROS: driver + MoveIt
ros2 run so101_bringup go_to_pose.py park                                    # homing after power-up
```

### 11. Realism layer and sim-to-real gap study: `camera_model.py`, `gap_study.py`, `kinematic_calibration.py`
Question: which real-world error sources break the camera-driven pick-and-place, and by how much?
Everything in this section is simulation, except the real laptop photos used to check the camera model.

**R.1 Measured webcam model.** From bursts of 30 frames of a static scene (photon-transfer method):
a tone curve per colour channel, a noise level function (noise variance vs brightness), the spatial
and R/G/B noise correlation of the YUY2 stream, and the extra blur (0.60 px). Acceptance test, fixed
before the run: the dry run of the printed sheet (section 9) with the measured model must come down from
90.3 % to at most 71 % graspable. Result:

| | Dry run, guessed sensor (sim) | Dry run, measured model (sim) | Real laptop photos (real) |
|---|---|---|---|
| Found | 90.3 % | 49.4 % | 54.8 % |
| Graspable | 90.3 % | 49.2 % | 51.5 % |

The measured model reproduces the real result and the detector's failure pattern.
Decision record: `experiments/camera_model_decision.md`.

**R.1c Which part costs what** (sim, same 30 views with and without each part, cluster bootstrap):
leaving out the tone curve gains +21.4 points (CI +16.1..+26.7), the noise +18.1 (+13.9..+22.2), the blur
+5.0 (+1.9..+8.1). Noise hurts blue blocks most, the tone curve the dark blocks.

![Camera model ablation](../media/camera_ablation.png)

**R.2 Ideal vs realistic sim.** The camera-driven pick-and-place (section 7) with error sources switched
on one at a time. All setups are paired: same block placements, same error directions, same camera noise.
40 episodes = 120 blocks per setup, YOLO detector, 95 % CIs from a cluster bootstrap over episodes:

| Setup (all sim) | Placed | 95 % CI | Placement error across the rail (median) |
|---|---|---|---|
| Ideal (clean images, exact joints, exact camera pose) | 100 % | 100 - 100 | 0.54 mm |
| + measured webcam model only | 100 % | 100 - 100 | 0.57 mm |
| + hand-eye calibrated camera pose only | 100 % | 100 - 100 | 1.06 mm |
| + 1° joint zero error only (imprecise homing) | 46.7 % | 34.2 - 59.2 | 2.82 mm |
| Realistic (all three) | 41.7 % | 30.0 - 53.3 | 3.07 mm |
| Realistic + R.3 calibration | 100 % | 100 - 100 | 0.63 mm |

- **The joint zero error dominates.** Each joint's encoder zero is off by a random amount (std 1° per
  joint, new for every episode, like a homing after every power-up). Most failures happen at placing:
  the block lands a few millimetres off the slot.
- **The camera effects cost nothing in this scene,** most likely because the detector was trained with
  randomised noise and blur, and rendered blocks are not printed ink (the real-sheet losses in R.1 came
  from the print). The tone curve mixes print, light and camera, so the
  realistic setup was also run without it: 42.5 %, the same result.

**R.3 Kinematic calibration.** The hand-eye calibration (section 6) assumes exact joint angles. Here it
also estimates the zero errors δ of the joints: `X B_i = A(q_i + δ) Y`, solved by least squares on the
reprojection error, with a robust loss (soft L1), bounds of ±10° and re-admission of views that fit the
new model.
- **Two errors cannot be seen.** A shoulder-pan error turns the whole arm about the vertical axis, and
  the camera pose `X` absorbs it; a wrist-roll error turns the board, and the board offset `Y` absorbs
  it. The Jacobian has two (near) zero singular values, one on each of these joints. So only the three
  pitch joints are estimated.
- **The rail is taught like a user frame.** The gripper is jogged onto the first and last slot, and the
  robot stores where it *believes* it is, including the jaw angle. Camera, rail and arm then all live in
  the robot's believed frame, and the pan and roll errors cancel.

| Joint zero error, std per joint (all sim) | Nothing done | Hand-eye calibration + rail taught | + joint errors estimated |
|---|---|---|---|
| 0.5° | 90.0 % | – | – |
| 1° | 46.7 % | 94.2 % | 100 % |
| 2° | 10.8 % | 67.5 % | 100 % |
| 3° | 5.0 % | 48.3 % | 100 % |

A rigid camera pose can absorb a pan error, but not errors in the lift, elbow and wrist joints: they
change the *shape* of the arm, so the calibrated pose is right on average and several mm off elsewhere.

![Gap study: error sources and the calibration](../media/gap_study_detector.png)

Run it: `python perception/scripts/run_gap_study.py --profiles all` (R.2) and
`--profiles calibration` (R.3); results in `experiments/gap_study_detector/`. On an RTX 3050 Ti the
7 calibration setups took 26 min.

**Limitations:** the joint errors are pure zero offsets (no link-length, backlash or gravity-sag errors);
the teaching error is assumed to be 0.2 mm; not modelled: block mass and friction, rail tolerances,
camera latency, lighting changes, and the servo physics of section 10 inside the pick-and-place.
In the calibrated setups, the perception error measured against the true frame (2.7–13.9 mm median) is
not a detector error: it is the difference between the believed and the true frame, which the robot never needs.

---

## Engineering notes

**Scoped launch includes.** `demo.launch.py` includes the bringup launch with `rviz:=false`.
Arguments of an included launch file are *not* scoped in ROS 2, so this also switched off the MoveIt
RViz. Fix: wrap the include in a `GroupAction`.

**WSL2 clock jumps (`TF_OLD_DATA`).** Symptom: `robot_state_publisher` warned "Moved backwards in
time", and MoveIt dropped TF data. Measured: 11–13 backward jumps of the Linux wall clock per minute,
about 9.2 s each. Cause: the Windows clock was off by −9.19 s, so Hyper-V time sync and
`systemd-timesyncd` (NTP) kept stepping the clock back and forth. Fix: Windows time resync with the
Windows Time service on auto start, `systemd-timesyncd` disabled (one clock master), clock source
`hyperv_clocksource_tsc_page`.

**Safe start needs a read-back.** A servo keeps its last goal in RAM even with torque off; switching
torque on would make it jump there. So the driver writes the *present* position as the goal first. But
SYNC_WRITE is a broadcast without a reply, so the goals are read back before torque goes on - and
write + read-back are repeated *together*, because if the write was lost, reading again never helps.
A test shows the hazard: without safe start the (fake) servo jumps 97°.

**Setup may retry, the control loop may not wait.** On the laptop the first start failed: one bus reply
took longer than the 5 ms timeout (the Python bus has a p99 of about 6 ms under WSL), and safe start
gave up correctly. Fix: start-up steps retry up to 3 times (nothing moves yet), the 100 Hz loop never
retries (a late cycle delays every controller; 5 lost replies in a row = 50 ms blind -> stop), and the
reply timeout became a launch argument (`timeout_ms`, 10 ms for the virtual bus; a real USB adapter answers faster, so 5 ms there).
Checked with injected faults: 4 ms extra latency + 2 % lost replies -> every start succeeds after 1 retry.

**One program per serial bus.** Two programs on one port take each other's replies, and both see random
timeouts. The driver, the CLI and the Python client lock the port with `flock()`; a second program gets
"in use by another program". The kernel drops the lock when the process ends, even after a crash
(`TIOCEXCL` would stay set while the virtual bus keeps its end of the pty open).

**A joint limit the encoder cannot show.** MoveIt refused to plan on the virtual bus: "Joint
'shoulder_lift' ... outside bounds by [-1.74567], should be in the range [-1.74533]". The arm rests on its
mechanical stop at -100°, and -1.74533 rad lies *between* two encoder steps (1.534 mrad each): the nearest
reading is step -1138 = -1.74567 rad. MoveIt does not tolerate any start state outside the limits. Fix:
the software limit has to contain every pose the arm can rest in, *plus the measurement resolution* ->
lower limit -1.7500 rad (3 steps). Moving 'park' off the stop instead was rejected: the shoulder then
holds the arm at ~47 % PWM all the time (heat) and sags 1.3°. Mock hardware cannot show any of this.

**Stick-slip when unfolding.** After power-up the gripper lies on the table. A straight joint move to
'park' turns the wrist up first and presses the gripper into the table: friction holds it, the wrist servo
sits at 100 % duty for 1.6 s, then it breaks loose and jumps 0.66 rad - the trajectory controller aborts
on > 0.2 rad path error (a tracking error is a contact detector). `go_to_pose.py` therefore lifts the
shoulder first and only then moves to the pose, like a real robot unfolding.

---

## Related work

What other people have done on the same problems, and where this project stands.

### Robotic assembly of control cabinets
- Fraunhofer IPA and WAGO (2021): [force-controlled assembly of terminal blocks on DIN rails](https://www.ipa.fraunhofer.de/en/reference_projects/Force-controlled_assembly_rail_mounts_pitasc_WAGO.html)
  with standard robots and the pitasc skill framework. WAGO now shows a
  [cobot demonstrator](https://www.wago.com/global/control-cabinet-manufacturing/control-cabinet-manufacturing-robots)
  that takes terminal blocks from a magazine and snaps them onto the rail.
- Lämmle et al., [Simulation-based Learning of Electrical Cabinet Assembly Using Robot Skills](https://arxiv.org/abs/2602.14561)
  (arXiv, 2026): reinforcement learning of the snap-fit in MuJoCo, with analytical and rigid-body
  joining models, transferred to a real UR10e. This is the closest work. They solve the force-controlled
  joining; I work on locating the blocks with a camera and on calibrating a cheap arm. My simulation
  places the blocks on the rail and does not model the snap-fit forces.
- [Semantic part segmentation of spatial features via geometric deep learning for automated control cabinet assembly](https://link.springer.com/article/10.1007/s10845-023-02267-1)
  (Journal of Intelligent Manufacturing, 2024): component geometry from CAD files, including the size
  and orientation of terminal blocks needed for automated wiring.

### Kinematic and hand-eye calibration
- Van Wyk, Falco and Cheok (NIST), [Efficiently Improving and Quantifying Robot Accuracy In Situ](https://arxiv.org/abs/1908.07273):
  joint zero offsets of a fraction of a degree cause most of the positioning error, and calibrating them
  improved the average accuracy about four times. My gap study shows the same effect in simulation.
- Ulrich, Steger, Butsch and Liebe, [Vision-guided robot calibration using photogrammetric methods](https://doi.org/10.1016/j.isprsjprs.2024.09.037)
  (ISPRS Journal of Photogrammetry and Remote Sensing, 2024): robot kinematics, hand-eye pose and camera
  intrinsics in one optimisation. My R.3 is a much smaller version of this idea: zero offsets of the
  three pitch joints plus the hand-eye pose, on a 5-joint arm.

### The SO-101 in recent papers
- Huang et al., [VLA-REPLICA](https://arxiv.org/abs/2605.20774) (arXiv, 2026): self-assembled SO-101
  arms have different servo offsets, so they define a common zero pose for all arms.
- Yu and Qiu, [Benchmarking Vision-Language-Action Models on SO-101](https://arxiv.org/abs/2606.08881)
  (arXiv, 2026): list actuator noise, backlash, latency and imperfect calibration as error sources, but
  do not measure them.
- Kripner and Straka, [VLA Adaptation with Real and Simulated Data: A Case Study on Robotic Chess](https://arxiv.org/abs/2611.12676)
  (arXiv, 2026): the real arm's joint zeros differ from the simulator's by a constant offset per joint.

None of these measure how much a zero offset costs in a precise placing task. The sweep in R.3 gives
that number for this cell, in simulation: 0.5° per joint 90 %, 1° 46.7 %, 2° 10.8 %.

### Camera models and synthetic training data
- Tobin et al., [Domain Randomization for Transferring Deep Neural Networks from Simulation to the Real World](https://arxiv.org/abs/1703.06907)
  (IROS 2017): the idea behind the randomised training images of the detector.
- Carlson et al., [Modeling Camera Effects to Improve Visual Learning from Synthetic Data](https://arxiv.org/abs/1803.07721)
  (ECCV Workshops 2018): blur, exposure, noise and colour effects added to synthetic training images.
- Elmquist, Serban and Negrut, [Camera simulation for robot simulation: how important are various camera model components?](https://arxiv.org/abs/2211.08599):
  colour and exposure matter more than noise for their tasks. In my printed-sheet ablation (R.1c) the
  tone curve and the noise both mattered (+21.4 and +18.1 points when left out); small, thin objects
  and printed ink are a different case from their driving scenes.

### Testing drivers against emulated hardware
- Barbie and Hasselbring, [Toward Reproducibility of Digital Twin Research: Exemplified with the PiCar-X](https://arxiv.org/abs/2408.13866)
  (2024): the "digital twin prototype", where emulators replace sensors and actuators so the same
  software can be tested in CI.
- [simport](https://github.com/karon-kali/simport) (2026): runs real ROS 2 drivers against simulated
  devices that speak the real protocol (serial, CAN, network), with Dynamixel and other examples.
  The Feetech emulator in this repo follows the same idea for the STS servo bus.

---

## Repository layout
```
sim/            MuJoCo models (SO-101 from MuJoCo Menagerie + DIN-rail scenes) and so101_sim package
  so101_sim/    kinematics.py, ik.py, scene.py, pick_place.py
    feetech/    STS3215 servo model, Feetech protocol + emulator, virtual serial bus, MuJoCo coupling, client
  scripts/      demos (IK, scene viewer, pick-and-place runs), IK benchmark, virtual bus, servo model report
  tests/        pytest: FK, Jacobian/IK, scene, pick-and-place, URDF<->MJCF consistency, servo model, protocol, bus
perception/     so101_perception package: calibration, synthetic data, pose estimation, hand-eye,
                camera model, gap study, kinematic calibration
  scripts/      checkerboard PDF, capture (Windows), calibration, dataset generation, YOLO train/eval,
                real-camera sheet test (PDF, capture, phone photo preparation, evaluation, error analysis),
                pose evaluation, hand-eye calibration, camera-driven pick-and-place,
                webcam bursts + camera model, camera ablation, gap study
  calibration/  camera and hand-eye calibration results (YAML)
  tests/        pytest: calibration, synthetic data, pose estimation, hand-eye, camera model,
                gap study, kinematic calibration
models/         the trained block detector (YOLO26n-OBB, 5.7 MB)
ros2_ws/src/    ROS 2 packages (description, bringup, interfaces, safety, moveit_config, feetech_bus, so101_hardware)
experiments/    trial logs (CSV), benchmark results (JSON), decision records and gap-study summaries (MD)
media/          GIFs and images for this README
Dockerfile, compose.yaml   headless demo image (MuJoCo + detector on the CPU)
ROADMAP.md      plan and status of all phases
```

## Quick start
**Demo in Docker** (simulation, CPU only; the first run builds the 3 GB image, about 4 min on a laptop, then each run takes about 1 min):
```bash
docker compose run --rm demo     # -> demo_output/pick_place.gif + detections.png
```

**Full setup.** Tested on Windows 11 + WSL2 (Ubuntu 24.04), Python 3.12, ROS 2 Jazzy, RTX 3050 Ti 4 GB.
```bash
# Python side (simulation, perception)
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements-lock.txt && uv pip install -e .
pytest -q                                                  # 95 tests
python sim/scripts/run_pick_place.py --viewer              # watch the scripted pick-and-place
python perception/scripts/run_camera_pick_place.py --episodes 20   # camera-driven pipeline

# ROS 2 side (separate terminal, without the venv)
source /opt/ros/jazzy/setup.bash && cd ros2_ws
colcon build --symlink-install && source install/setup.bash
colcon test --packages-select so101_safety feetech_bus so101_hardware   # C++ unit tests
ros2 launch so101_bringup bringup.launch.py                # robot + controllers + RViz (mock hardware)
ros2 launch so101_safety safety.launch.py                  # safety monitor + simulated telemetry
ros2 launch so101_moveit_config demo.launch.py             # MoveIt 2 + RViz (Plan & Execute)
```

**Virtual hardware** (venv terminal + ROS terminals):
```bash
python sim/scripts/run_virtual_bus.py --viewer                       # venv: virtual servos at /tmp/so101_bus
ros2 launch so101_moveit_config demo.launch.py hardware:=feetech     # ROS: own driver + MoveIt
ros2 launch so101_safety safety.launch.py fake_telemetry:=false      # ROS: safety monitor on real telemetry
ros2 run so101_bringup go_to_pose.py park                             # ROS: homing after power-up
ros2 run so101_bringup demo_trajectory.py                             # ROS: demo trajectory
```

**IK benchmark** (needs both environments):
```bash
python sim/scripts/ik_benchmark.py make                    # venv: poses + own IK
ros2 run so101_moveit_config compare_ik_moveit.py          # ROS, with demo.launch.py running
python sim/scripts/ik_benchmark.py report                  # venv: comparison table
```

## Tech stack
Python, NumPy, SciPy, MuJoCo; ROS 2 Jazzy, ros2_control (own hardware plugin, pluginlib), MoveIt 2
(OMPL, pick_ik), rclcpp (C++17), gtest; Feetech STS serial protocol, POSIX termios / pseudo-terminals; OpenCV; Ultralytics YOLO26-OBB, PyTorch; WSL2
