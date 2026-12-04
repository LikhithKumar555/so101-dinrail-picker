# SO-101 DIN-Rail Picker

[![CI](https://github.com/LikhithKumar555/so101-dinrail-picker/actions/workflows/ci.yml/badge.svg)](https://github.com/LikhithKumar555/so101-dinrail-picker/actions/workflows/ci.yml)

A low-cost SO-101 robot arm that finds DIN-rail terminal blocks with a camera and places them on a
rail. Everything runs in simulation for now, but the hardware driver is written so that it can run
on a real arm.

![The arm places three terminal blocks on the rail](media/pick_place.gif)

<sub>MuJoCo simulation, about 2x speed. Blocks of 5.2, 8.2 and 12.2 mm width on a TS35 rail.</sub>

## What it does

A camera above the table takes a picture. A YOLO detector, which I trained only on rendered images,
finds the blocks. From each detection I compute the block's position, angle and width on the table.
My own inverse kinematics then moves the arm to pick each block and place it in its slot on the rail.
The software is written in Python and C++, with ROS 2, MoveIt 2 and MuJoCo.

## Results

| What | Result | Source |
|---|---|---|
| Camera-driven pick and place | 60 of 60 blocks placed | simulation |
| Block detector, trained only on rendered images | finds 99.2 % of the blocks | simulation |
| Same detector on a printed test sheet, phone camera | 84.9 % of the blocks graspable | real camera |
| Webcam calibration | 0.305 px reprojection error | real camera |
| 1° error in every joint's zero position | 41.7 % placed; 100 % after calibrating it | simulation |

## How it works

```mermaid
flowchart LR
    cam[Camera] --> det[YOLO detector]
    det --> pose[Block position<br/>on the table]
    pose --> ik[My IK]
    ik --> ctrl[ros2_control]
    ctrl --> drv[My C++ driver]
    drv --> bus[Servo bus]
    bus --> sim[Simulated servos<br/>+ MuJoCo]
    bus -.-> arm[Real SO-101<br/>later]
```

The driver sends the same serial messages that real Feetech servos expect. On the other end there is
a small servo simulator that I wrote, connected to MuJoCo. A real arm would only need a different
port name and its own joint calibration.

## Run it

```bash
docker compose run --rm demo
```

The first run builds the image (about 4 minutes). Then it runs one pick-and-place episode and saves
a GIF and the detection image in `demo_output/`.

## What went wrong and what I learned

**A joint limit the encoder cannot show.** MoveIt refused to plan, because the arm rests on its
mechanical stop at an angle between two encoder steps, and the nearest reading was just outside the
limit in the URDF. I moved the limit by three encoder steps.

**The camera was not the problem.** I expected camera noise to hurt most when I made the simulation
more realistic. It did not. A 1° error in each joint's zero position halved the success rate.
Estimating these errors during the camera calibration fixed it in simulation.

**What I learned.** A software joint limit has to cover every pose the arm can really rest in,
plus the resolution of the encoder that measures it. A large tracking error usually means a
contact the planner doesn't know about, and mock hardware hides that because it always follows
perfectly. When timestamps go wrong, I now measure the clock first and let only one service set
the time. And before improving anything, I switch on one error source at a time and measure,
because the joint calibration mattered far more than the camera I had expected to fix.

## Limitations

- No real arm yet. Only the webcam calibration and the printed-sheet test use a real camera.
- A flat printed sheet cannot test block height or shadows.
- The simulation does not include block friction, rail tolerances or lighting changes.

## Next steps

- Run the same driver and URDF on a real SO-101 on a TurtleBot 4 (university project course).
- Retrain the detector on more realistic images for the real webcam.
- Try imitation learning on the real arm.

## More

The full write-up with all numbers, engineering notes and related papers is in
[docs/DETAILS.md](docs/DETAILS.md). The order in which I built the project is in [ROADMAP.md](ROADMAP.md).

SO-101 model: [TheRobotStudio/SO-ARM100](https://github.com/TheRobotStudio/SO-ARM100) and
[MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie) (Apache-2.0).
Detector: Ultralytics YOLO (AGPL-3.0). Code in this repository: see [LICENSE](LICENSE).
