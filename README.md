# SO-101 DIN-Rail Picker

[![CI](https://github.com/LikhithKumar555/so101-dinrail-picker/actions/workflows/ci.yml/badge.svg)](https://github.com/LikhithKumar555/so101-dinrail-picker/actions/workflows/ci.yml)

A low-cost SO-101 robot arm that finds DIN-rail terminal blocks with a camera and places them on a
rail. Everything runs in simulation for now, but the hardware driver is written so that it can run
on a real arm.

![The arm places three terminal blocks on the rail](media/pick_place.gif)

<sub>MuJoCo simulation, about 2x speed. Blocks of 5.2, 8.2 and 12.2 mm width on a TS35 rail.</sub>

## What I built

- **Perception and motion.** A camera above the table takes a picture. A pretrained YOLO detector,
  fine-tuned only on synthetic (rendered) images, finds the blocks. From each detection I compute the
  block's position, angle and width on the table, and my own inverse kinematics moves the arm to
  pick each block and place it in its slot on the rail.
- **C++ library for the Feetech serial bus.** It builds and checks the servo packets (IDs, commands,
  checksum), talks to the serial port with timeouts, and returns error codes instead of throwing.
- **C++ ros2_control driver** for the arm's Feetech servos, tested against a servo emulator I wrote
  (motor model, register map and the real protocol, behind a virtual serial port).
- **ROS 2 safety node in C++.** It stops motion on overload, overheating, low voltage or missing
  telemetry. The stop is latched, and a reset only works once the fault is gone.
- **Tests and CI.** GoogleTest (43 C++ test cases) and pytest run on GitHub Actions on every push.

Tools: Python, C++, ROS 2 Jazzy, MoveIt 2, ros2_control, MuJoCo, YOLO.

## Results

| What | Result | Source |
|---|---|---|
| Camera-driven pick and place, my IK + the detector | 60 of 60 blocks placed | simulation |
| Detector on a printed 1:1 test sheet, phone camera | 84.9 % of the printed blocks graspable | real camera |
| 1° zero error in every joint, with realistic camera noise | 41.7 % placed; 100 % after estimating the errors inside the hand-eye calibration and teaching the rail position | simulation |
| My C++ ros2_control driver on my servo emulator | 100 Hz control loop, 0.66° RMS tracking error | simulation |

"Graspable" means within 3 mm and 5° of the true pose, with the right block type.

## How it works

```mermaid
flowchart LR
    subgraph P[Perception and motion, Python]
        cam[Camera] --> det[YOLO detector]
        det --> pose[Block position<br/>on the table]
        pose --> ik[My IK]
    end
    ik --> mj[MuJoCo arm<br/>pick-and-place runs]
    subgraph H[Hardware side, ROS 2 and C++]
        moveit[MoveIt 2] --> ctrl[ros2_control]
        ctrl --> drv[My C++ driver]
        drv --> bus[Feetech serial bus]
        bus --> emu[My servo emulator<br/>+ MuJoCo]
        drv --> safety[Safety node]
    end
    bus -.-> arm[Real SO-101<br/>later]
```

The two halves are tested separately today. The pick-and-place runs send my IK's joint angles straight
to the MuJoCo arm. The driver is tested with MoveIt trajectories over the emulated servo bus: it sends
the same serial messages that real Feetech servos expect. Joining the two is the first step on a real
arm, which would only need a different port name and its own joint calibration.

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
Estimating these errors inside the hand-eye calibration, and teaching the rail position with the
gripper, brought it back to 100 % in simulation.

What I learned: a software limit has to include every pose the arm can really rest in, plus the
resolution of the sensor. And before improving something, I now switch on one error source at a time
and measure, because my first guess about the biggest problem was wrong.

## Limitations

- No real arm yet. Only the webcam calibration and the printed-sheet test use a real camera.
- The camera-driven pick and place and the ROS 2 driver have only been tested separately.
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
