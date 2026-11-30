# Headless demo of the camera-driven pick-and-place (simulation): MuJoCo + YOLO detector on the CPU.
#   docker compose run --rm demo        -> demo_output/pick_place.gif, demo_output/detections.png
# ROS 2 is not in this image; it is built and tested in CI (.github/workflows/ci.yml).
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MUJOCO_GL=egl \
    YOLO_CONFIG_DIR=/tmp/ultralytics \
    MPLCONFIGDIR=/tmp/matplotlib

# Mesa: OpenGL on the CPU through EGL (no GPU in the container).
# libgl1 + libglib2.0-0: opencv-python, which ultralytics installs next to the headless build.
RUN apt-get update \
 && apt-get install -y --no-install-recommends libegl1 libegl-mesa0 libgl1-mesa-dri libgl1 libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# CPU-only PyTorch first (the default wheels bring several GB of CUDA libraries),
# then the pinned CI requirements and the detector library.
COPY requirements-ci.txt .
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.15.0 torchvision==0.29.2 \
 && pip install -r requirements-ci.txt ultralytics==8.4.211

COPY pyproject.toml .
COPY sim sim
COPY perception perception
COPY models models
RUN pip install --no-deps -e .

# Runs as root; afterwards the outputs are handed to the owner of the mounted folder (your user).
CMD ["sh", "-c", "python perception/scripts/demo.py --out /out; rc=$?; chown -R \"$(stat -c %u:%g /out)\" /out; exit $rc"]
