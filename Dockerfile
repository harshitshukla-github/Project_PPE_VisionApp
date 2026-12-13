# syntax=docker/dockerfile:1
# The PPB server: the API, the dashboard and the detector, on CPU.
# deploy/compose.yaml builds and runs it; docs/deployment.md has the steps.
# The model weights are not in the image: they are mounted at /app/models.

FROM node:24-slim AS dashboard
WORKDIR /admin
COPY admin/package.json admin/package-lock.json ./
RUN npm ci --no-audit --no-fund
COPY admin ./
RUN npm run build

FROM python:3.12-slim
WORKDIR /app

# The versions in uv.lock, without what only training, datasets, notebooks and
# tests use. torch comes from PyTorch's CPU index, at the version in the lock
# less its "+cu124": the CUDA build and its nvidia packages add gigabytes that a
# server without a GPU can't use. opencv-python needs a display library; the
# headless build gives the same cv2.
COPY pyproject.toml uv.lock ./
RUN --mount=from=ghcr.io/astral-sh/uv:0.10.11,source=/uv,target=/usr/local/bin/uv <<'SH'
set -eu
export UV_NO_CACHE=1 UV_SYSTEM_PYTHON=1
lock() { uv export --frozen --no-emit-project --no-header --no-annotate "$@"; }

lock --no-hashes | sed -nE 's/^(torch|torchvision)==([0-9.]+)\+cu.*/\1==\2/p' > /tmp/torch.txt
test "$(wc -l < /tmp/torch.txt)" -eq 2
uv pip install --no-deps --index-url https://download.pytorch.org/whl/cpu -r /tmp/torch.txt

skip=""
for package in \
    opencv-python albumentations roboflow kaggle supervision pycocotools \
    mlflow tensorboard seaborn onnx onnxruntime jupyterlab ipywidgets \
    pytest pytest-cov ruff triton \
    $(lock --no-hashes | sed -nE 's/^(nvidia-[a-z-]+-cu12)==.*/\1/p')
do skip="$skip --prune $package"; done
lock $skip --no-emit-package torch --no-emit-package torchvision > /tmp/server.txt
uv pip install --no-deps --require-hashes -r /tmp/server.txt
rm /tmp/torch.txt /tmp/server.txt
SH

COPY cli.py ./
COPY configs configs
COPY src src
COPY --from=dashboard /admin/dist admin/dist

# Not root. The photo folder is made here so that a new volume mounted on it
# belongs to this user.
RUN useradd --uid 10001 --no-create-home ppb \
    && mkdir -p data/photos \
    && chown ppb data/photos
USER ppb

# Ultralytics and matplotlib write their settings under /tmp. Ultralytics is
# kept from installing packages and from going online.
ENV PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp \
    MPLCONFIGDIR=/tmp/matplotlib \
    YOLO_AUTOINSTALL=false \
    YOLO_OFFLINE=true \
    PPB_DEVICE=cpu

EXPOSE 8000
CMD ["python", "cli.py", "serve", "--model", "yolo11l"]
