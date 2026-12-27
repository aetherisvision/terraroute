# Standalone TerraRoute Wave-1 runner image.
# Multi-target build:
#   cpu -> Pixi locked environment (ESMF/xESMF/Pyresample + CPU-only PyTorch + tests)
#   gpu -> Extends cpu with CUDA PyTorch wheels for NVIDIA T4 Vertex AI CNN jobs

FROM debian:bookworm-slim AS cpu

ENV DEBIAN_FRONTEND=noninteractive \
    PIXI_HOME=/opt/pixi \
    PATH="/opt/pixi/bin:${PATH}" \
    PYTHONNOUSERSITE=1 \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1

ARG PIXI_VERSION="v0.87.0"
RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
    && rm -rf /var/lib/apt/lists/* \
    && mkdir -p /opt/pixi/bin \
    && curl -fsSL "https://github.com/prefix-dev/pixi/releases/download/${PIXI_VERSION}/pixi-x86_64-unknown-linux-musl.tar.gz" \
       | tar -xz -C /opt/pixi/bin pixi \
    && pixi --version

WORKDIR /app

# Cache the 1.5 GiB conda-forge ESMF/xESMF/Pyresample layer separately from source edits.
COPY pyproject.toml README.md pixi.toml pixi.lock ./
COPY src/ ./src/
RUN pixi install --locked \
    && pixi run --locked versions

COPY . /app

ENTRYPOINT ["/bin/bash"]

FROM cpu AS gpu

# Overlay CUDA 12.6 PyTorch (compatible with Vertex AI T4 host drivers) into the
# locked Pixi env without altering pixi.lock. Uses uv from its official image (pip
# is intentionally absent from pixi.lock). Do NOT pass --extra-index-url PyPI, or
# uv will silently pull CUDA 13.x wheels from PyPI. run_job.sh switches to
# `pixi run --frozen --no-install` when TERRAROUTE_GPU=1 so CUDA wheels stay intact.
ARG TORCH_CUDA_INDEX="https://download.pytorch.org/whl/cu126"
ARG TORCH_VERSION="2.14.1+cu126"
ENV TERRAROUTE_GPU=1
COPY --from=ghcr.io/astral-sh/uv:0.6.14 /uv /usr/local/bin/uv
RUN uv pip install --python /app/.pixi/envs/default/bin/python \
      --no-cache --reinstall-package torch \
      --index-url "${TORCH_CUDA_INDEX}" \
      "torch==${TORCH_VERSION}" \
    && /app/.pixi/envs/default/bin/python -c \
      "import torch; print(torch.__version__, torch.version.cuda); assert torch.version.cuda and torch.version.cuda.startswith('12.'), f'Unexpected CUDA: {torch.version.cuda}'"
