# Standalone TerraRoute Wave-1 runner image (detached from archived capstone repo).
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

RUN apt-get update && apt-get install -y --no-install-recommends \
      ca-certificates \
      curl \
      git \
    && rm -rf /var/lib/apt/lists/* \
    && curl -fsSL https://pixi.sh/install.sh | sh \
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

# Overlay CUDA-enabled PyTorch into the locked Pixi env without altering pixi.lock.
# Requires Vertex AI NVIDIA_TESLA_T4 (or compatible CUDA >= 12.1 driver) at runtime.
ARG TORCH_CUDA_INDEX="https://download.pytorch.org/whl/cu124"
RUN pixi run --no-lockfile-update python -m pip install --no-cache-dir --force-reinstall \
      --index-url "${TORCH_CUDA_INDEX}" \
      torch
