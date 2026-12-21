#!/usr/bin/env bash
# Installs the CUDA compiler on an Ubuntu 24.04 machine with no GPU, for compile checks.
set -euo pipefail
command -v nvcc >/dev/null && { nvcc --version | tail -2; exit 0; }
SUDO=""; [ "$(id -u)" -eq 0 ] || SUDO="sudo"
$SUDO apt-get update -qq
$SUDO env DEBIAN_FRONTEND=noninteractive apt-get install -y -qq --no-install-recommends \
  nvidia-cuda-toolkit g++-12
nvcc --version | tail -2
