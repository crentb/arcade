# syntax=docker/dockerfile:1
# =============================================================================
# Container image for ARCADE (CPU).
# Author: Cameron Renteria
#
# Installs the package (import name arcade_isar) with a CPU build of PyTorch and
# the dev tools on a slim Python base, so the signal processing, the networks
# and the test suite run in a reproducible container. This is the image CI
# builds, scans and smoke-tests, and the one a release pushes to GHCR.
#
# Intentionally NOT in this image: the radar data set (60 GB, fetched by its
# users from IEEE DataPort) and CUDA (GPU systems install their own PyTorch).
# =============================================================================
FROM python:3.12-slim

# OCI metadata. `source` links the published GHCR package to this repository.
LABEL org.opencontainers.image.title="arcade-isar" \
      org.opencontainers.image.description="Automotive Radar Classification And DEnoising: SNR improvement, self-supervised denoising and recognition for ISAR images of road vehicles (CPU image)" \
      org.opencontainers.image.source="https://github.com/crentb/arcade" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.authors="Cameron Renteria"

# --- 0. Apply Debian security updates ----------------------------------------
# A freshly pulled slim base can still contain OS packages for which Debian has
# already published fixed versions; the CI container gate blocks fixable
# CRITICAL/HIGH findings, so upgrading here closes that window. `upgrade` keeps
# this to in-place version bumps: nothing is added or removed.
RUN apt-get update \
 && DEBIAN_FRONTEND=noninteractive apt-get upgrade -y \
 && rm -rf /var/lib/apt/lists/*

# Reproducible, quiet Python: unbuffered output, no .pyc files, no pip cache.
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /app

# --- 1. Install metadata first for better layer caching ----------------------
# (pyproject reads README.md for the long description, so it must be present.)
COPY pyproject.toml README.md LICENSE NOTICE ./

# --- 2. Package sources and tests ----------------------------------------------
# The lessons come too: tests/test_lessons.py runs every worked answer and checks the
# exercise files, so the suite inside the image is the same suite CI runs on the checkout.
COPY arcade_isar/ arcade_isar/
COPY tests/ tests/
COPY docs/lessons/ docs/lessons/

# --- 3. CPU PyTorch first, then the package with dev and ml extras --------------
# The CPU wheel index keeps the image free of CUDA libraries (several GB) that a
# CPU container never uses; installing it first stops pip from pulling the
# default CUDA build to satisfy the torch requirement. filelock is then upgraded
# from PyPI: the CPU index serves an older copy with known vulnerabilities, which
# the image scan would report.
RUN python -m pip install --upgrade pip setuptools wheel \
 && python -m pip install torch --index-url https://download.pytorch.org/whl/cpu \
 && python -m pip install --upgrade filelock \
 && python -m pip install -e ".[dev,ml]"

# --- 4. Drop root ---------------------------------------------------------------
# Nothing in the image needs root at run time. A fixed, unprivileged UID owns
# the working tree so pytest can write its cache and temporary outputs.
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin arcade \
 && chown -R arcade:arcade /app
USER arcade

# --- 5. Default command: run the test suite to prove the image works -----------
CMD ["pytest", "-q"]
