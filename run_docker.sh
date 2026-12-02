#!/usr/bin/env bash
# Collects the host details the container cannot see, builds the image and
# runs the whole pipeline. Outputs are written to ./results and ./data.
set -euo pipefail
cd "$(dirname "$0")"

export HOST_UID="$(id -u)" HOST_GID="$(id -g)"
export HOST_OS="$(. /etc/os-release 2>/dev/null && echo "$PRETTY_NAME" || uname -s)"
export HOST_KERNEL="$(uname -sr)"
export HOST_MACHINE="$(cat /sys/class/dmi/id/sys_vendor /sys/class/dmi/id/product_name 2>/dev/null | paste -sd' ' || true)"
export HOST_GPU="$(lspci 2>/dev/null | grep -iE 'vga|3d controller' | sed 's/^.*controller: //' | paste -sd';' || true)"
export DOCKER_VERSION="$(docker version --format '{{.Server.Version}}')"

docker pull -q python:3.13-slim
export BASE_IMAGE="$(docker image inspect python:3.13-slim --format '{{index .RepoDigests 0}}')"

docker compose build
docker compose run --rm midterm
