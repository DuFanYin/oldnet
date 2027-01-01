# Environment for OldNet: the compiler and the tools that the build, the checks and the emulator use. How the container
# is made and run, plainly for the protocol and the simulator or with the capabilities that emulated nodes need:
# docs/running.md. No build context is needed: docker build -t oldnet:26.04 - < Dockerfile
FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential cmake pkg-config git ca-certificates curl file time python3 sudo \
      procps util-linux iproute2 iputils-ping iperf3 netcat-openbsd \
      clang clang-tidy-21 libclang-rt-21-dev nodejs openjdk-21-jre-headless \
    && rm -rf /var/lib/apt/lists/*

# build-essential: the C++ is built with GCC (C++23).
# iproute2, and for the emulator's own checks iputils-ping, iperf3 and netcat: an emulated node is a network namespace
# with a shaped link, made and measured with these.
# clang-tidy-21: the static checks of the C++. clang, libclang-rt-21-dev: clang's sanitizers, among them the one that
# says at run time which conversion nobody wrote changed a value (-fsanitize=implicit-conversion).
# nodejs: the playback page's fold of a run's events is tested where it runs, in JavaScript
# (tests/experiments/playback/).
# openjdk-21-jre-headless: the specifications are checked with TLC (spec/run.py), which is below.

# TLC, the model checker of the TLA+ specifications (spec/): the current build of the tlaplus project's 1.8.0 line,
# which is replaced in place. spec/expected.tsv says what every configuration must come to, whichever build checks it.
RUN mkdir -p /opt/tla && \
    curl -fsSL -o /opt/tla/tla2tools.jar https://github.com/tlaplus/tlaplus/releases/download/v1.8.0/tla2tools.jar

# uv manages the repository's Python environment (pyproject.toml, uv.lock, .venv).
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /usr/local/bin/
# The emulator runs Python as root in the mounted tree: no bytecode, so no root-owned files there.
ENV PYTHONDONTWRITEBYTECODE=1

# Run as uid 1000 like the host user; the image's ubuntu user already is.
# Node setup (namespaces, cgroups, qdiscs) runs as root via docker exec -u root.
RUN echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
USER ubuntu
