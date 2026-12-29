# Environment for OldNet: many emulated small nodes (network namespaces,
# veth, tc netem or eBPF + fq, cgroups) and microvm nodes on one host
# without sudo. KVM, tun and vhost-net come in with --device; see
# README.md (Setup). No build context is needed: docker build -t oldnet:26.04 - < Dockerfile
FROM ubuntu:26.04

ENV DEBIAN_FRONTEND=noninteractive
RUN apt-get update && apt-get install -y --no-install-recommends \
      build-essential flex bison bc cpio kmod rsync file xz-utils zstd perl \
      libelf-dev libssl-dev zlib1g-dev libnuma-dev pkg-config cmake \
      ccache gdb git ca-certificates curl python3 sudo \
      qemu-system-x86 virtme-ng virtiofsd busybox-static udev \
      iproute2 ethtool iperf3 iputils-ping tcpdump netcat-openbsd socat \
      bpftrace stress-ng rt-tests numactl procps util-linux strace time \
      clang llvm libbpf-dev bpftool linux-perf clangd-21 clang-tidy-21 libclang-rt-21-dev nodejs \
    && rm -rf /var/lib/apt/lists/*

# nodejs: the playback page's fold of a run's events is tested where it runs, in JavaScript
# (tests/experiments/playback/).

# clangd-21, the version of the clang above: renames across the code by what each name refers to, not by its text,
# through its language server (textDocument/rename, on the compile_commands.json that cmake exports).

# clang-tidy-21, of that version too: the static checks of the C++. libclang-rt-21-dev: clang's sanitizers, among them
# the one that says at run time which conversion nobody wrote changed a value (-fsanitize=implicit-conversion).

# perf (linux-perf: one package whatever the kernel) for the ubuntu user too: the host's kernel.perf_event_paranoid
# lets only a privileged process count, and the container has SYS_ADMIN (README.md, Setup).
RUN setcap cap_sys_admin+ep /usr/bin/perf

# uv manages the repo's Python environment (pyproject.toml, uv.lock, .venv).
COPY --from=ghcr.io/astral-sh/uv:0.13.7 /uv /uvx /usr/local/bin/
# The emulator runs Python as root in the mounted tree: no bytecode, so no root-owned files there.
ENV PYTHONDONTWRITEBYTECODE=1

# Run as uid 1000 like the host user; the image's ubuntu user already is.
# Node setup (namespaces, cgroups, qdiscs) runs as root via docker exec -u root.
RUN echo 'ubuntu ALL=(ALL) NOPASSWD:ALL' > /etc/sudoers.d/ubuntu
USER ubuntu
ENV CCACHE_DIR=/ccache
