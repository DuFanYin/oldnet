#!/usr/bin/env python3
"""The host's side of the emulator's watchdog: on the host, as the user, python3 emulator/host_watch.py [CONTAINER].

It only looks at the host, and writes one file in the emulator's container: while a container of the host is unhealthy
or restarting, or docker does not answer, CONTAINER's /dev/shm/oldnet-watch/STOP says which (emulator/watch.py ends
the run that is up, and no run starts); once none is, the file is removed. It never touches another container. A
line every PERIOD s to stdout: the load, the memory available, the host's processes in D state, what is wrong.

Meant to stay up, so that no run depends on anybody starting it:

  systemd-run --user --unit oldnet-host-watch --property Restart=always \\
      python3 /path/to/emulator/host_watch.py oldnet

(journalctl --user -u oldnet-host-watch for its lines; systemctl --user stop oldnet-host-watch to end it.) Standard
library only: the host has no environment of the repository's.
"""
import glob
import subprocess
import sys
import time

PERIOD = 5
STOP = "/dev/shm/oldnet-watch/STOP"


def wrong():
    """the containers that are unhealthy or restarting, as docker says; or that docker does not answer"""
    try:
        r = subprocess.run(["docker", "ps", "-a", "--format", "{{.Names}}\t{{.Status}}"], capture_output=True,
                           text=True, timeout=30)
    except subprocess.TimeoutExpired:
        return ["docker ps: no answer in 30 s"]
    return sorted(f"{n}: {s}" for n, s in (ln.split("\t", 1) for ln in r.stdout.splitlines() if "\t" in ln)
                  if "(unhealthy)" in s or s.startswith("Restarting"))


def d_state():
    out = []
    for f in glob.glob("/proc/[0-9]*/stat"):
        try:
            with open(f) as h:
                s = h.read()
        except OSError:
            continue
        if s[s.rfind(")") + 2] == "D":
            out.append(s[s.find("(") + 1:s.rfind(")")])
    return out


def tell(container, why):
    """STOP in the container, saying why; removed when there is nothing to say"""
    script = f"mkdir -p {STOP.rsplit('/', 1)[0]} && " + (f"printf '%s\\n' \"$1\" > {STOP}" if why else f"rm -f {STOP}")
    try:
        return subprocess.run(["docker", "exec", "-u", "root", container, "sh", "-c", script, "sh", why[:300]],
                              capture_output=True, timeout=20).returncode == 0
    except subprocess.TimeoutExpired:
        return False


def main():
    container = sys.argv[1] if len(sys.argv) > 1 else "oldnet"
    told = None
    while True:
        t0 = time.time()
        bad = wrong()
        why = "; ".join(bad)
        if why != told and tell(container, why):
            told = why
        ds = d_state()
        with open("/proc/meminfo") as f:
            avail = next(int(ln.split()[1]) for ln in f if ln.startswith("MemAvailable")) / 1e6
        with open("/proc/loadavg") as f:
            load = f.read().split()[0]
        print(f"{time.strftime('%F %T')} | load {load} | {avail:.0f} GB available | {len(ds)} in D state "
              f"{sorted(set(ds))[:6]} | {why or 'nothing wrong'}" + ("" if why == told else " (not told yet)"),
              flush=True)
        time.sleep(max(0.0, PERIOD - (time.time() - t0)))


if __name__ == "__main__":
    main()
