"""An emulated run's network readings: what the host did to the emulated network while the requests ran, a second
at a time. On each thread that has nodes the emulator has one more node, a probe end, on a link like theirs
(launchers.emulated_places()). Each end sends another a small datagram every EVERY s of the host's clock, and says once
a second what came, in probe<k>.log (emulator/measure/probes/latency.c, --series-ms, says its columns); the threads'
network softirqs of each second go to softirqs.tsv. A second in which the links were late, or a probe waited for its
thread, is the host's, not the protocol's. They give no verdict."""

import subprocess
import threading
import time
from typing import TYPE_CHECKING, Any, NamedTuple

from common.ranges import parse_list
from emulator.host.facts import softirqs
from emulator.measure.link_delay import LATENCY, expected_latency_us
from experiments.run.launchers import EmulatedLauncher

if TYPE_CHECKING:
    from experiments.run.run import Run

EVERY = 0.1  # s of the host's clock from one datagram of an end to its next
SIZE = 64  # a datagram's bytes: one frame


class ProbeRow(NamedTuple):
    """What a probe end said of a second, us."""

    mark_ns: int
    cpus: str
    received: int
    kernel_mean: float
    kernel_most: float
    wait_mean: float
    wait_most: float


class NetworkReadings:
    """the probe ends running, and the threads' softirqs sampled, for the block; summary() once the run's logs are
    written (Run.stop_all())"""

    def __init__(self, run: Run, launcher: EmulatedLauncher) -> None:
        self.run, self.launcher, self.ends = run, launcher, launcher.probes
        self.procs: list[subprocess.Popen[bytes]] = []
        self.stop = threading.Event()
        self.sampler: threading.Thread | None = None

    def __enter__(self) -> NetworkReadings:
        r, launcher = self.run, self.launcher
        if len(self.ends) < 2:
            return self
        hosts = r.dir / "probes.tsv"
        hosts.write_text(
            "".join(
                f"{k}\t{launcher.at(i).ns}\t{launcher.ip(i)}\t{launcher.at(i).cpus}\n" for k, i in enumerate(self.ends)
            )
        )
        start = time.monotonic_ns() + 10**9
        for k, i in enumerate(self.ends):
            cmd = [
                LATENCY,
                "--hosts",
                hosts,
                "--self",
                k,
                "--size",
                SIZE,
                "--period-us",
                round(EVERY * 1e6 * (len(self.ends) - 1)),
                "--start",
                start,
                "--dur",
                10**7,
                "--series-ms",
                1000,
            ]
            self.procs.append(launcher.popen(r.logs, i, cmd, r.dir / f"probe{k}.log", "w"))
        self.sampler = threading.Thread(target=self.softirqs, name="softirqs", daemon=True)
        self.sampler.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self.stop.set()
        if self.sampler:
            self.sampler.join()
        for p in self.procs:
            if p.poll() is None:
                p.kill()
        for p in self.procs:
            p.wait()

    def softirqs(self) -> None:
        cpus = sorted({c for i in self.ends for c in parse_list(self.launcher.at(i).cpus)})

        def look() -> list[int]:
            seen = softirqs()
            return [seen[what][c] for what in ("NET_RX", "NET_TX") for c in cpus]

        with open(self.run.dir / "softirqs.tsv", "w") as f:
            f.write("mono_ns\t" + "\t".join(f"{what}{c}" for what in ("rx", "tx") for c in cpus) + "\n")
            last = look()
            while not self.stop.wait(1.0):
                now = look()
                moved = "\t".join(str(b - a) for a, b in zip(last, now, strict=True))
                f.write(f"{time.monotonic_ns()}\t{moved}\n")
                last = now

    def summary(self) -> dict[str, Any] | None:
        """what the ends said, for the report (report.network_lines()); None with no probe ends. Times one way in
        the device's ms (the host's / the dilation), the wait for the thread in the host's"""
        if not self.procs:
            return None
        r, f = self.run, self.run.options.dilation
        rows = []
        for k, i in enumerate(self.ends):
            for line in (r.dir / f"probe{k}.log").read_text().splitlines():
                x = line.split()
                if len(x) == 6 and x[0].isdigit():
                    rows.append(ProbeRow(int(x[0]), self.launcher.at(i).cpus, int(x[1]), *map(float, x[2:])))
        got = [x for x in rows if x.received]
        n = sum(x.received for x in got)
        if not n:
            return {"ends": len(self.ends), "received": 0}
        late, slow = max(got, key=lambda x: x.kernel_most), max(got, key=lambda x: x.wait_most)

        def at(x: ProbeRow) -> float:
            return round((x.mark_ns - r.log_t0) / 1e9 / f, 1)

        return {
            "ends": len(self.ends),
            "every_s": EVERY,
            "received": n,
            "seconds": len(rows),
            "silent": len(rows) - len(got),
            "oneway_ms": round(sum(x.received * x.kernel_mean for x in got) / n / 1e3 / f, 4),
            "expected_ms": round(expected_latency_us(self.launcher.cluster.shaping, SIZE)[1] / 1e3 / f, 4),
            "oneway_most": {"ms": round(late.kernel_most / 1e3 / f, 4), "at": at(late), "cpu": late.cpus},
            "wait_us": round(sum(x.received * x.wait_mean for x in got) / n, 1),
            "wait_most": {"ms": round(slow.wait_most / 1e3, 4), "at": at(slow), "cpu": slow.cpus},
        }
