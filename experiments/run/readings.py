"""An emulated run's network readings: what the host did to the emulated network while the requests ran, a second
at a time. On each thread that has nodes the emulator has one more node, a probe end, on a link like theirs
(procs.emulation_config()). Each end sends another a small datagram every EVERY s of the host's clock
(emulator/validate/probes/latency.c), and says once a second what came (probe<k>.log: the second's end on the
monotonic clock in ns, the datagrams received, the mean and the greatest of their time one way to the kernel's receive
in us, the mean and the greatest of the time from there to the probe's own receive, which is how long it waited for
its thread); the threads' NET_RX and NET_TX softirqs of each second go to softirqs.tsv. Read beside the nodes' logs:
a second in which the links were late, or a thread did not run what was ready on it, is the host's, not the
protocol's. No verdict."""
import threading
import time
from pathlib import Path

from emulator.host import parse_list

EVERY = 0.1     # s of the host's clock from one datagram of an end to its next
SIZE = 64       # a datagram's bytes: one frame


class NetworkReadings:
    """the probe ends running, and the threads' softirqs sampled, for the block; summary() once the run's logs are
    written (Run.stop_all())"""

    def __init__(self, run):
        self.run, self.ends = run, list(run.place.probes)
        self.procs, self.stop, self.sampler = [], threading.Event(), None

    def __enter__(self):
        r, place = self.run, self.run.place
        if len(self.ends) < 2:
            return self
        from emulator.validate.common import PROBE
        hosts = r.dir / "probes.tsv"
        hosts.write_text("".join(f"{k}\t{place.at(i)['ns']}\t{place.ip(i)}\t{place.at(i)['cpus']}\n"
                                 for k, i in enumerate(self.ends)))
        start = time.monotonic_ns() + 10**9
        for k, i in enumerate(self.ends):
            cmd = [PROBE / "latency", "--hosts", hosts, "--self", k, "--size", SIZE,
                   "--period-us", round(EVERY * 1e6 * (len(self.ends) - 1)), "--start", start, "--dur", 10**7,
                   "--series-ms", 1000]
            self.procs.append(place.popen(r.logs, i, cmd, r.dir / f"probe{k}.log", "w"))
        self.sampler = threading.Thread(target=self.softirqs, name="softirqs", daemon=True)
        self.sampler.start()
        return self

    def __exit__(self, *exc):
        self.stop.set()
        if self.sampler:
            self.sampler.join()
        for p in self.procs:
            if p.poll() is None:
                p.kill()
        for p in self.procs:
            p.wait()

    def softirqs(self):
        cpus = sorted({c for i in self.ends for c in parse_list(self.run.place.at(i)["cpus"])})

        def look():
            lines = Path("/proc/softirqs").read_text().splitlines()
            col = {name: k for k, name in enumerate(lines[0].split())}
            rows = {x.split()[0]: x.split()[1:] for x in lines[1:]}
            return [int(rows[what][col[f"CPU{c}"]]) for what in ("NET_RX:", "NET_TX:") for c in cpus]

        with open(self.run.dir / "softirqs.tsv", "w") as f:
            f.write("mono_ns\t" + "\t".join(f"{what}{c}" for what in ("rx", "tx") for c in cpus) + "\n")
            last = look()
            while not self.stop.wait(1.0):
                now = look()
                moved = "\t".join(str(b - a) for a, b in zip(last, now, strict=True))
                f.write(f"{time.monotonic_ns()}\t{moved}\n")
                last = now

    def summary(self):
        """what the ends said, for the report (report.network_lines()); None with no probe ends. Times one way in
        the device's ms (the host's / the dilation), the wait for the thread in the host's"""
        if not self.procs:
            return None
        from emulator.validate.network import expected_oneway_us
        r, f = self.run, self.run.a.dilation
        rows = []       # (the mark ns, the end's CPUs, received, kernel mean, kernel most, wait mean, wait most) us
        for k, i in enumerate(self.ends):
            for line in (r.dir / f"probe{k}.log").read_text().splitlines():
                x = line.split()
                if len(x) == 6 and x[0].isdigit():
                    rows.append((int(x[0]), r.place.at(i)["cpus"], int(x[1]), *map(float, x[2:])))
        got = [x for x in rows if x[2]]
        n = sum(x[2] for x in got)
        if not n:
            return {"ends": len(self.ends), "received": 0}
        late, slow = max(got, key=lambda x: x[4]), max(got, key=lambda x: x[6])

        def at(x):
            return round((x[0] - r.log_t0) / 1e9 / f, 1)

        return {"ends": len(self.ends), "every_s": EVERY, "received": n, "seconds": len(rows),
                "silent": len(rows) - len(got),
                "oneway_ms": round(sum(x[2] * x[3] for x in got) / n / 1e3 / f, 4),
                "expected_ms": round(expected_oneway_us(r.place.cluster, SIZE)[1] / 1e3 / f, 4),
                "oneway_most": {"ms": round(late[4] / 1e3 / f, 4), "at": at(late), "cpu": late[1]},
                "wait_us": round(sum(x[2] * x[5] for x in got) / n, 1),
                "wait_most": {"ms": round(slow[6] / 1e3, 4), "at": at(slow), "cpu": slow[1]}}
