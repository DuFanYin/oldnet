"""The delay of an emulated link: the probe that measures it (probes/latency.c, run in the nodes) and what it should be,
by the shaping its links have."""

from pathlib import Path

from common import BUILD, built
from emulator.cluster import network
from emulator.cluster.cluster import Shaping

PROBES = Path(__file__).resolve().parent / "probes"
LATENCY = BUILD / "probes" / "latency"


def need_latency_probe() -> None:
    """Ends the process unless the probe is built from its source as it is."""
    built(LATENCY, PROBES / "latency.c")


def frames(udp_payload: int, mtu: int = 1500) -> list[int]:
    """Ethernet frame lengths (as the qdisc counts them) of one UDP datagram."""
    data, out = udp_payload + 8, []
    while data > 0:
        n = min(mtu - 20, data)
        out.append(14 + 20 + n)
        data -= n
    return out


def netem_mean_crossed(sizes: list[int], delay: float, spread: float, rate_bps: float, steps: int = 4000) -> float:
    """The mean time (s) until the last of the packets handed to an idle uplink at once (a datagram's frames) has
    crossed it as netem shapes it, each packet's delay drawn evenly within spread of delay: the latest, over the
    packets, of a packet's delay and the sending of the bytes from it on. steps: of the numerical integration."""
    after = [sum(sizes[j:]) * 8 / rate_bps for j in range(len(sizes))]
    lo, hi = delay - spread, delay + spread
    least = lo + after[0]
    if hi <= lo:
        return least
    h, over = (hi - lo) / steps, 0.0
    for k in range(steps):  # the integral of the chance that it has not crossed yet
        x, under = least + (k + 0.5) * h, 1.0
        for a in after:
            under *= min(1.0, (x - a - lo) / (hi - lo))
        over += 1 - under
    return least + over * h


def expected_latency_us(shaping: Shaping, payload: int) -> tuple[float, float]:
    """(the uplink's mean delay, the mean one-way time of a datagram of payload bytes), wall-clock us, from one node to
    another on quiet links so shaped. The one-way time is that of all the datagram's frames across the uplink
    (netem_mean_crossed) and of the last across the downlink, which is faster: the frames before it are through."""
    f = frames(payload)
    delay, spread = network.time_us(shaping.up.delay), network.time_us(shaping.up.jitter)
    crossed = netem_mean_crossed(f, delay / 1e6, spread / 1e6, network.rate_bps(shaping.up.rate)) * 1e6
    return delay, crossed + f[-1] * 8 / network.rate_bps(shaping.down.rate) * 1e6
