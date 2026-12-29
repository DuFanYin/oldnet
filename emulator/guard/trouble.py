"""What of a look at the host is a reason to end a bring-up, or not to begin one: functions of what was read alone
(watchdog.py and lifecycle.up() read it)."""

from dataclasses import dataclass

from emulator.host.this_host import MEMORY_FLOOR, MEMORY_MARGIN

PROBE_LIMIT_S = 10.0  # a write of 4 KiB to a disk not back for so long: the disk stands still
MARK_LIMIT_S = 20.0  # the host's side marks its look every 5 s (host_watch.PERIOD): four of them missed

GIB = 1 << 30


@dataclass(frozen=True)
class HostSide:
    """What the host's side of the guard said last (host_watch.py): when it looked (unix time), and what it found wrong
    ("": nothing)"""

    looked_at: float
    wrong: str


@dataclass(frozen=True)
class Look:
    """What was read at one look: when (unix time); how long ago the last probe of the repository's disk was back; the
    host's available memory; what the container holds, and its limit (None: none); the host's side (None: it has said
    nothing)"""

    now: float
    probe_age_s: float
    available: int
    held: int
    limit: int | None
    host_side: HostSide | None


def read_mark(text: str) -> HostSide | None:
    """the host's side by its file: a line with when it looked, one with what is wrong; None of another text"""
    when, _, wrong = text.partition("\n")
    try:
        return HostSide(float(when), wrong.strip())
    except ValueError:
        return None


def find_silence(look: Look) -> str | None:
    """why the host's side does not stand by; None: it does"""
    if look.host_side is None:
        return "the host's side of the guard has said nothing"
    if (age := look.now - look.host_side.looked_at) >= MARK_LIMIT_S:
        return f"the host's side of the guard last looked {age:.0f} s ago"
    return None


def find_trouble(look: Look) -> str | None:
    """why a bring-up must not go on, nor begin; None: it may"""
    if look.probe_age_s >= PROBE_LIMIT_S:
        return f"the probe of the repository's disk has not come back for {look.probe_age_s:.0f} s"
    if silence := find_silence(look):
        return silence
    if look.host_side and look.host_side.wrong:
        return f"the host: {look.host_side.wrong}"
    if look.available < MEMORY_FLOOR:
        return (
            f"the host has {look.available / GIB:.0f} GiB available, under the {MEMORY_FLOOR / GIB:.0f} GiB kept "
            f"for its other users"
        )
    if look.limit is not None and look.limit - look.held < MEMORY_MARGIN:
        return (
            f"the container holds {look.held / GIB:.0f} GiB, within {MEMORY_MARGIN / GIB:.0f} GiB of its limit, "
            f"{look.limit / GIB:.0f} GiB"
        )
    return None


def find_shortfall(holds: int, available: int) -> str | None:
    """why nodes that hold so much must not come up on a host with so much available; None: they may"""
    if available - holds >= MEMORY_FLOOR:
        return None
    return (
        f"the nodes hold up to {holds / GIB:.1f} GiB and the host has {available / GIB:.1f} GiB available: "
        f"{(available - holds) / GIB:.1f} GiB would be left, under the {MEMORY_FLOOR / GIB:.0f} GiB kept for its "
        f"other users"
    )
