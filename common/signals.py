"""Ctrl-C, SIGTERM and SIGHUP: a block they do not cut short (held()): bringing the emulator up or down, stopping
processes; and otherwise, the way experiments end on them (end_on()): through every finally."""
import os
import signal
import threading
from contextlib import contextmanager

ENDING = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_is_deferring = False


@contextmanager
def deferred_signals():
    """Run the block with SIGINT, SIGTERM and SIGHUP deferred: one that comes meanwhile is recorded, and once the
    block is over (however it ends) the handlers it had are back and the first one recorded is raised again, so that
    they act on it then. Only in the main thread (where Python runs its handlers); a block inside another holds
    nothing of its own."""
    global _is_deferring
    if _is_deferring or threading.current_thread() is not threading.main_thread():
        yield
        return
    got = []

    def record(sig, frame):
        got.append(sig)

    old = {s: signal.signal(s, record) for s in ENDING}
    _is_deferring = True
    try:
        yield
    finally:
        _is_deferring = False
        for s, h in old.items():
            signal.signal(s, h if h is not None else signal.SIG_DFL)
        if got:
            signal.raise_signal(got[0])


def end_on(prog):
    """From now on Ctrl-C, SIGTERM and SIGHUP raise SystemExit(128 + the signal) in the main thread, so that prog
    leaves through every finally (what it started stopped, the emulator brought down): the first says so on
    stderr; later ones are ignored, so that a second Ctrl-C does not cut that short. Every experiment's policy."""
    def ended_by(sig, frame):
        for s in ENDING:
            signal.signal(s, signal.SIG_IGN)
        os.write(2, f"{prog}: {signal.Signals(sig).name}: stopping, cleaning up first\n".encode())
        raise SystemExit(128 + sig)

    for s in ENDING:
        signal.signal(s, ended_by)
