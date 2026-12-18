"""A block that Ctrl-C, SIGTERM and SIGHUP do not cut short (held()): bringing the emulator up or down, stopping
processes. What those signals do otherwise is emulator.harness.end_on()'s."""
import signal
import threading
from contextlib import contextmanager

ENDING = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_holding = False


@contextmanager
def held():
    """Run the block with SIGINT, SIGTERM and SIGHUP held back: one that comes meanwhile is recorded, and once the
    block is over (however it ends) the handlers it had are back and the first one recorded is raised again, so that
    they act on it then. Only in the main thread (where Python runs its handlers); a block inside another holds
    nothing of its own."""
    global _holding
    if _holding or threading.current_thread() is not threading.main_thread():
        yield
        return
    got = []

    def record(sig, frame):
        got.append(sig)

    old = {s: signal.signal(s, record) for s in ENDING}
    _holding = True
    try:
        yield
    finally:
        _holding = False
        for s, h in old.items():
            signal.signal(s, h if h is not None else signal.SIG_DFL)
        if got:
            signal.raise_signal(got[0])
