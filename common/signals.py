"""Ctrl-C, SIGTERM and SIGHUP: how experiments end on them (end_on), and a block that they do not cut short
(deferred_signals), as when the emulator is brought up or down."""

import os
import signal
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from types import FrameType
from typing import NoReturn

ENDING = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
_is_deferring = False


@contextmanager
def deferred_signals() -> Iterator[None]:
    """Defers SIGINT, SIGTERM and SIGHUP while the block runs. Once it is over, however it ends, the first that came is
    raised again for the handlers that were there before. In a thread other than the main one it does nothing: Python
    runs its handlers in the main thread."""
    global _is_deferring
    if _is_deferring or threading.current_thread() is not threading.main_thread():
        yield
        return
    got = []

    def record(sig: int, frame: FrameType | None) -> None:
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


def end_on(prog: str) -> None:
    """From here on the first Ctrl-C, SIGTERM or SIGHUP raises SystemExit(128 + the signal) in the main thread, so that
    prog leaves through every finally. Later ones are ignored: a second Ctrl-C does not cut that short."""

    def ended_by(sig: int, frame: FrameType | None) -> NoReturn:
        for s in ENDING:
            signal.signal(s, signal.SIG_IGN)
        os.write(2, f"{prog}: {signal.Signals(sig).name}: stopping, cleaning up first\n".encode())
        raise SystemExit(128 + sig)

    for s in ENDING:
        signal.signal(s, ended_by)
