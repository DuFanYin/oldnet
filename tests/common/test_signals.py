"""common.signals: the signals held back while a block runs.

  docker exec oldnet uv run python -m unittest discover -p 'test_*.py'
"""
import signal
import unittest

from common.signals import held


class Held(unittest.TestCase):
    def test_a_signal_waits_for_the_block(self):
        got = []

        def handler(sig, frame):
            got.append(("handled", sig))
        old = signal.signal(signal.SIGHUP, handler)
        try:
            with held():
                signal.raise_signal(signal.SIGHUP)
                got.append("block done")
            self.assertEqual(got, ["block done", ("handled", signal.SIGHUP)])
            self.assertIs(signal.getsignal(signal.SIGHUP), handler)
        finally:
            signal.signal(signal.SIGHUP, old)

    def test_after_an_error_too(self):
        got = []
        old = signal.signal(signal.SIGTERM, lambda sig, frame: got.append(sig))
        try:
            with self.assertRaises(ValueError), held():
                signal.raise_signal(signal.SIGTERM)
                raise ValueError
            self.assertEqual(got, [signal.SIGTERM])
        finally:
            signal.signal(signal.SIGTERM, old)


if __name__ == "__main__":
    unittest.main()
