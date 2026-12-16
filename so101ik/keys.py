"""Single key presses from the terminal, without waiting for Enter.

The pair evaluation (``apps/eval_pairs.py``) runs for an hour and must react to the space bar at
any moment. ``input()`` would stop the control loop, so ``KeyReader.poll`` asks "was a key
pressed since last time?" and returns at once. Windows and Linux do this differently; both are
in the standard library.

Read next: ``apps/eval_pairs.py``.
"""

import os
import sys
import time

#: How often wait() looks for a key, seconds. Only affects how quickly a menu reacts.
WAIT_STEP_S = 0.02

#: What Ctrl-C arrives as when Windows hands it over as a plain key.
CTRL_C = "\x03"


class KeyReader:
    """Reads key presses as they happen. Use as a context manager, so the terminal is restored.

    If the program isn't attached to a terminal (tests, output piped in), no key is ever pressed.
    """


    def __init__(self):
        self.interactive = sys.stdin is not None and sys.stdin.isatty()
        self._saved_mode = None


    def __enter__(self) -> "KeyReader":
        # Linux delivers input line by line; "cbreak" delivers each key at once (Ctrl-C still works).
        if self.interactive and os.name != "nt":
            import termios
            import tty

            self._saved_mode = termios.tcgetattr(sys.stdin)
            tty.setcbreak(sys.stdin)

        return self


    def __exit__(self, *exc_info) -> None:
        if self._saved_mode is not None:
            import termios

            termios.tcsetattr(sys.stdin, termios.TCSADRAIN, self._saved_mode)


    def poll(self) -> str | None:
        """The oldest unread key press, lower case, or None if there is none. Never waits.

        Raises:
            KeyboardInterrupt: If the key was Ctrl-C.
        """
        if not self.interactive:
            return None

        key = self._poll_windows() if os.name == "nt" else self._poll_posix()
        if key == CTRL_C:
            raise KeyboardInterrupt

        return key.lower() if key else None


    def wait(self, allowed: str) -> str:
        """Wait until one of the allowed keys is pressed (others are ignored).

        Args:
            allowed: The accepted keys, e.g. "rsq".

        Returns:
            The key pressed, lower case.
        """
        while True:
            key = self.poll()
            if key is not None and key in allowed:
                return key
            time.sleep(WAIT_STEP_S)


    @staticmethod
    def _poll_windows() -> str | None:
        import msvcrt

        return msvcrt.getwch() if msvcrt.kbhit() else None


    @staticmethod
    def _poll_posix() -> str | None:
        import select

        ready, _, _ = select.select([sys.stdin], [], [], 0)

        # os.read, not sys.stdin.read: the latter buffers, and select can't see its buffer.
        return os.read(sys.stdin.fileno(), 1).decode(errors="ignore") if ready else None
