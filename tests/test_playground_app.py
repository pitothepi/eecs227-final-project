"""The playground launcher (apps/playground.py): flags, shutdown order, and a real start-to-Ctrl-C
run in the sim with no gamepad and no arm (the "no regressions" check)."""

import importlib.util
import os
import re
import signal
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path

import pytest

REPO = Path(__file__).parent.parent
APP = REPO / "apps" / "playground.py"

#: How long the app may take to start serving, s (loading the STL meshes, opening the port).
START_TIMEOUT_S = 60.0


def load_playground_app():
    """Import apps/playground.py as a module (apps/ isn't a package)."""
    spec = importlib.util.spec_from_file_location("playground_app", APP)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    return module


class Recorder:
    """Fake thread, GUI and arm that write what is done to them, in order, to one shared log."""


    def __init__(self, stop: threading.Event):
        self.stop = stop
        self.log: list = []
        self.alive = True


    def is_alive(self) -> bool:
        return self.alive


    def join(self, timeout=None) -> None:
        self.log.append(("join", timeout, self.stop.is_set()))
        self.alive = False


    def close(self) -> None:
        self.log.append("arm.close")


class RecordingGui:
    """Fake GUI whose stop() goes into a Recorder's log."""


    def __init__(self, recorder: Recorder):
        self.recorder = recorder


    def stop(self) -> None:
        self.recorder.log.append("gui.stop")


def test_shutdown_stops_the_session_thread_before_closing_the_arm():
    """shutdown: stop set, thread joined (no timeout for a real arm), GUI stopped, then the arm closed, in that order."""
    app = load_playground_app()
    stop = threading.Event()
    recorder = Recorder(stop)

    app.shutdown(stop, recorder, RecordingGui(recorder), arm=recorder)

    assert recorder.log == [("join", None, True), "gui.stop", "arm.close"]


def test_shutdown_in_the_sim_waits_briefly_and_closes_no_arm():
    """In the sim (no real arm) shutdown joins with the usual 2 s timeout and closes nothing else."""
    app = load_playground_app()
    stop = threading.Event()
    recorder = Recorder(stop)

    app.shutdown(stop, recorder, RecordingGui(recorder), arm=None)

    assert recorder.log == [("join", 2.0, True), "gui.stop"]


def test_real_arm_needs_a_serial_port():
    """--arm real without --serial is a usage error (exit code 2), before anything is opened."""
    result = subprocess.run([sys.executable, str(APP), "--arm", "real"], cwd=REPO,
                            capture_output=True, text=True, timeout=60)

    assert result.returncode == 2
    assert "--serial" in result.stderr


def parsed(monkeypatch, *argv: str):
    """The playground's parsed command line for these arguments."""
    monkeypatch.setattr(sys, "argv", ["playground.py", *argv])

    return load_playground_app().parse_args()


def test_sim_uses_the_fitted_servo_by_default(monkeypatch):
    """With no servo options, the simulated arms get the fit to the real arm."""
    from so101ik.actuator import FITTED_ACTUATOR

    app = load_playground_app()

    assert app.sim_actuator(parsed(monkeypatch)) == FITTED_ACTUATOR


def test_servo_options_adjust_the_fit(monkeypatch):
    """--kp/--kv/--friction/--delay-ms replace those fields of the fit; the rest stay."""
    from so101ik.actuator import FITTED_ACTUATOR

    app = load_playground_app()
    actuator = app.sim_actuator(parsed(monkeypatch, "--kp", "20", "--delay-ms", "50"))

    assert actuator.kp == 20 and actuator.delay_s == pytest.approx(0.05)
    assert actuator.kv == FITTED_ACTUATOR.kv and actuator.friction == FITTED_ACTUATOR.friction


def test_ideal_sim_gives_the_vendored_servo_and_refuses_adjustments(monkeypatch):
    """--ideal-sim means the vendored servo; combining it with --kp etc. is a usage error."""
    from so101ik.actuator import IDEAL_ACTUATOR

    app = load_playground_app()

    assert app.sim_actuator(parsed(monkeypatch, "--ideal-sim")) == IDEAL_ACTUATOR
    with pytest.raises(SystemExit):
        parsed(monkeypatch, "--ideal-sim", "--kp", "20")


def read_lines(stream, lines: list[str]) -> None:
    """Append every line of a text stream to a list (run in a thread)."""
    for line in stream:
        lines.append(line)


def test_playground_starts_and_stops_with_no_pad_and_no_arm():
    """`apps/playground.py --port 0` in the sim serves the page, prints no traceback, and exits 0 on Ctrl-C."""
    env = {**os.environ, "PYTHONUNBUFFERED": "1"}

    # Windows can't send Ctrl-C to one process, only Ctrl-Break to a process group of its own
    # (the app treats Ctrl-Break like Ctrl-C there).
    on_windows = sys.platform == "win32"
    flags = subprocess.CREATE_NEW_PROCESS_GROUP if on_windows else 0
    interrupt = signal.CTRL_BREAK_EVENT if on_windows else signal.SIGINT

    process = subprocess.Popen([sys.executable, str(APP), "--port", "0"], cwd=REPO, env=env,
                               stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                               creationflags=flags)
    out, err = [], []
    threading.Thread(target=read_lines, args=(process.stdout, out), daemon=True).start()
    threading.Thread(target=read_lines, args=(process.stderr, err), daemon=True).start()

    try:
        # Wait for the URL line, then fetch the page.
        deadline = time.monotonic() + START_TIMEOUT_S
        while not any("playground running" in line for line in out):
            assert process.poll() is None, "".join(out + err)
            assert time.monotonic() < deadline, "".join(out + err)
            time.sleep(0.1)

        url_line = next(line for line in out if "playground running" in line)
        port = re.search(r"localhost:(\d+)", url_line).group(1)
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=10) as response:
            assert response.status == 200

        time.sleep(1.0)  # let the sim tick for a while
        process.send_signal(interrupt)
        assert process.wait(timeout=20) == 0
    finally:
        if process.poll() is None:
            process.kill()

    time.sleep(0.2)  # let the reader threads drain
    everything = "".join(out + err)
    assert "Traceback" not in everything
    assert "pygame" not in everything  # no pygame banner, no SDL/audio noise


class SlowThread(Recorder):
    """A session thread that is still mid-tick when shutdown starts: the first join is cut short
    by a second Ctrl-C, the next one finds it finished."""


    def __init__(self, stop: threading.Event):
        super().__init__(stop)
        self.alive = True
        self.joins = 0


    def is_alive(self) -> bool:
        return self.alive


    def join(self, timeout=None) -> None:
        self.joins += 1

        if self.joins == 1:
            raise KeyboardInterrupt  # the user pressed Ctrl-C again

        self.alive = False
        self.log.append("thread finished")


def test_a_second_ctrl_c_still_waits_for_the_thread_before_parking(capsys):
    """Ctrl-C again while shutdown waits for the session thread: it keeps waiting, then parks."""
    app = load_playground_app()
    stop = threading.Event()
    thread = SlowThread(stop)

    app.shutdown(stop, thread, RecordingGui(thread), arm=thread)

    assert thread.log == ["thread finished", "gui.stop", "arm.close"]
    assert "still stopping" in capsys.readouterr().out
