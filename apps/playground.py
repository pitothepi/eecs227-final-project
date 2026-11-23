"""Interactive playground: poke at the controllers on the simulated arm in your browser.

Examples (from the repo root, in WSL2)::

    uv run python apps/playground.py
    uv run python apps/playground.py --controller v7a.npz --port 8081

Then open the printed URL (http://localhost:8080 by default) in a browser on Windows. The arm
starts at rest and the simulation runs in real time from the start. In the side panel you pick
a controller (DLS presets or any exported policy in ``--policies-dir``) and either drag a single
target around ("Target" mode) or have the arm trace a circle or square whose centre and plane
you drag ("Trajectory" mode). "Add arm" adds up to three more arms, each with its own
controller, chasing the same goal, drawn on top of the first in a colour tint: a live side-by-side
comparison. Ctrl-C here stops it.

Read next: ``so101play/session.py`` (what runs each tick) and ``so101play/gui.py``.
"""

import argparse
import threading
import time
from pathlib import Path

from so101play.gui import PlaygroundGui
from so101play.session import Session, controller_choices, run_realtime


def parse_args() -> argparse.Namespace:
    """Command-line options."""
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--port", type=int, default=8080, help="web page port (0 = any free port)")
    p.add_argument("--host", default="0.0.0.0",
                   help="interface to listen on; 0.0.0.0 lets Windows reach WSL2 via localhost")
    p.add_argument("--policies-dir", type=Path, default=Path("policies"),
                   help="folder scanned for exported *.npz policies")
    p.add_argument("--controller", default="tuned",
                   help='initial controller: "naive", "tuned", or a policy file name, e.g. v7a.npz')

    return p.parse_args()


def main() -> None:
    args = parse_args()

    # Check the controller choice before starting anything, with a helpful message.
    choices = controller_choices(args.policies_dir)

    if args.controller not in choices:
        raise SystemExit(f"--controller {args.controller!r} is not one of {choices}")

    try:
        session = Session(args.policies_dir, controller=args.controller)
    except ValueError as error:
        raise SystemExit(str(error))

    gui =PlaygroundGui(session, host=args.host, port=args.port)
    print(f"playground running: open http://localhost:{gui.port} (Ctrl-C to stop)")

    # The sim ticks in a background thread; the main thread just waits for Ctrl-C.
    stop = threading.Event()
    sim_thread = threading.Thread(target=run_realtime, args=(session, stop, gui.draw), daemon=True)
    sim_thread.start()

    try:
        while sim_thread.is_alive():
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\nstopping")
    finally:
        stop.set()
        sim_thread.join(timeout=2.0)
        gui.stop()


if __name__ == "__main__":
    main()
