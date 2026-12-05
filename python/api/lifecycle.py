"""The sidecar does not outlive the shell that started it.

A sidecar that runs on its own is a sidecar that nobody asked for.  It
holds the port, it holds the memory of the accelerator, and the next
start of the app finds the port busy and the memory already taken.
The window of the app may be closed by the window manager, the shell
may be killed by a supervisor, and the machine may be shut down; none
of those paths run the cleanup code of the app.

Two mechanisms cover that:

* on Linux the kernel is asked to send ``SIGTERM`` to the sidecar when
  its parent dies (``PR_SET_PDEATHSIG``).  This is the strong one: it
  happens at the moment the parent dies, whatever the reason.
* everywhere else a thread watches the parent process.  When the
  parent is gone the sidecar leaves.

The watchdog is **off by default** and is switched on by the launcher
that can keep the sidecar as its child.  A sidecar that was started on
purpose, detached from its parent, has to stay up: that is what the
launcher says when it sets ``STETHOS_WATCH_PARENT``.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from typing import Optional

__all__ = [
    "WATCH_ENV",
    "watch_requested",
    "install_parent_death_signal",
    "start_parent_watchdog",
]


#: The environment variable that asks for the watchdog.
WATCH_ENV = "STETHOS_WATCH_PARENT"

#: How often the thread looks at the parent, in seconds.
_POLL_SECONDS = 2.0


def watch_requested() -> bool:
    """Whether the launcher asked for the watchdog."""
    return os.environ.get(WATCH_ENV, "").strip().lower() in ("1", "true", "yes", "on")


def install_parent_death_signal() -> bool:
    """Ask the kernel to end this process when its parent dies.

    Returns True when the request was made.  It is a Linux facility
    and it needs no library beyond the C one that is already there.
    """
    if not sys.platform.startswith("linux"):
        return False
    try:
        import ctypes

        libc = ctypes.CDLL("libc.so.6", use_errno=True)
        # PR_SET_PDEATHSIG is 1.
        return libc.prctl(1, signal.SIGTERM, 0, 0, 0) == 0
    except Exception:  # noqa: BLE001 - the watchdog is the fallback
        return False


def start_parent_watchdog(parent_pid: Optional[int] = None) -> bool:
    """Leave when the parent process is gone.

    Returns True when the thread was started.
    """
    original = parent_pid if parent_pid is not None else os.getppid()

    def watch() -> None:
        while True:
            time.sleep(_POLL_SECONDS)
            current = os.getppid()
            if current == original:
                continue
            # The parent died and this process was given to another
            # one.  The sidecar has no owner any more.
            sys.stderr.write(
                "stethos sidecar: the app that started it is gone, leaving\n"
            )
            sys.stderr.flush()
            os._exit(0)

    thread = threading.Thread(target=watch, name="stethos-parent-watch", daemon=True)
    thread.start()
    return True
