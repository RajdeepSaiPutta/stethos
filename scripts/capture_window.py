#!/usr/bin/env python3
"""Capture the Stethos window from the X display.

The desktop app is a Tauri window on the local display, and a demo of
it is a picture of that window. ``import`` (ImageMagick) and ``xwd``
are not guaranteed to be installed, so the capture is done with
``python-xlib`` and Pillow, which the repository already needs.

    python scripts/capture_window.py out.png                 # the Stethos window
    python scripts/capture_window.py out.png --window "Open File"
    python scripts/capture_window.py out.png --root           # the whole screen
    python scripts/capture_window.py out.png --click 640,480  # click first

The click is sent through the XTEST extension, so it reaches the app
the way a real click does.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from PIL import Image
from Xlib import X, display
from Xlib.ext import xtest


def _find_window(root, wanted: str | None):
    """The window whose name matches, or the one called Stethos."""
    best = None

    def walk(window):
        nonlocal best
        try:
            name = window.get_wm_name()
        except Exception:
            name = None
        if name:
            if wanted is None:
                if name == "Stethos" and best is None:
                    best = window
            elif wanted.lower() in name.lower():
                best = window
        for child in window.query_tree().children:
            walk(child)

    walk(root)
    return best


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--display", default=":0")
    parser.add_argument("--window", default=None, help="substring of the window name")
    parser.add_argument("--root", action="store_true", help="capture the whole screen")
    parser.add_argument("--click", default=None, help="x,y to click before the capture")
    parser.add_argument("--type", default=None, help="text to type before the capture")
    parser.add_argument("--key", default=None, help="key name to press (Return, Escape, Tab)")
    parser.add_argument("--delay", type=float, default=1.5, help="seconds to wait")
    args = parser.parse_args()

    screen = display.Display(args.display)
    root = screen.screen().root

    if args.click or args.type or args.key:
        target = _find_window(root, args.window)
        if target is None:
            print("no window matched", file=__import__("sys").stderr)
            return 1
        target.set_input_focus(X.RevertToParent, X.CurrentTime)
        if args.click:
            x, y = (float(part) for part in args.click.split(","))
            xtest.fake_input(screen, X.MotionNotify, x=int(x), y=int(y))
            screen.sync()
            time.sleep(0.4)
            xtest.fake_input(screen, X.ButtonPress, 1)
            xtest.fake_input(screen, X.ButtonRelease, 1)
            screen.sync()
        if args.type:
            for character in args.type:
                keysym = screen.keysym_to_keycode(character)
                if keysym == 0:
                    continue
                xtest.fake_input(screen, X.KeyPress, keysym)
                xtest.fake_input(screen, X.KeyRelease, keysym)
                screen.sync()
                time.sleep(0.01)
        if args.key:
            keysym = screen.string_to_keysym(args.key)
            xtest.fake_input(screen, X.KeyPress, keysym)
            xtest.fake_input(screen, X.KeyRelease, keysym)
            screen.sync()
        time.sleep(args.delay)

    if args.root:
        geometry = root.get_geometry()
        raw = root.get_image(0, 0, geometry.width, geometry.height, X.ZPixmap, 0xFFFFFFFF)
        image = Image.frombytes("RGB", (geometry.width, geometry.height), raw.data, "raw", "BGRX")
    else:
        window = _find_window(root, args.window)
        if window is None:
            print("no window matched", file=__import__("sys").stderr)
            return 1
        geometry = window.get_geometry()
        raw = window.get_image(
            0, 0, geometry.width, geometry.height, X.ZPixmap, 0xFFFFFFFF
        )
        image = Image.frombytes("RGB", (geometry.width, geometry.height), raw.data, "raw", "BGRX")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    image.save(args.output)
    print(f"{args.output} {image.size[0]}x{image.size[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
