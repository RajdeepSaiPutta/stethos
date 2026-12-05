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
from Xlib import XK
from Xlib.ext import xtest


def _keymap(screen) -> dict[int, int]:
    """The keysym to keycode table of the server.

    python-xlib keeps that table in a cache that is only filled when a
    MappingNotify event arrives, and a headless server does not send
    one. Without the table every keycode comes back as 0 and the typing
    silently types nothing, so the table is read from the server here.
    """
    first = screen.display.info.min_keycode
    last = screen.display.info.max_keycode
    mapping = screen.get_keyboard_mapping(first, last - first + 1)
    table: dict[int, int] = {}
    for index, symbols in enumerate(mapping):
        for symbol in symbols:
            if symbol and symbol not in table:
                table[symbol] = index + first
    return table


def _keycode_for(screen, table: dict[int, int], character: str) -> int:
    """The keycode of a character, and whether it needs the shift key."""
    symbol = XK.string_to_keysym(character)
    if not symbol:
        symbol = ord(character)
    code = table.get(symbol)
    if code:
        return code
    # The character is not on the unshifted level: try the shifted level.
    first = screen.display.info.min_keycode
    last = screen.display.info.max_keycode
    mapping = screen.get_keyboard_mapping(first, last - first + 1)
    for index, symbols in enumerate(mapping):
        if len(symbols) > 1 and symbols[1] == symbol:
            return index + first
    return 0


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
    parser.add_argument(
        "--fill",
        action="append",
        default=[],
        metavar="X,Y=TEXT",
        help="click a field, clear it and type into it; may be repeated",
    )
    parser.add_argument("--delay", type=float, default=1.5, help="seconds to wait")
    args = parser.parse_args()

    screen = display.Display(args.display)
    root = screen.screen().root
    table = _keymap(screen)
    shift = table.get(XK.string_to_keysym("Shift_L"), 50)
    control = table.get(XK.string_to_keysym("Control_L"), 37)

    def press(code: int, with_shift: bool = False) -> None:
        if with_shift:
            xtest.fake_input(screen, X.KeyPress, shift)
        xtest.fake_input(screen, X.KeyPress, code)
        screen.sync()
        time.sleep(0.03)
        xtest.fake_input(screen, X.KeyRelease, code)
        if with_shift:
            xtest.fake_input(screen, X.KeyRelease, shift)
        screen.sync()

    def type_text(text: str) -> None:
        for character in text:
            code = _keycode_for(screen, table, character)
            if code == 0:
                continue
            press(code, with_shift=character.isupper())
            time.sleep(0.04)

    def click_at(x: float, y: float) -> None:
        xtest.fake_input(screen, X.MotionNotify, x=int(x), y=int(y))
        screen.sync()
        time.sleep(0.4)
        xtest.fake_input(screen, X.ButtonPress, 1)
        xtest.fake_input(screen, X.ButtonRelease, 1)
        screen.sync()
        time.sleep(0.3)

    if args.click or args.type or args.key or args.fill:
        target = _find_window(root, args.window)
        if target is None:
            print("no window matched", file=__import__("sys").stderr)
            return 1
        target.set_input_focus(X.RevertToParent, X.CurrentTime)
        if args.click:
            x, y = (float(part) for part in args.click.split(","))
            click_at(x, y)
        for item in args.fill:
            position, _, text = item.partition("=")
            x, y = (float(part) for part in position.split(","))
            click_at(x, y)
            # select the whole content of the field, then replace it
            xtest.fake_input(screen, X.KeyPress, control)
            press(table.get(XK.string_to_keysym("a"), 38))
            xtest.fake_input(screen, X.KeyRelease, control)
            screen.sync()
            time.sleep(0.15)
            type_text(text)
        if args.type:
            type_text(args.type)
        if args.key:
            symbol = XK.string_to_keysym(args.key)
            code = table.get(symbol, 0)
            if code:
                press(code)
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
