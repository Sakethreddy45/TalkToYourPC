import os
import time

import pyperclip
from mcp.server.fastmcp import FastMCP
from pywinauto import Desktop, keyboard

from talktoyourpc.servers.guards import checked_app_name

MAX_ELEMENTS = int(os.environ.get("WINDOWS_MCP_MAX_ELEMENTS", "300"))
MAX_TEXT = int(os.environ.get("WINDOWS_MCP_MAX_TEXT", "5000"))
LAUNCH_WAIT_SECONDS = float(os.environ.get("WINDOWS_MCP_LAUNCH_WAIT", "10"))
# How long the app gets to read the clipboard before your own clipboard text is put back.
PASTE_WAIT_SECONDS = float(os.environ.get("WINDOWS_MCP_PASTE_WAIT", "0.3"))

mcp = FastMCP("windows")
_desktop = Desktop(backend="uia")
# The references from the latest ui_tree of each window: {window handle: {"e7": element}}.
_refs: dict[int, dict[str, object]] = {}

# Characters pywinauto reads as key codes, and what to send so they are pressed as themselves.
_SPECIAL = {c: "{" + c + "}" for c in "+^%~(){}[]"}
_MODIFIERS = {"ctrl": "^", "control": "^", "shift": "+", "alt": "%"}
_NAMED_KEYS = {
    "enter": "{ENTER}", "tab": "{TAB}", "esc": "{ESC}", "escape": "{ESC}", "space": " ",
    "backspace": "{BACKSPACE}", "delete": "{DELETE}", "home": "{HOME}", "end": "{END}",
    "up": "{UP}", "down": "{DOWN}", "left": "{LEFT}", "right": "{RIGHT}",
    "pageup": "{PGUP}", "pagedown": "{PGDN}",
    **{f"f{n}": "{F" + str(n) + "}" for n in range(1, 13)},
}  # fmt: skip


def _window(handle: int):
    window = _desktop.window(handle=handle)
    if not window.exists(timeout=1):
        raise ValueError(f"There is no window {handle}. Call list_windows.")
    return window.wrapper_object()


def _element(window: int, ref: str):
    element = _refs.get(window, {}).get(ref)
    if element is None:
        raise ValueError(f"{ref} is not in the latest ui_tree of window {window}. Take a new one.")
    return element


def _text_of(element) -> str:
    readers = (
        lambda: element.iface_text.DocumentRange.GetText(-1),  # documents: Notepad, Word
        lambda: element.get_value(),  # edit boxes
        lambda: element.iface_value.CurrentValue,
    )
    for read in readers:
        try:
            value = read()
            if value:
                return str(value)
        except Exception:
            pass
    return element.window_text()


@mcp.tool()
def list_windows() -> str:
    """Every visible window with a title: its handle, its class and its title."""
    lines = [
        f"{window.handle} | {window.element_info.class_name} | {window.window_text()}"
        for window in _desktop.windows(visible_only=True)
        if window.window_text()
    ]
    return "\n".join(lines) or "No windows are open."


@mcp.tool()
def launch_app(name: str) -> str:
    """Open an app by name, such as notepad, winword or code, and return its new window."""
    name = checked_app_name(name)
    before = {window.handle for window in _desktop.windows()}
    os.startfile(name)
    deadline = time.monotonic() + LAUNCH_WAIT_SECONDS
    while time.monotonic() < deadline:
        new = [
            window
            for window in _desktop.windows(visible_only=True)
            if window.handle not in before and window.window_text()
        ]
        if new:
            return f"{new[0].handle} | {new[0].window_text()}"
        time.sleep(0.25)
    return f"Started {name}, but no new window appeared yet. Call list_windows."


@mcp.tool()
def focus_window(window: int) -> str:
    """Bring a window to the front, restoring it if it is minimised."""
    target = _window(window)
    if target.is_minimized():
        target.restore()
    target.set_focus()
    return f"Focused {target.window_text()}"


@mcp.tool()
def ui_tree(window: int, max_depth: int = 8) -> str:
    """The window's controls as a tree. Use the [eN] references with click and type_text."""
    root = _window(window)
    refs: dict[str, object] = {}
    lines: list[str] = []

    def walk(element, depth):
        if len(refs) >= MAX_ELEMENTS:
            return
        info = element.element_info
        ref = f"e{len(refs) + 1}"
        refs[ref] = element
        name = (info.name or "").strip().replace("\n", " ")[:80]
        lines.append(f"{'  ' * depth}[{ref}] {info.control_type}" + (f' "{name}"' if name else ""))
        if depth < max_depth:
            for child in element.children():
                walk(child, depth + 1)

    walk(root, 0)
    _refs[window] = refs
    if len(refs) >= MAX_ELEMENTS:
        lines.append(f"(cut off at {MAX_ELEMENTS} controls)")
    return "\n".join(lines)


@mcp.tool()
def click(window: int, ref: str, label: str) -> str:
    """Click a control from the latest ui_tree. label is its name as the tree shows it,
    such as "Save" or "File", so you can see what is being clicked."""
    element = _element(window, ref)
    try:
        element.invoke()
    except Exception:
        element.click_input()
    return f"Clicked {label} ({ref})"


@mcp.tool()
def type_text(window: int, text: str, ref: str = "") -> str:
    """Put text into the focused control, or into the control ref from the latest ui_tree."""
    target = _element(window, ref) if ref else _window(window)
    target.set_focus()
    saved = _clipboard_text()
    try:
        pyperclip.copy(text)
        keyboard.send_keys("^v")
        time.sleep(PASTE_WAIT_SECONDS)
    finally:
        pyperclip.copy(saved)
    return f"Typed {len(text)} characters"


def _clipboard_text() -> str:
    try:
        return pyperclip.paste()
    except pyperclip.PyperclipException:
        return ""


@mcp.tool()
def hotkey(window: int, keys: str) -> str:
    """Press a shortcut in a window, such as ctrl+s, ctrl+shift+n, alt+f4 or enter."""
    *modifiers, key = [part.strip().lower() for part in keys.split("+")]
    unknown = [m for m in modifiers if m not in _MODIFIERS]
    if unknown or not key:
        raise ValueError(f"{keys!r} is not a shortcut I know. Use the form ctrl+s.")
    pressed = "".join(_MODIFIERS[m] for m in modifiers) + _NAMED_KEYS.get(
        key, _SPECIAL.get(key, key)
    )
    _window(window).set_focus()
    keyboard.send_keys(pressed)
    return f"Pressed {keys}"


@mcp.tool()
def read_text(window: int, ref: str = "") -> str:
    """The text of a control from the latest ui_tree, or of the whole window."""
    target = _element(window, ref) if ref else _window(window)
    text = _text_of(target)
    return text if len(text) <= MAX_TEXT else text[:MAX_TEXT] + f"... ({len(text)} characters)"


@mcp.tool()
def close_window(window: int) -> str:
    """Close a window. An app with unsaved work will ask first."""
    target = _window(window)
    title = target.window_text()
    target.close()
    return f"Closed {title}"


if __name__ == "__main__":
    mcp.run()
