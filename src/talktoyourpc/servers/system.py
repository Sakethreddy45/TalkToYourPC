import ctypes
import os
import webbrowser
from ctypes import POINTER, cast
from typing import Literal

from comtypes import CLSCTX_ALL
from mcp.server.fastmcp import FastMCP
from pycaw.pycaw import AudioUtilities, IAudioEndpointVolume

from talktoyourpc.servers.guards import checked_app_name

mcp = FastMCP("system")

_MEDIA_KEYS = {"play_pause": 0xB3, "next": 0xB0, "previous": 0xB1, "stop": 0xB2}
_KEY_UP = 0x0002


def _speakers():
    speakers = AudioUtilities.GetSpeakers()
    endpoint = getattr(speakers, "EndpointVolume", None)
    if endpoint is None:
        interface = speakers.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
        endpoint = cast(interface, POINTER(IAudioEndpointVolume))
    return endpoint


@mcp.tool()
def get_volume() -> str:
    """The current volume, from 0 to 100, and whether sound is muted."""
    speakers = _speakers()
    percent = round(speakers.GetMasterVolumeLevelScalar() * 100)
    return f"Volume {percent}%" + (", muted" if speakers.GetMute() else "")


@mcp.tool()
def set_volume(percent: int) -> str:
    """Set the volume from 0 to 100."""
    percent = max(0, min(100, percent))
    _speakers().SetMasterVolumeLevelScalar(percent / 100, None)
    return f"Volume {percent}%"


@mcp.tool()
def mute(on: bool) -> str:
    """Mute (on=true) or unmute the sound."""
    _speakers().SetMute(1 if on else 0, None)
    return "Muted" if on else "Unmuted"


@mcp.tool()
def media(action: Literal["play_pause", "next", "previous", "stop"]) -> str:
    """Press a media key: play_pause, next, previous or stop. Works with most players."""
    key = _MEDIA_KEYS[action]
    ctypes.windll.user32.keybd_event(key, 0, 0, 0)
    ctypes.windll.user32.keybd_event(key, 0, _KEY_UP, 0)
    return f"Pressed {action}"


@mcp.tool()
def open_app(name: str) -> str:
    """Open an app by name, such as notepad, winword, excel, spotify or code."""
    name = checked_app_name(name)
    os.startfile(name)
    return f"Opened {name}"


@mcp.tool()
def open_url(url: str) -> str:
    """Open a website in your default browser. Only http and https addresses."""
    if not url.startswith(("https://", "http://")):
        raise ValueError("Only http and https addresses can be opened.")
    webbrowser.open(url)
    return f"Opened {url}"


@mcp.tool()
def lock_screen() -> str:
    """Lock the PC, as Windows+L does."""
    ctypes.windll.user32.LockWorkStation()
    return "Locked"


if __name__ == "__main__":
    mcp.run()
