"""Checks our servers make on every request, whoever is asking and whatever they say."""

import os
import re
from pathlib import Path

_APP_NAME = re.compile(r"^[\w][\w .+-]*$")
_SCRIPT_ENDINGS = (".bat", ".cmd", ".ps1", ".vbs", ".js", ".jse", ".wsf", ".msi", ".scr", ".hta")


def checked_app_name(name: str) -> str:
    name = name.strip()
    if not _APP_NAME.match(name) or name.lower().endswith(_SCRIPT_ENDINGS):
        raise ValueError(f"{name!r} is not an app name. Use a name such as notepad or winword.")
    return name


def allowed_folders() -> list[Path]:
    """Read from ALLOWED_FOLDERS, which the launcher passes to every server it starts."""
    raw = os.environ.get("ALLOWED_FOLDERS", "")
    return [Path(part).expanduser().resolve() for part in raw.split(os.pathsep) if part.strip()]


def checked_path(path: str) -> Path:
    resolved = Path(path).expanduser().resolve()
    for folder in allowed_folders():
        if resolved == folder or folder in resolved.parents:
            return resolved
    raise PermissionError(f"{path} is outside the folders TalkToYourPC may use.")
