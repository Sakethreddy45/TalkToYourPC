import os
import re
import sys
from pathlib import Path

import yaml
from mcp.client.stdio import get_default_environment
from pydantic import BaseModel

from talktoyourpc.config import get_settings

_ENV_VAR = re.compile(r"\$\{(\w+)(?::-([^}]*))?\}")

# Network settings a server needs to download packages or reach the web from behind a proxy.
_NETWORK_VARS = ("HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE")


class ServerSpec(BaseModel):
    command: str
    args: list[str] = []
    env: dict[str, str] = {}
    include: list[str] | None = None
    on_demand: bool = False

    def connection(self, allowed_folders: list[Path]) -> dict:
        """The stdio connection langchain-mcp-adapters needs to start this server."""
        folders = [str(folder) for folder in allowed_folders]
        args = []
        for arg in self.args:
            args += folders if arg == "{allowed_folders}" else [_fill(arg)]
        # A server started with its own env sees nothing else, so it also gets PATH and the
        # other basics, plus the allowed folders our own servers check every path against.
        env = {
            **get_default_environment(),
            **{name: os.environ[name] for name in _NETWORK_VARS if name in os.environ},
            "ALLOWED_FOLDERS": os.pathsep.join(folders),
            **{key: _fill(value) for key, value in self.env.items()},
        }
        return {"transport": "stdio", "command": _fill(self.command), "args": args, "env": env}


class ServerCatalog(BaseModel):
    servers: dict[str, ServerSpec]
    agents: dict[str, list[str]]

    @classmethod
    def load(cls, path: Path | None = None) -> "ServerCatalog":
        path = path or get_settings().mcp_servers_file
        catalog = cls.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
        for agent, names in catalog.agents.items():
            unknown = set(names) - set(catalog.servers)
            if unknown:
                raise ValueError(f"{agent} uses servers that are not defined: {sorted(unknown)}")
        return catalog


def _fill(text: str) -> str:
    text = text.replace("{python}", sys.executable)
    return _ENV_VAR.sub(lambda match: os.getenv(match[1]) or match[2] or "", text)
