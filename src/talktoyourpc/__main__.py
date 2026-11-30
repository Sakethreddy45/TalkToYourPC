"""Start TalkToYourPC: uv run talktoyourpc (or uv run -m talktoyourpc)."""

import asyncio

from talktoyourpc.console import run_console


def main():
    try:
        asyncio.run(run_console())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
