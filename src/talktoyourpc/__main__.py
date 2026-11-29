"""Entry point, run with: uv run -m talktoyourpc
For now it only confirms the project is wired up. Later steps replace this with the real loop.
"""

import sys

from talktoyourpc import __version__


def main():
    print(f"TalkToYourPC {__version__} on Python {sys.version.split()[0]}")


if __name__ == "__main__":
    main()
