"""The robot's address, in the main program's `settings.json`.

Slice picking and the main program drive the same OT-2, so the address is
one, written where the main program keeps it (`config.app_settings`):
changed in either, both use it. Only `robot_host` and `robot_port` are
written; the rest of the file is kept as it was read. No Qt here.
"""

from __future__ import annotations

from ..config import app_settings

__all__ = ["DEFAULT_PORT", "parse", "save", "shown"]

DEFAULT_PORT = 31950


def parse(text: str) -> tuple[str, int]:
    """(host, port) from what was typed: "169.254.10.20", or with a port
    "169.254.10.20:31950". Raises ValueError with a sentence."""
    from opentrons_api.ot2_api import parse_address
    text = text.strip()
    if not text:
        raise ValueError("Type the robot's address.")
    try:
        return parse_address(text, DEFAULT_PORT)
    except ValueError:
        raise ValueError(f"{text} is not a robot address.") from None


def shown(host: str | None, port: int) -> str:
    """The address as the field shows it: the port only when not the
    robot's own."""
    if not host:
        return ""
    return host if port == DEFAULT_PORT else f"{host}:{port}"


def save(host: str, port: int) -> None:
    """Write the address into `settings.json`, keeping everything else."""
    settings, _problem = app_settings.load_settings()
    app_settings.save_settings(settings.model_copy(
        update={"robot_host": host, "robot_port": int(port)}))
