"""Using the app from another device (phase 6): the laptop, or a rater's phone for the
blind A/B study.

By default the app listens on this computer only (127.0.0.1) and needs no login. With
`scanlate ui --lan` it listens on the local network, and then it needs a login: Gradio's
own login page, checked against `~/.scanlation/ui_logins.json`. The file keeps a salted
scrypt hash of each password, never the password. It is never shared through Gradio's
public links (`share=True`): the raws are private.

    scanlate ui --add-login syafiq     # asks for the password twice
    scanlate ui --lan                  # then open http://<this PC's address>:7860
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import socket
from collections.abc import Callable
from pathlib import Path

LOGINS_PATH = Path.home() / ".scanlation" / "ui_logins.json"
LOCAL = "127.0.0.1"
LAN = "0.0.0.0"  # noqa: S104 - the --lan choice: every interface, behind the login
MIN_PASSWORD = 8
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


class AccessError(Exception):
    """The app cannot listen on the network as asked (no login set up)."""


def _hash(password: str, salt: bytes) -> bytes:
    return hashlib.scrypt(password.encode("utf-8"), salt=salt, dklen=32, **_SCRYPT)


def load_logins(path: Path | None = None) -> dict[str, dict[str, str]]:
    try:
        data = json.loads((path or LOGINS_PATH).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    users = data.get("users") if isinstance(data, dict) else None
    return {
        name: entry
        for name, entry in (users or {}).items()
        if isinstance(entry, dict) and "salt" in entry and "hash" in entry
    }


def add_login(user: str, password: str, path: Path | None = None) -> Path:
    """Add a login, or change its password."""
    user = user.strip()
    if not user:
        raise ValueError("Give a user name.")
    if len(password) < MIN_PASSWORD:
        raise ValueError(f"Use a password of at least {MIN_PASSWORD} characters.")
    target = path or LOGINS_PATH
    users = load_logins(target)
    salt = os.urandom(16)
    users[user] = {
        "salt": base64.b64encode(salt).decode("ascii"),
        "hash": base64.b64encode(_hash(password, salt)).decode("ascii"),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps({"users": users}, indent=2), encoding="utf-8")
    return target


def remove_login(user: str, path: Path | None = None) -> bool:
    target = path or LOGINS_PATH
    users = load_logins(target)
    if users.pop(user.strip(), None) is None:
        return False
    target.write_text(json.dumps({"users": users}, indent=2), encoding="utf-8")
    return True


def check_login(user: str, password: str, path: Path | None = None) -> bool:
    entry = load_logins(path).get(user)
    if entry is None:
        _hash(password, b"0" * 16)  # take as long for an unknown user
        return False
    try:
        salt = base64.b64decode(entry["salt"])
        expected = base64.b64decode(entry["hash"])
    except ValueError:
        return False
    return hmac.compare_digest(_hash(password, salt), expected)


def launch_options(lan: bool, port: int | None = None, path: Path | None = None) -> dict:
    """The keyword arguments for Blocks.launch: this computer only, or the local network
    behind the login. Never share=True."""
    options: dict = {"server_name": LAN if lan else LOCAL, "share": False}
    if port:
        options["server_port"] = port
    if lan:
        if not load_logins(path):
            raise AccessError(
                "The app needs a login before it listens on the network. Add one with "
                "`scanlate ui --add-login NAME`, then start it again with --lan."
            )
        checker: Callable[[str, str], bool] = lambda user, password: check_login(  # noqa: E731
            user, password, path
        )
        options["auth"] = checker
        options["auth_message"] = "Scanlation pipeline. The pages here are private."
    return options


def local_addresses() -> list[str]:
    """This computer's addresses on the local network, to type on the laptop."""
    found: set[str] = set()
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            address = str(info[4][0])
            if not address.startswith("127."):
                found.add(address)
    except OSError:
        pass
    return sorted(found)
