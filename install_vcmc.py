#!/usr/bin/env python3
"""Install the local VCMC launcher in the user's executable directory."""

from __future__ import annotations

import os
import shutil
import stat
import sys
from pathlib import Path


def main() -> int:
    source_directory = Path(__file__).resolve().parent
    installation_directory = Path.home() / ".local" / "share" / "vcmc"
    executable_directory = Path.home() / ".local" / "bin"
    launcher = executable_directory / "vcmc"

    installation_directory.parent.mkdir(parents=True, exist_ok=True)
    executable_directory.mkdir(parents=True, exist_ok=True)

    if installation_directory.exists():
        shutil.rmtree(installation_directory)
    shutil.copytree(source_directory, installation_directory)

    installed_launcher = installation_directory / "vcmc"
    launcher_lines = installed_launcher.read_text().splitlines(keepends=True)
    launcher_lines[0] = f"#!{sys.executable}\n"
    installed_launcher.write_text("".join(launcher_lines))
    installed_launcher.chmod(
        installed_launcher.stat().st_mode
        | stat.S_IXUSR
        | stat.S_IXGRP
        | stat.S_IXOTH
    )

    if launcher.exists() or launcher.is_symlink():
        launcher.unlink()
    launcher.symlink_to(installed_launcher)

    print(f"VCMC installed in: {installation_directory}")
    print(f"Command created at: {launcher}")
    if str(executable_directory) not in os.environ.get("PATH", "").split(os.pathsep):
        print(
            f"Add '{executable_directory}' to PATH before calling vcmc by name."
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
