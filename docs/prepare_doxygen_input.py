# SPDX-License-Identifier: MIT
#
# Copyright (C) 2026 Christian Buchner

"""Mirror the public headers into a Doxygen-friendly staging tree."""

from pathlib import Path
import shutil


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    source = root / "include" / "cu_launch"
    target = root / "build" / "docs" / "doxygen-input" / "cu_launch"

    if target.exists():
        shutil.rmtree(target)
    target.mkdir(parents=True)

    for source_file in sorted(source.rglob("*")):
        if not source_file.is_file():
            continue
        relative = source_file.relative_to(source)
        destination = target / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_file, destination)


if __name__ == "__main__":
    main()
