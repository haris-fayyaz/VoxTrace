"""Print the runtime dependencies from ``pyproject.toml`` as a ``requirements.txt``.

The Docker build installs dependencies from this list before any application code is
copied. The list changes only when the dependencies change, so Docker can reuse the slow
install step again and again while the code changes.

Usage::

    python scripts/export_requirements.py pyproject.toml --extra serve --exclude dvc torch
"""

import argparse
import re
import tomllib
from pathlib import Path

NAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*")


def normalise(name: str) -> str:
    """Compare package names the way pip does: lower case, with ``-`` for ``_`` and ``.``."""
    return re.sub(r"[-_.]+", "-", name).lower()


def requirement_name(requirement: str) -> str:
    """Return the package name of a requirement such as ``psycopg[binary]>=3.1``."""
    match = NAME_PATTERN.match(requirement.strip())
    if match is None:
        raise ValueError(f"Cannot read the package name of {requirement!r}")
    return normalise(match.group(0))


def export_requirements(pyproject: Path, extras: list[str], excluded: list[str]) -> list[str]:
    """Core dependencies plus the chosen extras, without the excluded packages."""
    project = tomllib.loads(pyproject.read_text(encoding="utf-8"))["project"]
    requirements: list[str] = list(project["dependencies"])
    for extra in extras:
        requirements += project["optional-dependencies"][extra]
    skipped = {normalise(name) for name in excluded}
    unique = dict.fromkeys(r for r in requirements if requirement_name(r) not in skipped)
    return sorted(unique)


def main() -> None:
    """Print the requirements, one per line."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("pyproject", type=Path)
    parser.add_argument("--extra", action="append", default=[], help="optional dependency group")
    parser.add_argument("--exclude", nargs="*", default=[], help="packages to leave out")
    arguments = parser.parse_args()
    print("\n".join(export_requirements(arguments.pyproject, arguments.extra, arguments.exclude)))


if __name__ == "__main__":
    main()
