#!/usr/bin/env python3
"""
make_exercises.py - build the exercise files from the answer files.

Author: Cameron Renteria

Purpose
-------
Each file in answers/ holds finished functions whose bodies sit between the marker
lines "# >>> solution" and "# <<< solution". This script copies every answer file to
exercises/ with each marked body replaced by a line that raises NotImplementedError,
keeping the docstrings and hints.

Why this exists
---------------
One source for both versions: an exercise can never ask for something its answer does
not do, and a change to a function's description reaches both files.

Inputs
------
answers/ex*.py next to this script.
--check   do not write; exit with status 1 if any exercise file differs from what
          would be generated (used by the test suite)

Outputs
-------
exercises/ex*.py (written only when missing or different).

Side effects / non-obvious behaviour
------------------------------------
Regenerating replaces an exercise file, including anything typed into it: work on a
copy, or commit your solutions elsewhere, before running this.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
START, END = "# >>> solution", "# <<< solution"
TODO = 'raise NotImplementedError("write this function, then run this file again")'


def strip_solutions(text: str) -> str:
    """Replace every marked solution block by a single raise statement at the same indent."""
    out, inside = [], False
    for line in text.splitlines():
        marker = line.strip()
        if marker == START:
            inside = True
            out.append(line[: len(line) - len(line.lstrip())] + TODO)
        elif marker == END:
            inside = False
        elif not inside:
            out.append(line)
    if inside:
        raise ValueError("a solution block is not closed")
    return "\n".join(out) + "\n"


def main() -> int:
    # --- 1. Parse the command line ----------------------------------------------------
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()

    # --- 2. Generate (or compare) every exercise file -------------------------------------
    stale = []
    (HERE / "exercises").mkdir(exist_ok=True)
    for answer in sorted((HERE / "answers").glob("ex*.py")):
        wanted = strip_solutions(answer.read_text())
        target = HERE / "exercises" / answer.name
        current = target.read_text() if target.exists() else None
        if current != wanted:
            stale.append(answer.name)
            if not args.check:
                target.write_text(wanted)
                print(f"wrote exercises/{answer.name}")
    if args.check and stale:
        print("out of date:", ", ".join(stale))
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
