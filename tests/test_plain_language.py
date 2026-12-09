"""
Test that the code and the documents explain themselves in plain words.

Author: Cameron Renteria

Purpose
-------
Fail when a comment, a docstring or a document uses an acronym that the same file never
spells out. The package is written to be learned from: a reader should never have to
leave a file to find out what a run of capital letters means.

Why this exists
---------------
"Spell it out" holds only while something checks it. This test is that check: it reads
the prose of every file (comments and docstrings of Python files, the text of Markdown
files outside code) and looks for runs of two or more capital letters.

The rule
--------
A run of capitals is accepted when one of these holds:
  1. the same file contains words whose first letters spell it, small words such as
     "of", "to" and "and" being allowed in between ("signal-to-noise ratio" explains
     the three letters S, N and R);
  2. it is in `ALLOWED` below: names that are not initialisms a reader must decode;
  3. it sits inside backticks (a name in code), inside a code block in Markdown, or
     inside double quotes in a Python comment or docstring (a label quoted from the
     data set, such as a folder name);
  4. it is part of a file name such as README.md or CITATION.cff.
String literals in code are data and are not checked, except docstrings.

Not covered
-----------
The pipeline files (.github/, Dockerfile), SECURITY.md, LICENSE, NOTICE and
CITATION.cff follow fixed house or legal wording and are left out.
"""

from __future__ import annotations

import ast
import io
import re
import tokenize
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# Names that read as names, not as initialisms to decode. Add to this set rarely: every
# entry is a run of capitals the test will never ask anyone to explain.
ALLOWED = {
    "ARCADE",  # the project's name (spelled out in the README and the package docstring)
    "IEEE",  # the name of the publisher of the data set
    "MATLAB",  # the name of the program whose file format the data set uses
    "MERLIN",  # the name of a published despeckling method, quoted in a paper title
    "README",
    "LICENSE",
    "NOTICE",  # the conventional names of a repository's standard files
    "GB",
    "MB",  # unit symbols (gigabyte, megabyte), kept like dB, Hz and m/s
    "II",
    "III",
    "IV",  # Roman numerals in the paper's table numbers
}
# Small words that may sit between the words of a spelled-out term.
FILLERS = {"of", "the", "and", "for", "in", "at", "a", "to", "per", "by", "on"}
CANDIDATE = re.compile(r"(?<![A-Za-z0-9_])[A-Z]{2,}[0-9]*(?![A-Za-z0-9_])")
SKIP_PARTS = {".git", "_work", "__pycache__", ".github", "build", "dist", ".pytest_cache", ".ruff_cache"}
SKIP_FILES = {"SECURITY.md", "LICENSE", "NOTICE", "CITATION.cff", "Dockerfile"}
# A file name written in capitals with its extension, such as RESULTS.md or CITATION.cff.
FILE_NAME = re.compile(r"(?<![A-Za-z0-9_])[A-Z][A-Z_]*\.(md|cff|txt|py|json|csv|png|toml|yml|yaml)\b")


# --- 1. Collect the prose of a file ------------------------------------------------------------
def python_prose(text: str) -> str:
    """Comments and docstrings of a Python source, joined into one string.

    Spans in backticks (names in code) and in double quotes (labels quoted from the data,
    such as "Results_with_AWGN_SNR_-5dB") are removed: they are names, not prose.
    """
    parts = []
    for token in tokenize.generate_tokens(io.StringIO(text).readline):
        if token.type == tokenize.COMMENT:
            parts.append(token.string.lstrip("#"))
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            doc = ast.get_docstring(node, clean=False)
            if doc:
                parts.append(doc)
    prose = "\n".join(parts)
    prose = re.sub(r"`[^`\n]*`", " ", prose)  # names in backticks
    prose = re.sub(r'"[^"\n]*"', " ", prose)  # quoted labels
    return FILE_NAME.sub(" ", prose)


def markdown_prose(text: str) -> str:
    """The text of a Markdown file without fenced code blocks, inline code, link targets and file names."""
    text = re.sub(r"(?s)```.*?```", " ", text)  # fenced code blocks
    text = re.sub(r"`[^`\n]*`", " ", text)  # inline code
    text = re.sub(r"\]\([^)]*\)", "]", text)  # link targets (paths and addresses)
    return FILE_NAME.sub(" ", text)


# --- 2. Is an acronym spelled out in the same text? ------------------------------------------
def is_spelled_out(acronym: str, words: list[str]) -> bool:
    """True when consecutive words have first letters that spell the acronym.

    Walk through the text one starting word at a time. From each start, take words in
    order: a word whose first letter matches the next letter of the acronym uses that
    letter up; a filler word is skipped; anything else ends the attempt.

    Example with acronym "SNR" and the text "the signal to noise ratio of":
      start at "signal": s matches S; "to" is a filler, skipped; "noise" matches N;
                         "ratio" matches R -> all three letters used: spelled out.
      start at "the":    t does not match S and "the" is a filler -> attempt ends.
    """
    letters = acronym.rstrip("0123456789").lower()
    for start in range(len(words)):
        used, position = 0, start
        while position < len(words) and used < len(letters):
            word = words[position]
            if word[0] == letters[used]:
                used += 1
            elif word not in FILLERS:
                break
            position += 1
        if used == len(letters):
            return True
    return False


def unexplained(prose: str) -> dict[str, str]:
    """Every acronym of a text that is neither allowed nor spelled out: {acronym: the line it is on}."""
    # Hyphens and slashes separate words, so "signal-to-noise" counts as three words.
    words = [w.lower() for w in re.findall(r"[A-Za-z]+", prose)]
    found: dict[str, str] = {}
    for line in prose.splitlines():
        for match in CANDIDATE.finditer(line):
            name = match.group(0)
            if name in ALLOWED or name in found:
                continue
            if not is_spelled_out(name, words):
                found[name] = line.strip()[:90]
    return found


# --- 3. The test --------------------------------------------------------------------------------
def files_to_check() -> list[Path]:
    chosen = []
    for path in sorted(ROOT.rglob("*")):
        if path.suffix not in (".py", ".md") or not path.is_file():
            continue
        if SKIP_PARTS & set(path.relative_to(ROOT).parts) or path.name in SKIP_FILES:
            continue
        chosen.append(path)
    return chosen


def test_no_acronym_is_left_unexplained():
    problems = []
    for path in files_to_check():
        text = path.read_text()
        prose = python_prose(text) if path.suffix == ".py" else markdown_prose(text)
        for name, line in unexplained(prose).items():
            problems.append(f"{path.relative_to(ROOT)}: {name}  |  {line}")
    assert not problems, "acronyms never spelled out in their own file:\n" + "\n".join(problems)


def test_the_checker_itself():
    # Spelled out with fillers and hyphens in between; a different term does not count.
    assert unexplained("The signal-to-noise ratio (SNR) is high.") == {}
    assert "SNR" in unexplained("The SNR is high because the sound is nice.")
    assert unexplained("coherent processing interval, or CPI, then CPI again") == {}
    # Names in the allowed set and single capitals are not candidates.
    assert unexplained("ARCADE reads IEEE files. A is not an acronym.") == {}
    # Code in Markdown is not prose.
    assert unexplained(markdown_prose("Call `read_rd(RD_SHAPE)` and see\n```\nSNR = 1\n```\n")) == {}
    # File names, backticked names and quoted data labels are not prose either.
    assert unexplained(markdown_prose("See RESULTS.md and CITATION.cff.")) == {}
    assert unexplained(python_prose('"""Reads "Results_with_AWGN_SNR_-5dB" with `DEFAULT`."""\n')) == {}
    # ...but an acronym in the prose around them still counts.
    assert "SNR" in unexplained(python_prose('"""The SNR of "a label"."""\n'))
