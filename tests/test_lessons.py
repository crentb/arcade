"""
Tests of the lesson material.

Author: Cameron Renteria

Purpose: every answer file must pass its lesson's checks, every exercise file must start
unsolved, and the exercise files must be exactly what the generator makes from the
answers, so the lessons cannot drift out of date.
"""

import importlib.util
import subprocess
import sys
from pathlib import Path

import pytest

from arcade_isar import lessons

LESSONS = Path(__file__).resolve().parents[1] / "docs" / "lessons"


def _load(folder: str, name: str):
    """Import one lesson file by path under a unique module name."""
    spec = importlib.util.spec_from_file_location(f"lesson_{folder}_{name}", LESSONS / folder / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", sorted(lessons.CHECKS))
def test_answers_pass_their_checks(name):
    if name == "ex08_gain_network":
        pytest.importorskip("torch")
    report = lessons.CHECKS[name](_load("answers", name))
    assert report.rows, "the lesson has no checks"
    assert report.remaining == 0, [row for row in report.rows if row[1] != "ok"]


@pytest.mark.parametrize("name", sorted(lessons.CHECKS))
def test_exercises_start_unsolved(name):
    if name == "ex08_gain_network":
        pytest.importorskip("torch")
    report = lessons.CHECKS[name](_load("exercises", name))
    assert all(status == "to do" for _, status, _ in report.rows), report.rows


def test_exercises_match_the_generator():
    done = subprocess.run(
        [sys.executable, str(LESSONS / "make_exercises.py"), "--check"], capture_output=True, text=True
    )
    assert done.returncode == 0, done.stdout + done.stderr


def test_run_prints_a_table(capsys):
    remaining = lessons.run(lessons.lesson01, _load("exercises", "ex01_decibels").__name__)
    out = capsys.readouterr().out
    assert remaining == 4 and "to do" in out and "0 of 4 pass" in out
