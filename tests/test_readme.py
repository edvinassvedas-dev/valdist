"""The README's test count is true."""

from __future__ import annotations

import pathlib
import re
import subprocess
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent

CLAIM = re.compile(r"pytest\s+-q\s*#\s*([\d,]+)\s+tests")


def _claimed_count() -> int:
    text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    match = CLAIM.search(text)
    assert match, (
        "README.md must state the test count as `pytest -q  # <N> tests`. This anchor cannot "
        "check a claim that isn't there - removing the line would silently "
        "disable it, so its absence is a failure rather than a skip."
    )
    return int(match.group(1).replace(",", ""))


def _actual_count() -> int:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=600,
    )
    match = re.search(r"(\d+) tests? collected", proc.stdout)
    # Failing rather than skipping is deliberate. A skip here would be a vacuous
    # pass: the anchor would stop checking and report success while doing so.
    assert match, (
        "could not determine the collected test count from `pytest --collect-only`.\n"
        f"exit={proc.returncode}\nstdout tail:\n{proc.stdout[-800:]}\n"
        f"stderr tail:\n{proc.stderr[-800:]}"
    )
    return int(match.group(1))


def test_readme_states_the_real_test_count() -> None:
    claimed, actual = _claimed_count(), _actual_count()
    assert claimed == actual, (
        f"README.md claims {claimed} tests; the suite collects {actual}.\n"
        f"Fix: update `pytest -q  # <N> tests` in the Install section to {actual}."
    )
