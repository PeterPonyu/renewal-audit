import subprocess
import sys
from pathlib import Path

import pytest

from renewal_audit.__main__ import main

HERE = Path(__file__).resolve().parent.parent


@pytest.fixture(scope="module")
def files(tmp_path_factory):
    folder = tmp_path_factory.mktemp("example")
    subprocess.run([sys.executable, HERE / "examples/make_example.py", folder], check=True)
    return folder


def test_example(files, capsys):
    """The commands of the README print what the README shows."""
    shown = (HERE / "README.md").read_text()
    commands = [
        line.split()[3:] for line in shown.splitlines() if line.startswith("python -m renewal_audit ")
    ]
    assert len(commands) == 4
    for words in commands:
        main([str(files / Path(w).name) if w.endswith(".json") else w for w in words])
        printed = capsys.readouterr().out
        assert printed and printed in shown


def test_missing_options():
    with pytest.raises(SystemExit):
        main(["threshold", "--new", "x.json"])
