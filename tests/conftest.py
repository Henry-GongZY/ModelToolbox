import os
import subprocess
import sys
from pathlib import Path

import pytest

# Make `modeltoolbox` importable without installation.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "backend"))


def _generate(tmp_path_factory, script):
    root = Path(__file__).resolve().parents[1]
    directory = tmp_path_factory.mktemp(script)
    subprocess.run(
        [sys.executable, str(root / "scripts" / (script + ".py"))],
        cwd=root, check=True, env={**os.environ, "MTBX_FIXTURE_DIR": str(directory)},
    )
    return directory


@pytest.fixture(scope="session")
def fx(tmp_path_factory):
    directory = _generate(tmp_path_factory, "make_fixtures")
    return lambda name: str(directory / name)


@pytest.fixture(scope="session")
def unet_fixtures(tmp_path_factory):
    return _generate(tmp_path_factory, "make_unet_fixtures")
