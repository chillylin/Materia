"""Makes the two script suites collectible by pytest, without rewriting them.

Both files are runnable on their own -- `python tests/test_end_to_end.py` prints a
numbered report a person can read, which is the form they were written in and the
form the README documents. That is worth keeping. But `pip install -e . && pytest`
is what a contributor types first, and it has to mean something.

So this file supplies the two things pytest needs and the scripts do not have:

  * the fixtures their test functions take as plain arguments (`folder`,
    `model_dir`), and
  * a skip when no weights are on the machine, so a checkout with no model reports
    "skipped" rather than a wall of failures about a missing directory.

The scripts' own `check()` helpers raise AssertionError when they detect they are
running under pytest, so a failed check fails the pytest test rather than only
appending to a list nobody reads.
"""

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from materia_core.version import resolve_model_dir  # noqa: E402


def _model_dir():
    return os.environ.get("MATERIA_LITE_DIR") or resolve_model_dir("lite")


@pytest.fixture(scope="session")
def model_dir():
    """The weights the suites score with. Skips the test if they are not here."""
    path = _model_dir()
    if not os.path.isdir(path):
        pytest.skip(f"no model at {path}; set MATERIA_LITE_DIR to run this")
    return path


@pytest.fixture(autouse=True)
def _require_model(request):
    """Every test in these two files needs the weights except the ones that do not.

    The dependency suite's static checks (does the source mention pandas? does the
    splitter need nothing extra?) run without a model, so they are exempt by name.
    """
    exempt = {
        "test_source_never_mentions_pandas",
        "test_imports_without_optional_packages",
        "test_transitive_packages_really_are_transitive",
        "test_excel_is_optional_but_csv_is_not",
        "test_splitter_needs_no_optional_package",
    }
    if request.node.name in exempt:
        return
    path = _model_dir()
    if not os.path.isdir(path):
        pytest.skip(f"no model at {path}; set MATERIA_LITE_DIR to run this")


@pytest.fixture
def folder(tmp_path):
    """The scratch directory the end-to-end suite writes its fixtures into."""
    return str(tmp_path)
