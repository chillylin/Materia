"""The three command lines.

There is deliberately no `--large / --lite` flag. A forgotten flag on a two-hour
run costs this audience far more than a second command name costs us, and the
model name is stamped into every output row so a mistake is visible in the file
rather than only in the shell history.
"""

from .run import main_for
from .splitter import main as split_main


def main_lite(argv=None):
    return main_for("lite", argv)


def main_large(argv=None):
    return main_for("large", argv)


def main_split(argv=None):
    return split_main(argv)
