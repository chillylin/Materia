"""Prove that the declared dependencies are the real ones -- no more, no less.

The claim this file tests is:

    MaterIA needs exactly two packages a user does not already have: `torch` and
    `transformers`. `openpyxl` is needed only for .xlsx. Nothing else -- in
    particular not `pandas`, not `spacy` and not `sentencepiece` -- is needed at
    all, and that includes the sentence splitter.

A claim like that rots the moment somebody adds `import pandas` to a helper. So it
is tested rather than documented: every optional package is REMOVED from the
import system (an import of it raises ImportError, exactly as on a machine where
it was never installed), and then the full pipeline is run anyway.

Run it with:
    python tests/test_dependencies.py            # uses the real MaterIA-Lite model
    python tests/test_dependencies.py --no-model # import-level checks only
"""

import argparse
import builtins
import importlib
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

# Everything the tool must survive the absence of.
#
# Note on what is NOT in this list: scikit-learn, pyarrow and friends are imported
# by `transformers` itself behind `is_<package>_available()` guards, which read
# installed-package METADATA rather than trying the import. Blocking only the
# import produces a world that cannot exist on a real machine -- metadata says
# "installed", the import fails -- and the failure that follows is transformers',
# not ours. On a laptop where scikit-learn is genuinely absent the guard returns
# False and transformers skips the import. So blocking those packages here would
# test the test, not the tool.
OPTIONAL_PACKAGES = ["pandas", "spacy", "openpyxl", "sentencepiece"]

# Packages we are allowed to rely on without declaring them, because installing
# `transformers` installs them.
TRANSITIVE_OF_TRANSFORMERS = ["numpy", "tqdm", "safetensors", "tokenizers",
                              "huggingface_hub", "regex", "yaml", "packaging"]

PASSED, FAILED = [], []


def check(name, condition, detail=""):
    (PASSED if condition else FAILED).append(name)
    print(f"  [{'PASS' if condition else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))
    # Under pytest a failed check must FAIL the test, not just join a list the
    # script prints at the end. PYTEST_CURRENT_TEST is set for the duration of
    # each test, so this costs the standalone runner nothing.
    if not condition and "PYTEST_CURRENT_TEST" in os.environ:
        raise AssertionError(name + (f" -- {detail}" if detail else ""))
    return condition


class BlockImports:
    """Make a list of packages behave as if they were never installed."""

    def __init__(self, names):
        self.names = list(names)
        self._real_import = None
        self._saved = {}

    def __enter__(self):
        # Drop anything already imported, so a cached module cannot be reused.
        for module in list(sys.modules):
            root = module.split(".")[0]
            if root in self.names:
                self._saved[module] = sys.modules.pop(module)

        blocked = set(self.names)
        self._real_import = builtins.__import__

        def guarded(name, globals=None, locals=None, fromlist=(), level=0):
            if name.split(".")[0] in blocked:
                raise ImportError(f"No module named {name!r} (blocked by the test)")
            return self._real_import(name, globals, locals, fromlist, level)

        builtins.__import__ = guarded
        return self

    def __exit__(self, *exc):
        builtins.__import__ = self._real_import
        for module in list(sys.modules):
            if module.split(".")[0] in set(self.names):
                del sys.modules[module]
        sys.modules.update(self._saved)
        return False


def _reimport_materia():
    """Import materia_core fresh, so module-level imports are re-executed."""
    for module in list(sys.modules):
        if module.split(".")[0] == "materia_core":
            del sys.modules[module]
    return importlib.import_module("materia_core.run")


# ---------------------------------------------------------------------------
def test_source_never_mentions_pandas():
    print("\n1. no module imports an undeclared package")
    offenders = []
    for folder, _, files in os.walk(os.path.join(ROOT, "materia_core")):
        for filename in files:
            if not filename.endswith(".py"):
                continue
            path = os.path.join(folder, filename)
            with open(path, encoding="utf-8") as handle:
                for number, line in enumerate(handle, 1):
                    stripped = line.strip()
                    if stripped.startswith(("import ", "from ")):
                        for package in ("pandas", "sentencepiece", "scipy", "sklearn"):
                            if f" {package}" in f" {stripped}":
                                offenders.append(f"{filename}:{number}: {stripped}")
    check("no `import pandas` / scipy / sklearn / sentencepiece anywhere",
          not offenders, "; ".join(offenders))


def test_imports_without_optional_packages():
    print("\n2. the package imports with every optional dependency removed")
    with BlockImports(OPTIONAL_PACKAGES):
        try:
            _reimport_materia()
            ok, detail = True, "blocked: " + ", ".join(OPTIONAL_PACKAGES)
        except ImportError as err:
            ok, detail = False, str(err)
    check("import materia_core.run with pandas/spacy/openpyxl/... blocked", ok, detail)
    _reimport_materia()


def test_transitive_packages_really_are_transitive():
    print("\n3. the packages we use but do not declare really do come with transformers")
    import importlib.metadata as md
    declared = set()
    for requirement in md.requires("transformers") or []:
        if "extra ==" in requirement:
            continue
        name = requirement.split(";")[0].split(">")[0].split("<")[0]
        name = name.split("=")[0].split("[")[0].strip().replace("-", "_").lower()
        declared.add(name)
    aliases = {"yaml": "pyyaml", "huggingface_hub": "huggingface_hub"}
    for package in TRANSITIVE_OF_TRANSFORMERS:
        wanted = aliases.get(package, package)
        check(f"transformers requires {wanted}", wanted in declared,
              f"declared: {sorted(declared)}" if wanted not in declared else "")


def test_excel_is_optional_but_csv_is_not():
    print("\n4. openpyxl is needed for .xlsx only")
    with BlockImports(["openpyxl"]):
        run_module = _reimport_materia()
        tables = importlib.import_module("materia_core.tables")

        folder = tempfile.mkdtemp()
        try:
            csv_path = os.path.join(folder, "in.csv")
            with open(csv_path, "w", encoding="utf-8") as handle:
                handle.write("ticker,text\nXOM,Emissions fell.\n")
            table = tables.read_table(csv_path)
            check("read a .csv without openpyxl", table.n_rows == 1)
            tables.write_table(table, os.path.join(folder, "out.csv"))
            check("write a .csv without openpyxl",
                  os.path.exists(os.path.join(folder, "out.csv")))

            try:
                tables.write_table(table, os.path.join(folder, "out.xlsx"))
                check(".xlsx without openpyxl gives an instruction", False,
                      "no error was raised")
            except tables.UserError as err:
                check(".xlsx without openpyxl gives an instruction, not a traceback",
                      "pip install openpyxl" in str(err), str(err).splitlines()[0])
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    _reimport_materia()
    del run_module


def test_splitter_needs_no_optional_package():
    print("\n5. the sentence splitter needs no optional package")
    with BlockImports(OPTIONAL_PACKAGES):
        _reimport_materia()
        splitter = importlib.import_module("materia_core.splitter")
        check("materia_core.splitter imports without any optional package", True)
        check("and splits without one",
              splitter.split_sentences("Emissions fell. Water use fell.")
              == ["Emissions fell.", "Water use fell."])
    _reimport_materia()


def test_full_run_without_optional_packages(model_dir):
    print("\n6. a complete scoring run with every optional dependency removed")
    if model_dir is None or not os.path.isdir(model_dir):
        print("  [SKIP] no model directory available")
        return

    with BlockImports(OPTIONAL_PACKAGES):
        run_module = _reimport_materia()
        folder = tempfile.mkdtemp()
        try:
            csv_path = os.path.join(folder, "in.csv")
            with open(csv_path, "w", encoding="utf-8") as handle:
                # A `sics` column, not a ticker: no company -> industry table
                # ships with the tool, and this test is about dependencies.
                handle.write("ticker,sics,text\n")
                handle.write("XOM,EM-EP,Scope 1 greenhouse gas emissions fell by 12 percent.\n")
                handle.write("AAPL,TC-HW,Supplier facilities were audited for labour conditions.\n")
            out_path = os.path.join(folder, "out.csv")
            summary = run_module.run("lite", csv_path, out_path,
                                     model_dir=model_dir, quiet=True)
            check("scored 2 rows with pandas/spacy/openpyxl blocked",
                  summary["rows_scored"] == 2)
            name = os.path.splitext(os.path.basename(summary["output"]))[0]
            check("wrote the output file, into its own version-named folder",
                  os.path.isfile(summary["output"])
                  and name.startswith("out_MaterIA-")
                  and os.path.basename(os.path.dirname(summary["output"])) == name)
            check("pandas was never imported during the run",
                  "pandas" not in sys.modules)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    _reimport_materia()


def main():
    from materia_core.version import resolve_model_dir

    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", default=os.environ.get(
        "MATERIA_LITE_DIR") or resolve_model_dir("lite"))
    parser.add_argument("--no-model", action="store_true")
    args = parser.parse_args()

    print("=" * 70)
    print("DEPENDENCY TEST -- are the declared requirements the real ones?")
    print("=" * 70)

    test_source_never_mentions_pandas()
    test_imports_without_optional_packages()
    test_transitive_packages_really_are_transitive()
    test_excel_is_optional_but_csv_is_not()
    test_splitter_needs_no_optional_package()
    test_full_run_without_optional_packages(None if args.no_model else args.model_dir)

    print("\n" + "=" * 70)
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    if FAILED:
        for name in FAILED:
            print(f"  FAILED: {name}")
    print("=" * 70)
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
