"""End-to-end tests for the MaterIA launcher.

Covers the three materiality paths (ok / missing_sics / invalid_sics), the fixed
output contract, the loud-failure path, the splitter, the over-length warning, the
--split-sentences flag, the weights ID stamp and its recognition table, the hardware guard, and the large-file machinery: Parquet in and
out, --allow-no-industry, checkpoints, resume, the work-folder stamp, and the
once-per-machine batch-size calibration.

Run it with:
    python tests/test_end_to_end.py
"""

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from materia_core import materiality, tables  # noqa: E402
from materia_core.lookup import SicsLookup  # noqa: E402
from materia_core.run import manifest_path_for, output_location, run  # noqa: E402
from materia_core.tables import UserError  # noqa: E402
from materia_core.taxonomy import CODES, FIXED_OUTPUT_COLUMNS, FLAG_COLUMNS, SCORE_COLUMNS  # noqa: E402
from materia_core.version import model_info, resolve_model_dir  # noqa: E402

# No developer-machine default. A path that exists on one laptop and nowhere else
# makes the suite look runnable when it is not, and hides the one thing a new
# contributor needs to be told: point this at your copy of the weights.
MODEL_DIR = os.environ.get("MATERIA_LITE_DIR") or resolve_model_dir("lite")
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


def _label():
    """The version label run() puts in output names, for the test model."""
    return _expected_stamp()["label"]


def results(out):
    """Where run() puts the results asked for with -o: scored.csv ->
    scored_<label>/scored_<label>.csv."""
    return output_location(out, _label())[1]


def out_folder(out):
    return output_location(out, _label())[0]


def work_of(out):
    """The default work folder of a run asked for with -o `out`."""
    return out_folder(out) + ".work"


def write_csv(path, header, rows):
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)
    return path


def user_lookup(folder):
    """The identifier -> SICS table a USER supplies.

    Written here by the test, because nothing of the kind ships with the tool:
    every company -> SICS mapping in circulation is a licensed asset. Tests that
    feed the launcher a ticker or a CIK must therefore pass this explicitly, the
    same way a real user passes --lookup.
    """
    path = os.path.join(folder, "user_lookup.csv")
    if not os.path.exists(path):
        write_csv(path, ["identifier_type", "identifier", "sics_code"],
                  [["ticker", "XOM", "EM-EP"], ["ticker", "AAPL", "TC-HW"],
                   ["ticker", "KO", "FB-NB"], ["cik", "320193", "TC-HW"],
                   ["cik", "34088", "EM-EP"], ["permno", "14593", "TC-HW"]])
    return path


# ---------------------------------------------------------------------------
def test_output_contract(folder):
    print("\n1. the output contract -- always the same fixed columns")
    src = write_csv(os.path.join(folder, "c1.csv"), ["ticker", "text"], [
        ["XOM", "Scope 1 greenhouse gas emissions fell by 12 percent."],
        ["AAPL", "Supplier facilities were audited for labour conditions."],
    ])
    out = os.path.join(folder, "c1_out.csv")
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True,
                  lookup_path=user_lookup(folder))
    table = tables.read_table(results(out))

    fixed = [c for c in table.columns if c in FIXED_OUTPUT_COLUMNS]
    check("55 fixed columns are present", len(fixed) == 55, f"got {len(fixed)}")
    check("fixed columns are the last 55, in the declared order",
          table.columns[-55:] == FIXED_OUTPUT_COLUMNS)
    check("identity columns are passed through",
          table.columns[:2] == ["ticker", "text"], str(table.columns[:3]))
    check("a 'sics' column records the industry actually used", table.has("sics"))
    check("row count is unchanged", table.n_rows == 2)

    # A second, completely different input must give the same fixed block.
    src2 = write_csv(os.path.join(folder, "c2.csv"), ["row_id", "year", "sics", "text"], [
        ["a", "2023", "FN-CB", "The bank disclosed financed emissions."],
    ])
    out2 = os.path.join(folder, "c2_out.csv")
    run("lite", src2, out2, model_dir=MODEL_DIR, quiet=True)
    table2 = tables.read_table(results(out2))
    check("a different input yields an identical fixed block",
          table2.columns[-55:] == table.columns[-55:])
    return summary


def test_three_status_paths(folder):
    print("\n2. ok / missing_sics / invalid_sics:<value>")
    src = write_csv(os.path.join(folder, "s.csv"), ["row_id", "sics", "text"], [
        ["ok-1", "TC-HW", "Product take-back recovered 12,000 tonnes of e-waste."],
        ["ok-2", "FN-CB", "The bank disclosed financed emissions for corporate lending."],
        ["missing-1", "", "Employee turnover fell to 9 percent."],
        ["invalid-1", "ZZ-ZZ", "We invested in renewable electricity for data centres."],
        ["invalid-2", "banking", "The audit committee reviewed whistleblowing."],
    ])
    out = os.path.join(folder, "s_out.csv")
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
    table = tables.read_table(results(out))
    status = table.get("materiality_status")

    check("ok rows are marked ok", status[0] == "ok" and status[1] == "ok", str(status))
    check("a blank SICS gives missing_sics", status[2] == "missing_sics")
    check("an unknown code gives invalid_sics:<value>",
          status[3] == "invalid_sics:ZZ-ZZ", status[3])
    check("the offending value is upper-cased into the status",
          status[4] == "invalid_sics:BANKING", status[4])

    matrix = materiality.MaterialityMatrix()
    expected = matrix.flags_for("TC-HW")
    got = tuple(int(table.get(f"material_{c}")[0]) for c in CODES)
    check("flags for an ok row match the SASB matrix", got == expected)
    check("an ok row has a non-zero overall_materiality",
          float(table.get("overall_materiality")[0]) > 0)

    for row in (2, 3, 4):
        flags = [int(table.get(f"material_{c}")[row]) for c in CODES]
        overall = float(table.get("overall_materiality")[row])
        check(f"row {row} ({status[row]}): all 26 flags are 0 and overall is 0",
              sum(flags) == 0 and overall == 0.0)

    scored = [float(table.get(f"score_{c}")[2]) for c in CODES]
    check("the 26 scores are still emitted on a non-ok row (the placebo cell)",
          any(v > 0.0 for v in scored))

    check("the run summary counts every status",
          summary["status_counts"].get("ok") == 2
          and summary["status_counts"].get("missing_sics") == 1
          and summary["status_counts"].get("invalid_sics") == 2,
          str(summary["status_counts"]))
    return table


def test_noisy_or_arithmetic(folder):
    print("\n3. overall_materiality is the noisy-OR of the material categories")
    src = write_csv(os.path.join(folder, "n.csv"), ["sics", "text"], [
        ["TC-HW", "Product take-back recovered 12,000 tonnes of electronic waste."],
    ])
    out = os.path.join(folder, "n_out.csv")
    run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
    table = tables.read_table(results(out))

    scores = [float(table.get(f"score_{c}")[0]) for c in CODES]
    flags = [int(table.get(f"material_{c}")[0]) for c in CODES]
    expected = materiality.noisy_or([s for s, f in zip(scores, flags) if f])
    got = float(table.get("overall_materiality")[0])
    check("overall == 1 - prod(1 - p) over material categories only",
          abs(expected - got) < 1e-5, f"expected {expected:.6f}, got {got:.6f}")

    all_cats = materiality.noisy_or(scores)
    check("it is NOT the noisy-OR over all 26 categories",
          abs(all_cats - got) > 1e-6 or sum(flags) == 26,
          f"all-26 would be {all_cats:.6f}")


def test_loud_failure(folder):
    print("\n4. loud failure when nothing can be joined")
    src = write_csv(os.path.join(folder, "f.csv"), ["row_id", "text"], [
        ["1", "We reduced greenhouse gas emissions by 12 percent."],
        ["2", "Customer data is encrypted at rest."],
    ])
    out = os.path.join(folder, "f_out.csv")
    message = ""
    try:
        run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
        check("run() refuses when no row has an industry", False, "it returned normally")
    except UserError as err:
        message = str(err)
        check("run() refuses when no row has an industry", True)
    check("no output file was written", not os.path.exists(results(out)))
    check("no output folder was left behind", not os.path.exists(out_folder(out)))
    check("the message names the columns the file actually has",
          "row_id" in message and "text" in message)
    check("the message states the remedy, not the diagnosis",
          "sics" in message and "KeyError" not in message)
    check("the message points at the list of valid codes",
          "sics_industry_list.csv" in message)

    result = subprocess.run(
        [sys.executable, "-c",
         "import sys; sys.path.insert(0, %r); "
         "from materia_core.cli import main_lite; sys.exit(main_lite())" % ROOT,
         src, "-o", out, "--model-dir", MODEL_DIR],
        capture_output=True, text=True)
    check("the command exits non-zero", result.returncode != 0, f"rc={result.returncode}")
    check("the failure goes to stderr with no traceback",
          "Traceback" not in result.stderr and "STOP" in result.stderr)


def test_lookup_paths(folder):
    print("\n5. the identifier -> SICS lookup, which the user supplies")

    # No company-level table is shipped, and that is a licensing commitment, not
    # an oversight: every company -> SICS mapping we know of is a licensed asset.
    # This guards the commitment against a well-meaning future re-add.
    shipped = sorted(os.listdir(materiality.data_dir()))
    check("no company-level lookup is shipped with the package",
          not any("identifier" in name for name in shipped), str(shipped))

    saved = os.environ.pop("MATERIA_SICS_LOOKUP", None)
    try:
        empty = SicsLookup.load()
        check("with no table given, the lookup is empty rather than invented",
              empty.source_path is None and empty.size() == 0)
        check("an empty lookup resolves nothing", empty.resolve("ticker", "AAPL") is None)
    finally:
        if saved is not None:
            os.environ["MATERIA_SICS_LOOKUP"] = saved

    # The user's own table. These identifiers are the test's, not a shipped mapping.
    user_table = user_lookup(folder)
    lookup = SicsLookup.load(user_table)
    check("a user table declares which identifier types it supports",
          {"ticker", "cik"} <= lookup.supported_types(), str(lookup.supported_types()))
    check("a ticker resolves", lookup.resolve("ticker", "aapl ") == "TC-HW")
    check("a CIK with leading zeros resolves",
          lookup.resolve("cik", "0000320193") == "TC-HW")
    check("a CIK Excel turned into a float resolves",
          lookup.resolve("cik", "320193.0") == "TC-HW")
    check("an unknown identifier returns None", lookup.resolve("ticker", "NOSUCH") is None)

    src = write_csv(os.path.join(folder, "l.csv"), ["cik", "text"], [
        ["0000320193", "Supplier facilities were audited for labour conditions."],
        ["0000034088", "Methane intensity of upstream operations declined."],
        ["0000999999", "This company is not in the lookup table."],
    ])
    out = os.path.join(folder, "l_out.csv")
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True,
                  lookup_path=user_table)
    table = tables.read_table(results(out))
    check("rows resolved from the lookup are reported",
          summary["sics_resolution"]["from_lookup"] == 2,
          str(summary["sics_resolution"]))
    check("the resolved industry is written into the file",
          table.get("sics")[:2] == ["TC-HW", "EM-EP"], str(table.get("sics")))
    check("an unresolvable row falls to missing_sics",
          table.get("materiality_status")[2] == "missing_sics")

    # A user's own sics column wins over the lookup.
    src2 = write_csv(os.path.join(folder, "l2.csv"), ["ticker", "sics", "text"], [
        ["AAPL", "FN-CB", "The bank disclosed financed emissions."],
    ])
    out2 = os.path.join(folder, "l2_out.csv")
    run("lite", src2, out2, model_dir=MODEL_DIR, quiet=True, lookup_path=user_table)
    check("an explicit sics column beats the lookup",
          tables.read_table(results(out2)).get("sics")[0] == "FN-CB")

    check("a table naming an identifier type we do not rank is still usable",
          SicsLookup.load(user_table).resolve("permno", "14593") == "TC-HW")

    missing = os.path.join(folder, "no_such_lookup.csv")
    try:
        SicsLookup.load(missing)
        check("a lookup path that does not exist is reported, not ignored", False)
    except UserError as err:
        check("a lookup path that does not exist is reported, not ignored",
              "cannot find" in str(err))

    bad = os.path.join(folder, "bad_lookup.csv")
    write_csv(bad, ["ticker", "sics"], [["AAPL", "TC-HW"]])
    try:
        SicsLookup.load(bad)
        check("a lookup with the wrong columns is rejected with an instruction", False)
    except UserError as err:
        check("a lookup with the wrong columns is rejected with an instruction",
              "identifier_type" in str(err))

    conflicting = os.path.join(folder, "conflict_lookup.csv")
    write_csv(conflicting, ["identifier_type", "identifier", "sics_code"],
              [["ticker", "AAPL", "TC-HW"], ["ticker", "AAPL", "FN-CB"]])
    try:
        SicsLookup.load(conflicting)
        check("a lookup that maps one firm to two industries is rejected", False)
    except UserError as err:
        check("a lookup that maps one firm to two industries is rejected",
              "two different" in str(err))


def _expected_stamp():
    from materia_core import identity
    return identity.identify("lite", {"ALL": MODEL_DIR}, 256)


def test_version_stamp(folder):
    print("\n6. weights ID stamping and the manifest")
    src = write_csv(os.path.join(folder, "v.csv"), ["sics", "text"],
                    [["TC-HW", "Product take-back recovered e-waste."]])
    out = os.path.join(folder, "v_out.csv")
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
    table = tables.read_table(results(out))

    expected = _expected_stamp()
    check("every row carries the family name and the short weights ID",
          set(table.get("model")) == {expected["stamp"]}, str(set(table.get("model"))))
    check("the stamp is '<family> <version or unpublished> (<12 hex digits>)'",
          expected["stamp"].startswith("MaterIA-")
          and expected["stamp"].endswith(f"({expected['short_id']})")
          and len(expected["short_id"]) == 12
          and all(c in "0123456789abcdef" for c in expected["short_id"]),
          expected["stamp"])

    name = f"v_out_{expected['label']}"
    folder_out = os.path.join(folder, name)
    manifest_path = os.path.join(folder_out, f"{name}.manifest.json")
    check("the results go into a folder named after the output and the version",
          summary["output"] == os.path.abspath(os.path.join(folder_out, f"{name}.csv"))
          and os.path.isfile(summary["output"]))
    check("the manifest is written into the same folder",
          os.path.exists(manifest_path)
          and summary["manifest"] == os.path.abspath(manifest_path)
          and manifest_path_for(summary["output"]) == summary["manifest"])
    check("the output folder holds the results and the manifest only",
          sorted(os.listdir(folder_out)) == [f"{name}.csv", f"{name}.manifest.json"],
          str(os.listdir(folder_out)))
    with open(manifest_path) as handle:
        manifest = json.load(handle)
    check("the manifest records weights, mapping and launcher",
          {"weights", "weights_id", "mapping", "launcher"} <= set(manifest["versions"]),
          str(manifest["versions"]))
    check("the manifest carries the full ID and every hashed file",
          manifest["weights"]["weights_id"] == expected["weights_id"]
          and "model.safetensors" in manifest["weights"]["hashed"]["parts"]["ALL"]["files"])
    check("the manifest records the mapping date",
          manifest["mapping_version"] == "sics-sasb-2026-08-10")
    del summary


def test_weights_id(folder):
    print("\n6b. the weights ID: content decides it, the recognition table names it")
    # Reach the modules `run` itself uses: test_dependencies re-imports materia_core,
    # so under pytest a fresh import can be a different module object.
    identity = run.__globals__["weights_identity"]
    published = identity.published_as.__globals__["PUBLISHED_WEIGHTS"]
    base = identity.compute({"ALL": MODEL_DIR}, 256)[0]

    # A copy of the model folder: big files linked, small files copied.
    copy = os.path.join(folder, "model_copy")
    os.makedirs(copy, exist_ok=True)
    for name in os.listdir(MODEL_DIR):
        src, dst = os.path.join(MODEL_DIR, name), os.path.join(copy, name)
        if name in ("model.safetensors", "head.pt"):
            os.symlink(os.path.realpath(src), dst)
        else:
            shutil.copy(src, dst)
    check("the same files in another folder have the same ID",
          identity.compute({"ALL": copy}, 256)[0] == base)

    meta_path = os.path.join(copy, "scoring_meta.json")
    with open(meta_path) as f:
        meta = json.load(f)
    meta["eval_metrics"] = {"edited": True}
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    check("editing descriptive metadata does not change the ID",
          identity.compute({"ALL": copy}, 256)[0] == base)
    meta["temperature"][0] = meta["temperature"][0] + 0.01
    with open(meta_path, "w") as f:
        json.dump(meta, f)
    check("changing a temperature changes the ID",
          identity.compute({"ALL": copy}, 256)[0] != base)
    check("changing the maximum length changes the ID",
          identity.compute({"ALL": MODEL_DIR}, 128)[0] != base)

    src = write_csv(os.path.join(folder, "pub.csv"), ["sics", "text"],
                    [["TC-HW", "Product take-back recovered e-waste."]])
    out = os.path.join(folder, "pub_out.csv")
    # The test model may itself be a published release; take its real entry out for
    # the duration of the test and put it back afterwards, whatever happens.
    real_entry = published.pop(base, None)
    try:
        summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
        check("unlisted weights still score, and the run says they are unpublished",
              summary["weights"]["published_as"] is None
              and "NOT a published release" in summary["weights_description"])
        check("... and the output names say 'unpublished' and the short ID",
              os.path.basename(summary["output"])
              == f"pub_out_MaterIA-Lite-unpublished-{base[:12]}.csv"
              and tables.read_table(summary["output"]).get("model")[0]
              == f"MaterIA-Lite unpublished ({base[:12]})")
        published[base] = {"family": "lite", "version": "v9.9.9",
                           "published": "2099-01-01", "doi": "test"}
        summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
        check("listed weights are recognised as their published version",
              summary["versions"]["published_as"] == "v9.9.9"
              and "published MaterIA-Lite v9.9.9" in summary["weights_description"])
        check("every row names the version and the weights ID",
              tables.read_table(summary["output"]).get("model")[0]
              == f"MaterIA-Lite v9.9.9 ({base[:12]})")
        check("... and so do the output folder and file names",
              os.path.basename(summary["output"]) == "pub_out_MaterIA-Lite-v9.9.9.csv"
              and os.path.basename(os.path.dirname(summary["output"]))
              == "pub_out_MaterIA-Lite-v9.9.9")
    finally:
        published.pop(base, None)
        if real_entry is not None:
            published[base] = real_entry


def test_published_registry():
    print("\n6c. the published v1.0.0 releases are in the recognition table")
    from materia_core import version
    table = version.PUBLISHED_WEIGHTS
    large = table.get("d40ccc383cdf9e643a3843c17ccbadd5b58952e245fae5a8288ef421beadbd94")
    lite = table.get("c817d3ad34dc5cb5e5e1c8b9cf1d229c41c35b7eb9d23463aaad77d79388987a")
    check("MaterIA-Large v1.0.0 is listed under its version DOI",
          large is not None and large["family"] == "large"
          and large["version"] == "v1.0.0" and large["doi"] == "10.5281/zenodo.22005141")
    check("MaterIA-Lite v1.0.0 is listed under its version DOI",
          lite is not None and lite["family"] == "lite"
          and lite["version"] == "v1.0.0" and lite["doi"] == "10.5281/zenodo.22005195")
    check("both families are released, with a download link",
          all(version.MODEL_REGISTRY[v]["status"] == "released"
              and version.MODEL_REGISTRY[v]["download_url"] for v in ("large", "lite")))


def test_model_location():
    print("\n6d. models are looked for in the program's own model/ folder")
    from materia_core import version
    saved = {k: os.environ.pop(k) for k in
             ("MATERIA_LARGE_DIR", "MATERIA_LITE_DIR", "MATERIA_MODEL_ROOT")
             if k in os.environ}
    try:
        for variant, folder_name in (("large", "MaterIA-Large"), ("lite", "MaterIA-Lite")):
            expected = os.path.join(ROOT, "model", folder_name)
            check(f"{folder_name}: the default is <program>/model/{folder_name}",
                  version.resolve_model_dir(variant) == expected,
                  version.resolve_model_dir(variant))
            text = version.download_instruction(variant)
            check(f"{folder_name}: the download instruction names that folder",
                  expected in text and ".cache" not in text)
    finally:
        os.environ.update(saved)

    # A copy installed from PyPI: materia_core/ with no pyproject.toml beside it.
    # Its program folder is materia_core/ itself, never site-packages.
    site = tempfile.mkdtemp(prefix="materia_site_")
    try:
        shutil.copytree(os.path.join(ROOT, "materia_core"),
                        os.path.join(site, "materia_core"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        env = {k: v for k, v in os.environ.items()
               if k not in ("MATERIA_MODEL_ROOT", "MATERIA_CALIBRATION_LOG")}
        child = subprocess.run(
            [sys.executable, "-I", "-c",
             "import sys; sys.path.insert(0, %r); "
             "from materia_core import version, calibration; "
             "print(version.default_model_dir('large')); "
             "print(calibration.log_path())" % site],
            capture_output=True, text=True, env=env, cwd=site)
        lines = child.stdout.split("\n")
        package = os.path.join(site, "materia_core")
        check("installed from PyPI: the models go in materia_core/model/",
              child.returncode == 0
              and lines[0] == os.path.join(package, "model", "MaterIA-Large"),
              child.stdout + child.stderr[-300:])
        check("installed from PyPI: the calibration log stays in materia_core/",
              len(lines) > 1 and lines[1] == os.path.join(package, "calibration.json"),
              child.stdout)
    finally:
        shutil.rmtree(site, ignore_errors=True)

    # L2: materia_core copied into the user's own project, which has its own
    # pyproject.toml and its own calibration.json. The project folder is not
    # MaterIA's: nothing of the user's is read as a log or replaced.
    project = tempfile.mkdtemp(prefix="materia_vendored_")
    try:
        shutil.copytree(os.path.join(ROOT, "materia_core"),
                        os.path.join(project, "materia_core"),
                        ignore=shutil.ignore_patterns("__pycache__"))
        with open(os.path.join(project, "pyproject.toml"), "w") as f:
            f.write('[project]\nname = "my-study"\n')
        users_file = os.path.join(project, "calibration.json")
        with open(users_file, "w") as f:
            f.write('{"learning_rate": 0.001}')
        env = {k: v for k, v in os.environ.items()
               if k not in ("MATERIA_MODEL_ROOT", "MATERIA_CALIBRATION_LOG")}
        child = subprocess.run(
            [sys.executable, "-I", "-c",
             "import sys; sys.path.insert(0, %r); "
             "from materia_core import version, calibration as c; "
             "print(version.program_dir()); "
             "print(c.write_entry(%r, {'fingerprint_sha256': 'x'})[0]); "
             "print(c.read_log(%r))" % (project, users_file, users_file)],
            capture_output=True, text=True, env=env, cwd=project)
        lines = child.stdout.split("\n")
        with open(users_file) as f:
            kept = f.read()
        check("L2: a copy inside another project keeps to materia_core/",
              child.returncode == 0
              and lines[0] == os.path.join(project, "materia_core"),
              child.stdout + child.stderr[-300:])
        check("L2: a calibration.json that MaterIA did not write is neither read "
              "nor replaced",
              lines[1:3] == ["False", "[]"] and kept == '{"learning_rate": 0.001}',
              child.stdout + kept)

        # M1: MaterIA's own log, damaged (empty after a crash, or cut short): kept
        # aside, and a new log is started, so later runs stop measuring again.
        import importlib
        sys.path.insert(0, ROOT)
        calibration = importlib.import_module("materia_core.calibration")
        head = calibration.LOG_HEAD
        for label, damaged in (("empty", ""), ("cut short", head[:30]),
                               ("cut short after the header", head + '. Each entry')):
            log = os.path.join(project, f"log_{len(damaged)}.json")
            with open(log, "w") as f:
                f.write(damaged)
            saved, note = calibration.write_entry(
                log, {"fingerprint_sha256": "y", "max_tokens_per_batch": 1})
            asides = [n for n in os.listdir(project)
                      if n.startswith(os.path.basename(log) + ".damaged-")]
            with open(os.path.join(project, asides[0]) if asides else os.devnull) as f:
                kept_bytes = f.read()
            check(f"M1: a damaged ({label}) log is kept aside and a new log started",
                  saved and len(asides) == 1 and kept_bytes == damaged
                  and calibration.log_state(log) == "materia"
                  and [e["fingerprint_sha256"] for e in calibration.read_log(log)] == ["y"]
                  and "kept as" in (note or ""), f"{saved} {note} {asides}")
        # N1: files that are not MaterIA's log, even when they are not JSON, are
        # left where they are: a YAML file, a run's screen log, a JSON file of
        # another shape that happens to be cut short.
        for name, text in (("calibration.yaml", "learning_rate: 0.001\n"),
                           ("materia.log", "Reading in.csv ...\nScoring\n"),
                           ("other.json", '{"learning_rate": 0.0')):
            other = os.path.join(project, name)
            with open(other, "w") as f:
                f.write(text)
            saved, note = calibration.write_entry(
                other, {"fingerprint_sha256": "y", "max_tokens_per_batch": 1})
            with open(other) as f:
                after = f.read()
            check(f"N1: {name} that is not MaterIA's log stays as it was",
                  not saved and after == text
                  and not [n for n in os.listdir(project)
                           if n.startswith(name + ".damaged")], f"{saved} {note}")
        screen = os.path.join(project, "screen.json")
        child = subprocess.run(
            [sys.executable, "-I", "-c",
             "import sys; sys.path.insert(0, %r); "
             "from materia_core import calibration as c; "
             "print(c.write_entry(%r, {'fingerprint_sha256': 'y'})[0])" % (ROOT, screen)],
            stdout=open(screen, "w"), stderr=subprocess.PIPE, text=True)
        with open(screen) as f:
            shown = f.read()
        check("N1: the file the run's screen output goes to is never replaced",
              shown.strip() == "False" and os.path.exists(screen)
              and not [n for n in os.listdir(project) if n.startswith("screen.json.")],
              shown + child.stderr[-300:])
        saved, note = calibration.write_entry(users_file, {"fingerprint_sha256": "z"})
        check("M1: the note for a file MaterIA did not write says what to do",
              not saved and "MATERIA_CALIBRATION_LOG" in note and "rename" in note,
              str(note))
    finally:
        shutil.rmtree(project, ignore_errors=True)


def test_excel_round_trip(folder):
    print("\n7. .xlsx in and .xlsx out")
    try:
        from openpyxl import Workbook
    except ImportError:
        print("  [SKIP] openpyxl is not installed")
        return
    path = os.path.join(folder, "x.xlsx")
    workbook = Workbook()
    sheet = workbook.active
    sheet.append(["ticker", "text"])
    sheet.append(["XOM", "Scope 1 greenhouse gas emissions fell by 12 percent."])
    sheet.append(["KO", "Recycled content reached 30 percent of packaging."])
    workbook.save(path)

    out = os.path.join(folder, "x_out.xlsx")
    run("lite", path, out, model_dir=MODEL_DIR, quiet=True,
        lookup_path=user_lookup(folder))
    table = tables.read_table(results(out))
    check("an .xlsx input is read", table.n_rows == 2)
    check("an .xlsx output is written with the full contract",
          table.columns[-55:] == FIXED_OUTPUT_COLUMNS)


def test_splitter(folder):
    print("\n8. the sentence splitter (the corpus splitter, ported)")
    from materia_core import splitter

    sentences = splitter.split_sentences_batch([
        "it is a good day, says Dr. Micheal. Yes. Indeed.",
        "Apple Inc. reported 3.5 million tonnes. J. Smith agreed! Did U.S. sites? Yes.",
    ])
    check("an abbreviation is not a sentence end",
          sentences[0] == ["it is a good day, says Dr. Micheal.", "Yes.", "Indeed."],
          str(sentences[0]))
    check("decimals, initials and 'U.S.' do not split; '!' and '?' do",
          sentences[1] == ["Apple Inc. reported 3.5 million tonnes.", "J. Smith agreed!",
                           "Did U.S. sites?", "Yes."], str(sentences[1]))
    check("row count of the returned list matches the input", len(sentences) == 2)
    check("bullets become sentence breaks",
          splitter.split_sentences("Targets: \u2022 cut waste \u2022 Recycle water")
          == ["Targets:", "cut waste", "Recycle water"])
    check("a line wrapped inside a sentence is joined, a line break before a "
          "capital is a break",
          splitter.split_sentences("We reduced our\nemissions.\nWater use fell")
          == ["We reduced our emissions.", "Water use fell"])
    check("mojibake is repaired before splitting",
          splitter.split_sentences("The company\u00e2\u20ac\u2122s target.")
          == ["The company\u2019s target."])

    empty = splitter.split_sentences_batch(["", None, "   "])
    check("blank input produces no sentences rather than crashing",
          empty == [[], [], []], str(empty))

    src = write_csv(os.path.join(folder, "p.csv"), ["firm_id", "ticker", "text"], [
        ["1", "XOM", "Emissions fell by 12 percent. Water withdrawal fell too. Flaring was cut."],
        ["2", "KO", ""],
        ["3", "AAPL", "Suppliers were audited. Customer data is encrypted."],
    ])
    out = os.path.join(folder, "p_sentences.csv")
    code = splitter.main([src, "-o", out, "--quiet"])
    check("materia-split exits 0", code == 0)
    table = tables.read_table(out)
    check("3 + 1 + 2 rows came out of 3 rows (a blank document keeps one row)",
          table.n_rows == 6, str(table.n_rows))
    check("the other columns are carried down onto every sentence",
          table.get("ticker") == ["XOM", "XOM", "XOM", "KO", "AAPL", "AAPL"])
    check("a document_index column records the input row",
          table.get("document_index") == ["0", "0", "0", "1", "2", "2"],
          str(table.get("document_index")))
    check("a sentence_index column records the position",
          table.get("sentence_index") == ["0", "1", "2", "0", "0", "1"],
          str(table.get("sentence_index")))

    resplit = os.path.join(folder, "p_resplit.csv")
    splitter.main([out, "-o", resplit, "--quiet"])
    again = tables.read_table(resplit)
    check("splitting a split file replaces the index columns, not duplicates them",
          again.columns == table.columns and again.n_rows == table.n_rows
          and again.get("sentence_index") == ["0"] * 6,
          str(again.columns))

    scored = os.path.join(folder, "p_scored.csv")
    summary = run("lite", out, scored, model_dir=MODEL_DIR, quiet=True,
                  lookup_path=user_lookup(folder))
    check("the splitter's output feeds the launcher directly",
          summary["rows_scored"] == 6)
    check("the split file no longer trips the length warning",
          summary["sentence_length_check"]["multi_sentence_rows"] == 0)


def test_split_sentences_flag(folder):
    print("\n8b. --split-sentences: split and score in one step, only when asked")
    src = write_csv(os.path.join(folder, "docs.csv"), ["firm_id", "ticker", "text"], [
        ["1", "XOM", "Emissions fell by 12 percent. Water withdrawal fell too. Flaring was cut."],
        ["2", "AAPL", "Suppliers were audited. Customer data is encrypted."],
    ])

    plain = run("lite", src, os.path.join(folder, "docs_plain.csv"),
                model_dir=MODEL_DIR, quiet=True, lookup_path=user_lookup(folder))
    check("without the flag each row is scored as it is (no quiet split)",
          plain["rows_scored"] == 2 and plain["split_sentences"] is None)

    out = os.path.join(folder, "docs_split.csv")
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True,
                  lookup_path=user_lookup(folder), split_sentences=True)
    table = tables.read_table(results(out))
    check("with the flag, one output row per sentence", table.n_rows == 5,
          str(table.n_rows))
    check("the summary keeps documents and sentences apart",
          summary["rows_in"] == 2 and summary["rows_scored"] == 5
          and summary["split_sentences"]["sentences_out"] == 5,
          str(summary["split_sentences"]))
    check("document_index and sentence_index sit before the industry and scores",
          table.columns[:6] == ["firm_id", "ticker", "text", "document_index",
                                "sentence_index", "sics"]
          and table.columns[-55:] == FIXED_OUTPUT_COLUMNS, str(table.columns[:6]))
    check("the industry join runs per sentence",
          table.get("materiality_status") == ["ok"] * 5)

    from materia_core import splitter
    split_path = os.path.join(folder, "docs_sentences.csv")
    splitter.main([src, "-o", split_path, "--quiet"])
    two_step_out = os.path.join(folder, "docs_two_step.csv")
    run("lite", split_path, two_step_out, model_dir=MODEL_DIR, quiet=True,
        lookup_path=user_lookup(folder))
    two_step = tables.read_table(results(two_step_out))
    check("one step and two steps (materia-split, then score) give the same file",
          two_step.columns == table.columns
          and two_step.get("score_GHG") == table.get("score_GHG"))
    check("the work folder is removed after a successful run",
          not os.path.exists(work_of(out)))

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        check("pyarrow installed (skipping the Parquet split test)", True)
        return
    pq_src = os.path.join(folder, "docs.parquet")
    pq.write_table(pa.table({
        "doc_id": pa.array([10, 11], type=pa.int32()),
        "ticker": ["XOM", "AAPL"],
        "text": ["Emissions fell. Water use fell.", "Data is encrypted."],
    }), pq_src)
    pq_out = os.path.join(folder, "docs_split_pq.parquet")
    run("lite", pq_src, pq_out, model_dir=MODEL_DIR, quiet=True,
        lookup_path=user_lookup(folder), split_sentences=True)
    result = pq.read_table(results(pq_out))
    check("Parquet: the user's column types survive the split",
          str(result.schema.field("doc_id").type) == "int32"
          and result.column("doc_id").to_pylist() == [10, 10, 11])
    check("Parquet: the two index columns are integers",
          str(result.schema.field("sentence_index").type) == "int64"
          and result.column("sentence_index").to_pylist() == [0, 1, 0])


def test_over_length_warning(folder):
    print("\n9. the over-length warning")
    from materia_core import length_check
    long_text = ("The company reduced emissions. " * 60)
    src = write_csv(os.path.join(folder, "long.csv"), ["ticker", "text"], [
        ["XOM", long_text],
        ["AAPL", "Suppliers were audited for labour conditions. Data is encrypted."],
    ])
    out = os.path.join(folder, "long_out.csv")
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True,
                  lookup_path=user_lookup(folder))
    report = summary["sentence_length_check"]

    check("multi-sentence rows are counted", report["multi_sentence_rows"] == 2,
          str(report["multi_sentence_rows"]))
    check("over-length rows are counted from the model's own tokenizer",
          report["over_length_rows"] >= 1, str(report))
    text = length_check.warning_text(report, src, "text")
    check("a warning is produced", text is not None)
    check("the warning names the splitter as a command line, not as prose",
          "materia-split" in text and "-o sentences.csv" in text)
    check("the warning also names the one-step flag", "--split-sentences" in text)
    check("the warning states the affected row counts", "2 (100%) contain two or more" in text)
    check("the warning does not call itself a finding", "finding" not in text)
    check("the run still produced a file (warn, do not refuse, do not split)",
          os.path.exists(results(out)) and summary["rows_scored"] == 2)
    check("row counts are untouched by the launcher",
          tables.read_table(results(out)).n_rows == 2)

    clean = length_check.inspect(["A single clean sentence about emissions."],
                                 None, max_len=256)
    check("clean input produces no warning",
          length_check.warning_text(clean, src, "text") is None)

    # An abbreviation-heavy file of real sentences: 1 row in 20 counted as multi-
    # sentence ("U.S." and "J.P." look like sentence endings) stays below 10%.
    rows = (["We expanded in the U.S. market this year."]
            + ["Water use fell at every site."] * 19)
    mostly_clean = length_check.inspect(rows, None, max_len=256)
    check("a few abbreviation rows do not trigger the warning",
          mostly_clean["multi_sentence_rows"] == 1
          and length_check.warning_text(mostly_clean, src, "text") is None)
    check("at 10% of rows the warning appears",
          length_check.warning_text(length_check.inspect(rows[:10], None, max_len=256),
                                    src, "text") is not None)
    report_long = dict(mostly_clean, over_length_rows=3, over_length_is_estimate=False)
    check("over-length rows below the threshold get a one-line note",
          length_check.warning_text(report_long, src, "text") is None
          and "3 rows are longer than 256 tokens"
          in length_check.over_length_note(report_long))


def test_hardware_guard():
    print("\n10. the two launchers are cross-aware")
    from materia_core import scoring, version

    hardware = scoring.describe_hardware()
    print(f"       this machine: gpu={hardware['gpu']} "
          f"name={hardware['name']} total={hardware['total_gb']:.1f} GB")

    original = version.MODEL_REGISTRY["large"]["min_gpu_gb"]
    version.MODEL_REGISTRY["large"]["min_gpu_gb"] = 999.0
    try:
        scoring.check_hardware("large")
        check("materia-large refuses a machine that is too small", False)
    except scoring.HardwareError as err:
        message = str(err)
        check("materia-large refuses a machine that is too small", True)
        check("it names materia-lite, which is published, as the other remedy",
              "materia-lite" in message
              and model_info("lite").get("status") == "released")
        check("it states how much memory is needed and how much exists",
              "999" in message and "GB" in message)
        check("it is not a CUDA traceback",
              "CUDA" not in message and "Traceback" not in message)
        check("it offers the processor, with --use-cpu and its speed",
              "--use-cpu" in message and "sentences an hour" in message)
        check("with --use-cpu a machine below the GPU floor uses the processor",
              scoring.check_hardware("large", use_cpu=True).get("use_cpu") is True)
    finally:
        version.MODEL_REGISTRY["large"]["min_gpu_gb"] = original

    # L3: the out-of-memory advice fits the model that ran out.
    class _Group:
        def scores(self, *a, **k):
            raise _torch_oom()

    def _torch_oom():
        torch = scoring._torch()
        return torch.cuda.OutOfMemoryError("simulated")

    for variant in ("lite", "large"):
        fake = scoring.MateriaScorer.__new__(scoring.MateriaScorer)
        fake.variant, fake.info = variant, model_info(variant)
        try:
            fake._score_with_oom_message(_Group(), ["x"], None, None)
            text = ""
        except scoring.HardwareError as err:
            text = str(err)
        check(f"L3: the GPU out-of-memory advice for materia-{variant} offers "
              f"--use-cpu" + (", not itself" if variant == "lite" else
                              " and materia-lite"),
              "--use-cpu" in text
              and (("materia-lite" in text) == (variant == "large")), text)

    check("the small model never refuses",
          scoring.check_hardware("lite") is not None)
    check("--use-cpu puts either model on the processor, even beside a GPU",
          scoring.check_hardware("lite", use_cpu=True).get("use_cpu") is True)


def test_column_collision(folder):
    print("\n11. a user file that already uses our column names")
    src = write_csv(os.path.join(folder, "col.csv"), ["sics", "model", "text"], [
        ["TC-HW", "my own notes", "Product take-back recovered e-waste."],
    ])
    out = os.path.join(folder, "col_out.csv")
    run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
    table = tables.read_table(results(out))
    check("the user's clashing column is kept, renamed",
          table.get("model_input") == ["my own notes"])
    check("our own column still holds the version stamp",
          table.get("model")[0] == _expected_stamp()["stamp"])
    check("the contract still holds", table.columns[-55:] == FIXED_OUTPUT_COLUMNS)


def test_allow_no_industry(folder):
    print("\n12. --allow-no-industry: scores only, when no row has an industry")
    src = write_csv(os.path.join(folder, "noind.csv"), ["text"], [
        ["Scope 1 emissions fell by a fifth."],
        ["The board approved a new anti-bribery policy."],
    ])
    out = os.path.join(folder, "noind_out.csv")
    try:
        run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
        stopped = False
    except UserError as err:
        stopped = "--allow-no-industry" in str(err)
    check("without the flag the run still stops, and names the flag", stopped)
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True,
                  allow_no_industry=True)
    table = tables.read_table(results(out))
    check("with the flag every row is written", table.n_rows == 2)
    check("every row is marked missing_sics",
          set(table.get("materiality_status")) == {"missing_sics"})
    check("the scores are filled in",
          float(table.get("score_GHG")[0]) > float(table.get("score_GHG")[1]))
    check("the manifest records the flag", summary["allow_no_industry"] is True)


def _parquet_input(folder, name="in.parquet"):
    import datetime
    import pyarrow as pa
    import pyarrow.parquet as pq
    texts = ["Scope 1 emissions fell by a fifth.",
             "We recalled one product after a safety complaint.",
             "Scope 1 emissions fell by a fifth.",
             None,
             "The board approved a new anti-bribery policy.",
             "Scope 1 emissions fell by a fifth."]
    n = len(texts)
    t = pa.table({
        "doc_id": pa.array(range(n), type=pa.int32()),
        "date": pa.array([datetime.date(2020, 1, 1 + i) for i in range(n)]),
        "is_company": pa.array([i % 2 == 0 for i in range(n)]),
        "sics": pa.array(["EM-EP", "CG-AA", "", None, "FN-CB", "XX-BAD"]),
        "transcript": pa.array(texts, type=pa.large_string()),
    })
    path = os.path.join(folder, name)
    pq.write_table(t, path, row_group_size=2)
    return path, texts


def test_parquet_round_trip(folder):
    print("\n13. Parquet in, Parquet out: types kept, duplicates scored once")
    try:
        import pyarrow.parquet as pq
    except ImportError:
        check("pyarrow installed (skipping the Parquet test)", True)
        return
    src, texts = _parquet_input(folder)
    out = os.path.join(folder, "pq_out.parquet")
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
    result = pq.read_table(results(out))
    check("every row is written, in input order",
          result.column("doc_id").to_pylist() == list(range(len(texts))))
    check("the user's column types survive",
          str(result.schema.field("date").type) == "date32[day]"
          and str(result.schema.field("is_company").type) == "bool"
          and str(result.schema.field("doc_id").type) == "int32")
    check("a missing sentence stays missing in the passthrough column",
          result.column("transcript").to_pylist()[3] is None)
    check("the 55 fixed columns close the file",
          result.column_names[-55:] == FIXED_OUTPUT_COLUMNS)
    ghg = result.column("score_GHG").to_pylist()
    check("a repeated sentence gets one identical score", ghg[0] == ghg[2] == ghg[5])
    check("the distinct-sentence count is reported",
          summary["distinct_sentences"] == 4, summary["distinct_sentences"])
    status = result.column("materiality_status").to_pylist()
    check("the three status paths hold in Parquet too",
          status[0] == "ok" and status[2] == "missing_sics"
          and status[5] == "invalid_sics:XX-BAD", status)

    # The same rows through CSV give the same scores.
    csv_out = os.path.join(folder, "pq_out_as_csv.csv")
    run("lite", src, csv_out, model_dir=MODEL_DIR, quiet=True)
    as_csv = tables.read_table(results(csv_out))
    check("Parquet in, CSV out: same scores",
          [round(float(v), 6) for v in as_csv.get("score_GHG")] == ghg)


def test_checkpoints_and_resume(folder):
    print("\n14. checkpoints: an interrupted run resumes, a stale folder is refused")
    # Patch the class `run` itself calls. test_dependencies re-imports materia_core,
    # so under pytest a fresh `from materia_core import scoring` can be a different
    # module object from the one `run` was bound to.
    scorer_class = run.__globals__["MateriaScorer"]
    src = write_csv(os.path.join(folder, "resume.csv"), ["sics", "text"], [
        ["EM-EP", "Scope 1 emissions fell by a fifth."],
        ["CG-AA", "We recalled one product after a safety complaint."],
        ["FN-CB", "The board approved a new anti-bribery policy."],
        ["EM-EP", "Water withdrawals in stressed basins rose."],
        ["EM-EP", "Scope 1 emissions fell by a fifth."],
    ])
    whole = os.path.join(folder, "resume_whole.csv")
    run("lite", src, whole, model_dir=MODEL_DIR, quiet=True)

    out = os.path.join(folder, "resume_out.csv")
    work = work_of(out)
    original = scorer_class.score_group
    calls = {"n": 0}

    def dies_on_second_chunk(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 2:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    scorer_class.score_group = dies_on_second_chunk
    try:
        run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=2)
        interrupted = False
    except KeyboardInterrupt:
        interrupted = True
    finally:
        scorer_class.score_group = original
    check("the interrupted run leaves no output file and no .partial",
          interrupted and not os.path.exists(results(out))
          and not os.path.exists(results(out) + ".partial"))
    check("it leaves its first checkpoint behind",
          len([f for f in os.listdir(work) if f.endswith(".materia-done")]) == 1)

    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=2)
    check("the rerun resumes", summary["resumed"] is True)
    check("and removes the work folder once the file is written",
          not os.path.exists(work))
    a = [float(v) for v in tables.read_table(results(out)).get("score_GHG")]
    b = [float(v) for v in tables.read_table(results(whole)).get("score_GHG")]
    # Within 0.01 of a single pass with other settings: on a GPU, half-precision
    # arithmetic depends on how the sentences were batched, and the checkpoint
    # size changes the batches.
    check("chunked + resumed scores match a single pass",
          max(abs(x - y) for x, y in zip(a, b)) < 0.01)
    same = run("lite", src, os.path.join(folder, "resume_same.csv"),
               model_dir=MODEL_DIR, quiet=True, chunk_rows=2)
    c = [float(v) for v in tables.read_table(same["output"]).get("score_GHG")]
    check("an interrupted and resumed run equals an uninterrupted one with the "
          "same settings, exactly", a == c, f"{a} vs {c}")

    run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=2,
        keep_work=True)
    check("--keep-work keeps the folder", os.path.isdir(work))
    again = run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=3)
    check("a kept work folder is reused by sentence, whatever the checkpoint size",
          again["sentences_reused"] == {"ALL": again["distinct_sentences"]},
          str(again["sentences_reused"]))
    shutil.rmtree(work, ignore_errors=True)


def test_calibration_log(folder):
    print("\n15. batch-size calibration: measured once, used only on matching hardware")
    import hashlib
    import torch
    if not torch.cuda.is_available():
        check("no GPU here: calibration does not apply (skipped)", True)
        return
    log = os.path.join(folder, "calibration.json")
    saved = os.environ.get("MATERIA_CALIBRATION_LOG")
    os.environ["MATERIA_CALIBRATION_LOG"] = log
    src = write_csv(os.path.join(folder, "cal.csv"), ["sics", "text"], [
        ["EM-EP", "Scope 1 emissions fell by a fifth."],
        ["FN-CB", "The board approved a new anti-bribery policy."],
    ])
    out = os.path.join(folder, "cal_out.csv")
    try:
        first = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)["batch_plan"]
        check("a small input on an uncalibrated machine uses the default, writes "
              "nothing", first["source"].startswith("default")
              and not os.path.exists(log), first["source"])

        forced = run("lite", src, out, model_dir=MODEL_DIR, quiet=True,
                     recalibrate=True)["batch_plan"]
        with open(log, encoding="utf-8") as f:
            entries = json.load(f)["entries"]
        check("--recalibrate measures and writes one log entry",
              forced["source"] == "calibrated now" and len(entries) == 1)
        check("the entry records the probe and the fingerprint",
              entries[0]["probe"] and entries[0]["fingerprint"]["gpu"])

        again = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)["batch_plan"]
        check("the next run reads the log instead of measuring",
              again["source"] == "calibration log"
              and again["max_tokens_per_batch"] == forced["max_tokens_per_batch"])

        # The same log carried to a different machine: a consistent fingerprint
        # and hash, for hardware that is not this one.
        other = dict(entries[0])
        other["fingerprint"] = dict(other["fingerprint"], gpu="Some Other GPU",
                                    gpu_memory_bytes=1)
        other["fingerprint_sha256"] = hashlib.sha256(json.dumps(
            other["fingerprint"], sort_keys=True).encode()).hexdigest()
        with open(log, "w", encoding="utf-8") as f:
            json.dump({"format": 1, "entries": [other]}, f)
        moved = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)["batch_plan"]
        check("a log from other hardware is not used here",
              moved["source"] != "calibration log", moved["source"])

        manual = run("lite", src, out, model_dir=MODEL_DIR, quiet=True,
                     batch_size=7)["batch_plan"]
        check("--batch-size overrides the log",
              manual["source"] == "--batch-size" and manual["max_batch"] == 7)
    finally:
        if saved is None:
            os.environ.pop("MATERIA_CALIBRATION_LOG", None)
        else:
            os.environ["MATERIA_CALIBRATION_LOG"] = saved


# ---------------------------------------------------------------------------
# Audit round 1 (2026-11-28): ways a run could delete or replace a user's files,
# or finish with wrong scores. Each test reproduces the reported case.
# ---------------------------------------------------------------------------
def _safety_input(folder, name="in.csv", rows=None):
    rows = rows or [
        ["EM-EP", "Scope 1 emissions fell by a fifth."],
        ["FN-CB", "The board met four times."],
        ["FB-NB", "Water withdrawals in stressed basins rose."],
    ]
    return write_csv(os.path.join(folder, name), ["sics", "text"], rows)


def _refused(call, *needles):
    try:
        call()
    except UserError as err:
        return all(n in str(err) for n in needles), str(err)
    except Exception as err:   # a traceback is a bug
        return False, f"{type(err).__name__}: {err}"
    return False, "it ran"


def test_audit_work_folder(folder):
    print("\n16. audit A1/A3/A4/E1/E2: the work folder")
    from materia_core import workfolder
    base = os.path.join(folder, "wf")
    os.makedirs(base)
    src = _safety_input(base)

    # A1: --work-dir is the output folder.
    out = os.path.join(base, "scored.csv")
    ok, msg = _refused(lambda: run("lite", src, out, model_dir=MODEL_DIR, quiet=True,
                                   work_dir=out_folder(out)), "overlap")
    check("A1: a work folder equal to the output folder is refused", ok, msg)
    # A1: the Slurm habit, -o $TMPDIR/out.csv --work-dir $TMPDIR (holding the input).
    ok, msg = _refused(lambda: run("lite", src, os.path.join(base, "out.csv"),
                                   model_dir=MODEL_DIR, quiet=True, work_dir=base),
                       "overlap")
    check("A1: a work folder holding the output folder is refused", ok, msg)
    check("A1: ... and the input file is still there", os.path.isfile(src))

    # A1 again, with a work folder that contains the input but not the output.
    tmpdir = os.path.join(base, "tmpdir")
    os.makedirs(tmpdir)
    inner = _safety_input(tmpdir, "data.csv")
    ok, msg = _refused(lambda: run("lite", inner, os.path.join(base, "o2.csv"),
                                   model_dir=MODEL_DIR, quiet=True, work_dir=tmpdir),
                       "contains your file")
    check("A1: a work folder that holds the input file is refused", ok, msg)

    # A3: a user's empty work folder is used and left in place.
    empty = os.path.join(base, "empty_scratch")
    os.makedirs(empty)
    run("lite", src, os.path.join(base, "o3.csv"), model_dir=MODEL_DIR, quiet=True,
        work_dir=empty)
    check("A3: a user's empty work folder survives the run, emptied",
          os.path.isdir(empty) and os.listdir(empty) == [])

    # A4: a populated folder MaterIA did not create.
    foreign = os.path.join(base, "foreign")
    os.makedirs(foreign)
    with open(os.path.join(foreign, "thesis.docx"), "w") as f:
        f.write("mine")
    with open(os.path.join(foreign, "sentences.csv"), "w") as f:
        f.write("mine too")
    ok, msg = _refused(lambda: run("lite", src, os.path.join(base, "o4.csv"),
                                   model_dir=MODEL_DIR, quiet=True, work_dir=foreign),
                       "did not write")
    check("A4: a folder of the user's files is refused as such", ok, msg)
    check("A4: ... without calling it a half-finished run or advising deletion",
          "half-finished" not in msg and "Delete the folder" not in msg)
    check("A4: ... and every file in it, including one with MaterIA's name, is kept",
          sorted(os.listdir(foreign)) == ["sentences.csv", "thesis.docx"])

    # E1: a live lock (this process's parent stands in for the other job).
    busy = work_of(os.path.join(base, "o5.csv"))
    stamp_holder = workfolder.WorkFolder(busy, {"x": 1}, os.path.join(base, "o5"))
    stamp_holder.open()
    import json as _json
    import socket as _socket
    with open(os.path.join(busy, workfolder.LOCK), "w") as f:
        _json.dump({"host": _socket.gethostname(), "pid": os.getppid(),
                    "started": "now", "token": "other"}, f)
    stamp_holder._lock.token = None        # the lock now belongs to "the other job"
    stamp_holder._lock._stop.set()
    ok, msg = _refused(lambda: run("lite", src, os.path.join(base, "o5.csv"),
                                   model_dir=MODEL_DIR, quiet=True),
                       "using the work folder", "right now")
    check("E1: a second run on a live work folder stops with a message", ok, msg)
    check("E1: ... and leaves the other run's folder alone",
          os.path.isfile(os.path.join(busy, workfolder.LOCK)))
    # The same lock, from a process that has ended, is taken over.
    with open(os.path.join(busy, workfolder.LOCK), "w") as f:
        _json.dump({"host": _socket.gethostname(), "pid": 2 ** 22 + 12345,
                    "started": "then", "token": "gone"}, f)
    for name in (workfolder.STAMP, workfolder.STAMP_COPY):
        os.remove(os.path.join(busy, name))           # stamps of the fake run
    summary = run("lite", src, os.path.join(base, "o5.csv"), model_dir=MODEL_DIR,
                  quiet=True)
    # The stamp that said who created the folder was removed above, so the folder
    # counts as one MaterIA did not create: it is emptied and kept (A3).
    check("E1: a lock left by an ended process is taken over",
          summary["rows_scored"] == 3 and os.listdir(busy) == [])

    # E2: $SCRATCH unset turns the README's line into --work-dir /materia_work.
    ok, msg = _refused(lambda: run("lite", src, os.path.join(base, "o6.csv"),
                                   model_dir=MODEL_DIR, quiet=True,
                                   work_dir="/proc/materia_work"),
                       "cannot create the work folder")
    check("E2: an unwritable --work-dir gives a message, not a traceback", ok, msg)


def test_audit_input_collisions(folder):
    print("\n17. audit B1: the input reached through another name")
    base = os.path.join(folder, "b1")
    real = os.path.join(base, "gpfs", "project")
    inside = f"scored_{_label()}"
    os.makedirs(os.path.join(real, inside))
    src = _safety_input(os.path.join(real, inside), "scored.csv")
    with open(src, "rb") as f:
        original = f.read()
    link = os.path.join(base, "home_project")
    os.symlink(real, link)
    ok, msg = _refused(lambda: run("lite", src, os.path.join(link, "scored.csv"),
                                   model_dir=MODEL_DIR, quiet=True), "inside the output")
    check("B1: an output that is the input through a symlinked folder is refused",
          ok, msg)
    # A hard link to the input in the output folder's place.
    hard = results(os.path.join(base, "res.csv"))
    os.makedirs(os.path.dirname(hard))
    os.link(src, hard)
    ok, msg = _refused(lambda: run("lite", src, os.path.join(base, "res.csv"),
                                   model_dir=MODEL_DIR, quiet=True), "inside the output")
    check("B1: an output that is a hard link to the input is refused", ok, msg)
    from materia_core import splitter
    code = splitter.main([src, "-o", os.path.join(link, inside, "scored.csv"),
                          "--quiet"])
    with open(src, "rb") as f:
        check("B1: materia-split refuses the same file through a symlink, and the "
              "documents are unchanged", code == 2 and f.read() == original)


def test_audit_checkpoints(folder):
    print("\n18. audit C1/C2: checkpoints and the input under the run")
    base = os.path.join(folder, "c1")
    os.makedirs(base)
    rows = [["EM-EP", f"Sentence number {i} is about emissions."] for i in range(9)]
    src = _safety_input(base, rows=rows)
    whole = run("lite", src, os.path.join(base, "whole.csv"), model_dir=MODEL_DIR,
                quiet=True)
    reference = tables.read_table(whole["output"]).get("score_GHG")

    scorer_class = run.__globals__["MateriaScorer"]
    original = scorer_class.score_group
    calls = {"n": 0}

    def dies_on_third(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == 3:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    out = os.path.join(base, "c1.csv")
    scorer_class.score_group = dies_on_third
    try:
        run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=3)
    except KeyboardInterrupt:
        pass
    finally:
        scorer_class.score_group = original
    work = work_of(out)
    for name in os.listdir(work):
        if name.endswith(".materia-scores"):
            os.remove(os.path.join(work, name))     # "free quota", keep the markers
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=3)
    got = tables.read_table(summary["output"]).get("score_GHG")
    check("C1: deleted score files are rescored, not read back as zeros",
          all(abs(float(a) - float(b)) < 0.01 for a, b in zip(got, reference))
          and min(float(v) for v in got) > 0, str(got[:3]))

    # C2: the input is re-saved with two rows swapped while the GPU works.
    src2 = _safety_input(base, "c2.csv")
    swapped = [["sics", "text"], ["EM-EP", "Scope 1 emissions fell by a fifth."],
               ["FB-NB", "Water withdrawals in stressed basins rose."],
               ["FN-CB", "The board met four times."]]

    def edits_the_file(self, *args, **kwargs):
        result = original(self, *args, **kwargs)
        stat = os.stat(src2)
        write_csv(src2, swapped[0], swapped[1:])
        os.utime(src2, ns=(stat.st_atime_ns, stat.st_mtime_ns))   # hide the edit
        return result

    out2 = os.path.join(base, "c2_out.csv")
    scorer_class.score_group = edits_the_file
    try:
        ok, msg = _refused(lambda: run("lite", src2, out2, model_dir=MODEL_DIR,
                                       quiet=True), "changed while it was being scored")
    finally:
        scorer_class.score_group = original
    check("C2: swapped rows are caught even when the file's date is unchanged", ok, msg)
    check("C2: ... and no results were written", not os.path.exists(results(out2)))


def test_audit_publishing(folder):
    print("\n19. audit D1/D3: results and manifest are replaced together")
    base = os.path.join(folder, "d1")
    os.makedirs(base)
    src = _safety_input(base)
    out = os.path.join(base, "scored.csv")
    first = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
    with open(first["output"], "rb") as f:
        old_results = f.read()
    with open(first["manifest"], "rb") as f:
        old_manifest = f.read()
    manifest = json.loads(old_manifest)
    check("D1: the manifest records the results file's size and SHA-256",
          manifest["results_file"]["bytes"] == len(old_results)
          and manifest["results_file"]["sha256"]
          == __import__("hashlib").sha256(old_results).hexdigest())

    # Disk full while the new results are written.
    src_more = _safety_input(base, "in.csv", rows=[["EM-EP", "Emissions rose."]] * 5)
    sink_class = tables.TableSink
    real_write = sink_class.write

    def disk_full(self, *args, **kwargs):
        raise OSError(28, "No space left on device")

    sink_class.write = disk_full
    try:
        ok, msg = _refused(lambda: run("lite", src_more, out, model_dir=MODEL_DIR,
                                       quiet=True), "No space left", "still there")
    finally:
        sink_class.write = real_write
    check("D1: a full disk stops with a message", ok, msg)
    with open(first["output"], "rb") as f1, open(first["manifest"], "rb") as f2:
        check("D1: ... the old results and their manifest are untouched",
              f1.read() == old_results and f2.read() == old_manifest)
    check("D1: ... no staging folder is left", not any(
        n.startswith(f".scored_{_label()}.materia") for n in os.listdir(base)))
    check("D1: ... and the work folder is kept", os.path.isdir(work_of(out)))
    again = run("lite", src_more, out, model_dir=MODEL_DIR, quiet=True)
    check("D1: the rerun resumes and writes the new pair",
          again["resumed"] and again["rows_scored"] == 5
          and json.load(open(again["manifest"]))["rows_scored"] == 5)

    # Killed between the two renames: the old pair is set aside, the new one absent.
    out_dir = out_folder(out)
    stem = os.path.basename(out_dir)
    os.rename(out_dir, os.path.join(base, f".{stem}.materia-old"))
    os.makedirs(os.path.join(base, f".{stem}.materia-new"))
    with open(os.path.join(base, f".{stem}.materia-new", f"{stem}.csv.partial"), "w") as f:
        f.write("half")
    after = run("lite", src_more, out, model_dir=MODEL_DIR, quiet=True)
    check("D1: an interrupted replacement is recovered on the next run",
          os.path.isfile(after["output"]) and not any(
              n.startswith(f".scored_{_label()}.materia") for n in os.listdir(base)))

    # D3: -o scored.csv, then -o scored.tsv, into the same folder.
    ok, msg = _refused(lambda: run("lite", src, os.path.join(base, "scored.tsv"),
                                   model_dir=MODEL_DIR, quiet=True), "other files")
    check("D3: a second results file in a used output folder is refused", ok, msg)
    check("D3: ... and the folder still holds exactly one pair",
          sorted(os.listdir(out_dir)) == [f"{stem}.csv", f"{stem}.manifest.json"])


def test_audit_reading(folder):
    print("\n20. audit C3/E3: how the input is read")
    base = os.path.join(folder, "c3")
    os.makedirs(base)
    path = os.path.join(base, "mixed.csv")
    with open(path, "wb") as f:
        f.write("sics,text\n".encode())
        f.write("FN-CB,Zürich café opened a branch.\n".encode("utf-8"))
        f.write(b"FN-CB,M\xfcnchen staff were trained.\n")
    summary = run("lite", path, os.path.join(base, "mixed_out.csv"),
                  model_dir=MODEL_DIR, quiet=True)
    texts = tables.read_table(summary["output"]).get("text")
    check("C3: one stray Latin-1 byte does not turn the UTF-8 rows into mojibake",
          texts == ["Zürich café opened a branch.", "München staff were trained."],
          str(texts))
    report = summary["input_reading"]["encoding"]
    check("C3: the repaired line is reported in the manifest",
          report["repaired_bytes"] == 1 and report["repaired_lines"] == [3], str(report))
    try:
        from openpyxl import Workbook
    except ImportError:
        print("  [SKIP] openpyxl is not installed")
        return
    book = Workbook()
    book.active.title = "Sentences"
    book.active.append(["sics", "text"])
    book.active.append(["FN-CB", "The bank disclosed financed emissions."])
    book.create_sheet("Notes").append(["not", "read"])
    xlsx = os.path.join(base, "two_sheets.xlsx")
    book.save(xlsx)
    summary = run("lite", xlsx, os.path.join(base, "two_out.csv"), model_dir=MODEL_DIR,
                  quiet=True)
    check("E3: the skipped worksheets are named in the manifest",
          summary["input_reading"]["excel_sheet_read"] == "Sentences"
          and summary["input_reading"]["excel_sheets_skipped"] == ["Notes"])


def _interrupt_after(calls_before_death, fn):
    """Run fn() with the scorer dying on its n-th batch group; swallow the stop."""
    scorer_class = run.__globals__["MateriaScorer"]
    original = scorer_class.score_group
    calls = {"n": 0}

    def dies(self, *args, **kwargs):
        calls["n"] += 1
        if calls["n"] == calls_before_death:
            raise KeyboardInterrupt
        return original(self, *args, **kwargs)

    scorer_class.score_group = dies
    try:
        fn()
    except KeyboardInterrupt:
        pass
    finally:
        scorer_class.score_group = original


def _segment_hashes(work, seg):
    import numpy as np
    path = os.path.join(work, f"seg_ALL_{seg:05d}.materia-hash")
    return {bytes(row) for row in np.fromfile(path, dtype="<u8").reshape(-1, 2)
            .view(np.uint8).reshape(-1, 16)}


def _hash_of(text):
    import hashlib
    return hashlib.blake2b(text.encode("utf-8"), digest_size=16).digest()


def test_edit_tolerance(folder):
    print("\n21. hand edits: checkpoints, the input between attempts, file names")
    from materia_core import workfolder
    base = os.path.join(folder, "edits")
    os.makedirs(base)
    texts = [f"Sentence {i} reports {'water' if i % 2 else 'emissions'} data for "
             f"site {i}." for i in range(9)]
    src = _safety_input(base, rows=[["EM-EP", t] for t in texts])
    out = os.path.join(base, "e.csv")
    work = work_of(out)
    _interrupt_after(3, lambda: run("lite", src, out, model_dir=MODEL_DIR,
                                    quiet=True, chunk_rows=3))
    names = os.listdir(work)
    check("every file in the work folder has a MaterIA-only extension, or is the "
          "README", all(workfolder.is_own(n) for n in names)
          and workfolder.README_NAME in names
          and not any(n.endswith((".csv", ".json", ".npy", ".txt"))
                      for n in names if n != workfolder.README_NAME), str(names))
    check("two segments were stored before the stop",
          len([n for n in names if n.endswith(".materia-done")]) == 2)

    kept = _segment_hashes(work, 1)
    # A user opens files in an editor: the survey record is overwritten, the stamp
    # is deleted, and one score file is changed.
    with open(os.path.join(work, "survey.materia"), "w") as f:
        f.write("edited")
    os.remove(os.path.join(work, workfolder.STAMP))
    with open(os.path.join(work, "seg_ALL_00000.materia-scores"), "r+b") as f:
        f.write(b"\x00" * 8)
    # ... and edits the input: one row deleted, one sentence reworded, one added.
    new_texts = texts[1:4] + ["A reworded sentence about water."] + texts[5:] + [
        "A new sentence about the board."]
    _safety_input(base, rows=[["EM-EP", t] for t in new_texts])
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=3)
    expected_reuse = len(kept & {_hash_of(t) for t in new_texts})
    check("after hand edits the run completes, and reuses exactly the intact "
          "segment's sentences that are still in the input",
          summary["sentences_reused"] == {"ALL": expected_reuse}
          and expected_reuse > 0, f"{summary['sentences_reused']} vs {expected_reuse}")
    fresh = run("lite", src, os.path.join(base, "fresh.csv"), model_dir=MODEL_DIR,
                quiet=True, chunk_rows=3)
    a = tables.read_table(summary["output"])
    b = tables.read_table(fresh["output"])
    check("the edited input's rows are all scored, in the input's order",
          a.get("text") == new_texts)
    check("reused scores agree with a fresh run within 0.01",
          max(abs(float(x) - float(y)) for x, y in
              zip(a.get("score_WWM"), b.get("score_WWM"))) < 0.01)

    check("a run on an edited input says it is not an exact repeat, and why",
          summary["repeat"]["exact"] is False
          and any("another version of the input" in r
                  for r in summary["repeat"]["reasons"]), str(summary["repeat"]))

    # Exact repeats: the same settings, with --batch-size, interrupted or not.
    rsrc = _safety_input(base, "rep.csv", rows=[["EM-EP", t] for t in texts])
    r_out = os.path.join(base, "rep_out.csv")
    _interrupt_after(2, lambda: run("lite", rsrc, r_out, model_dir=MODEL_DIR,
                                    quiet=True, chunk_rows=3, batch_size=4))
    resumed = run("lite", rsrc, r_out, model_dir=MODEL_DIR, quiet=True, chunk_rows=3,
                  batch_size=4)
    straight = run("lite", rsrc, os.path.join(base, "rep_straight.csv"),
                   model_dir=MODEL_DIR, quiet=True, chunk_rows=3, batch_size=4)
    check("with --batch-size, a resumed run is an exact repeat, and says so",
          resumed["repeat"]["exact"] and straight["repeat"]["exact"]
          and "--batch-size 4" in resumed["repeat"]["advice"]
          and tables.read_table(resumed["output"]).get("score_GHG")
          == tables.read_table(straight["output"]).get("score_GHG"),
          str(resumed["repeat"]))
    check("without --batch-size the run says to choose one for an exact repeat",
          fresh["repeat"]["exact"] is False
          and "--batch-size" in fresh["repeat"]["advice"])

    # The split file of --split-sentences, opened and re-saved by an editor.
    docs = _safety_input(base, "docs.csv", rows=[
        ["EM-EP", "Emissions fell. Water use fell. Waste rose."],
        ["FN-CB", "The bank lent more. Fraud fell."]])
    out2 = os.path.join(base, "docs_out.csv")
    _interrupt_after(2, lambda: run("lite", docs, out2, model_dir=MODEL_DIR,
                                    quiet=True, chunk_rows=2, split_sentences=True))
    split_file = os.path.join(work_of(out2), "split_sentences.materia-split")
    with open(split_file, "a", encoding="utf-8") as f:
        f.write("\n")
    split = run("lite", docs, out2, model_dir=MODEL_DIR, quiet=True, chunk_rows=2,
                split_sentences=True)
    check("an edited split file is made again, and the stored scores are reused",
          split["rows_scored"] == 5 and split["sentences_reused"]["ALL"] == 2,
          str(split["sentences_reused"]))


def test_locks(folder):
    print("\n22. audit rounds 2-3 (G1-G4, I1-I4): locks and the encoding count")
    import json as _json
    import socket as _socket
    import threading
    import time as _time
    # The module `run` itself uses: test_dependencies re-imports materia_core, so
    # under pytest a fresh import can be a different module object.
    workfolder = run.__globals__["workfolder"]
    base = os.path.join(folder, "locks")
    os.makedirs(base)
    here = _socket.gethostname()

    def plant(path, holder, age=0.0):
        with open(path, "w") as f:
            _json.dump(holder, f)
        if age:
            t = _time.time() - age
            os.utime(path, (t, t))

    def lock_at(name):
        return workfolder.RunLock(os.path.join(base, name),
                                  os.path.join(base, name + ".probe"),
                                  lambda h: "IN USE")

    # G1: a paused run (Ctrl-Z) on this computer, silent for longer than the
    # stale limit, keeps its lock: its process still exists.
    plant(os.path.join(base, "g1.lock"), {"host": here, "pid": os.getppid(),
                                          "token": "paused"}, age=10 * workfolder.STALE_SECONDS)
    ok, msg = _refused(lambda: lock_at("g1.lock").acquire(), "IN USE")
    check("G1: a paused run on this computer keeps its lock, however old", ok, msg)

    # G3: the lock of this same batch job, left on another node before a requeue,
    # is taken over at once.
    saved = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_RESTART_COUNT")}
    os.environ["SLURM_JOB_ID"] = "4242"
    os.environ["SLURM_RESTART_COUNT"] = "1"
    try:
        plant(os.path.join(base, "g3.lock"), {"host": "node-17", "pid": 99,
                                              "job": "SLURM_JOB_ID=4242", "restart": 0,
                                              "token": "old"})
        started = _time.time()
        lock = lock_at("g3.lock")
        lock.acquire()
        check("G3: a requeued job takes over its own lock from another node at once",
              lock.token is not None and _time.time() - started < 2)
        lock.release()
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    # G3: another computer's fresh lock is waited for; taken over if it goes
    # quiet, refused if its heartbeat shows the run is alive.
    stale, poll = workfolder.STALE_SECONDS, workfolder.POLL_SECONDS
    workfolder.STALE_SECONDS, workfolder.POLL_SECONDS = 2, 0.2
    try:
        plant(os.path.join(base, "quiet.lock"), {"host": "node-3", "pid": 7,
                                                 "token": "quiet"})
        lock = lock_at("quiet.lock")
        lock.acquire()
        check("G3: a quiet lock from another computer is taken over after the wait",
              lock.token is not None)
        lock.release()
        live = os.path.join(base, "live.lock")
        plant(live, {"host": "node-4", "pid": 8, "token": "live"})
        stop = threading.Event()

        def heartbeat():
            while not stop.wait(0.3):
                os.utime(live, None)

        beat = threading.Thread(target=heartbeat, daemon=True)
        beat.start()
        try:
            ok, msg = _refused(lambda: lock_at("live.lock").acquire(), "IN USE")
        finally:
            stop.set()
            beat.join()
        check("G3: a lock whose heartbeat continues is refused after the wait", ok, msg)

        # I1: two tasks of one job (srun on --nodes=2) share the job number and
        # the requeue count. The sibling's live lock is waited for and refused,
        # never taken over as if it were a requeued instance.
        saved = {k: os.environ.get(k) for k in ("SLURM_JOB_ID", "SLURM_RESTART_COUNT")}
        os.environ["SLURM_JOB_ID"] = "5151"
        os.environ.pop("SLURM_RESTART_COUNT", None)
        sib = os.path.join(base, "sibling.lock")
        plant(sib, {"host": "node-8", "pid": 9, "job": "SLURM_JOB_ID=5151",
                    "restart": 0, "token": "sibling"})
        stop = threading.Event()

        def sibling_beat():
            while not stop.wait(0.3):
                os.utime(sib, None)

        beat = threading.Thread(target=sibling_beat, daemon=True)
        beat.start()
        try:
            ok, msg = _refused(lambda: lock_at("sibling.lock").acquire(),
                               "IN USE", "same batch job", "--ntasks=1", sib)
        finally:
            stop.set()
            beat.join()
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v
        check("I1: a live sibling task of the same job is refused, not taken over",
              ok, msg)
    finally:
        workfolder.STALE_SECONDS, workfolder.POLL_SECONDS = stale, poll

    # I4: a run was killed and its process number was given to another Python
    # process. The start time tells them apart, so the lock is taken over; the
    # real holder (same number, same start time) keeps it.
    alive = os.getppid()
    plant(os.path.join(base, "reused.lock"),
          {"host": here, "pid": alive, "process_start": "another-boot:1",
           "token": "killed"})
    lock = lock_at("reused.lock")
    try:
        lock.acquire()
        taken = lock.token is not None
    except workfolder.UserError as err:
        taken = str(err)
    check("I4: a lock whose process number was reused is taken over", taken is True,
          str(taken))
    lock.release()
    start = workfolder._process_start(alive)
    plant(os.path.join(base, "same.lock"),
          {"host": here, "pid": alive, "process_start": start, "token": "running"})
    ok, msg = _refused(lambda: lock_at("same.lock").acquire(), "IN USE",
                       "delete the lock file")
    check("I4: the real holder keeps its lock, and the message names the lock file",
          ok and start is not None, msg)

    # I2: an output folder the user cannot write to gives a message, not a
    # traceback.
    locked = os.path.join(base, "readonly")
    os.makedirs(locked)
    os.chmod(locked, 0o555)
    src_ro = _safety_input(base, "ro.csv")
    try:
        if os.access(locked, os.W_OK):          # running as root: cannot test
            ok, msg = True, "skipped (root)"
        else:
            ok, msg = _refused(lambda: run("lite", src_ro, os.path.join(locked, "o.csv"),
                                           model_dir=MODEL_DIR, quiet=True),
                               "cannot write", "Nothing was changed")
    finally:
        os.chmod(locked, 0o755)
    check("I2: an unwritable output folder gives a plain message", ok, msg)

    # J1: a read-only shared folder still holds the lock of a killed run. The lock
    # is judged dead, but it cannot be moved aside: a message, not a traceback.
    shared = os.path.join(base, "shared")
    os.makedirs(shared)
    plant(os.path.join(shared, ".s_MaterIA-Lite-v1.0.0.materia-lock"),
          {"host": here, "pid": 2 ** 22 + 1, "token": "killed"})
    os.chmod(shared, 0o555)
    try:
        if os.access(shared, os.W_OK):
            ok, msg = True, "skipped (root)"
        else:
            ok, msg = _refused(lambda: run("lite", src_ro, os.path.join(shared, "s.csv"),
                                           model_dir=MODEL_DIR, quiet=True),
                               "cannot write", "Nothing was changed")
    finally:
        os.chmod(shared, 0o755)
    check("J1: a dead lock in a read-only folder gives a plain message", ok, msg)

    # I3: the disk is full when the lock is created.
    import errno as _errno
    real_open = workfolder.os.open

    def full_open(path, *a, **k):
        if str(path).endswith("full.lock"):
            raise OSError(_errno.ENOSPC, "No space left on device", path)
        return real_open(path, *a, **k)

    workfolder.os.open = full_open
    try:
        ok, msg = _refused(lambda: lock_at("full.lock").acquire(), "disk or your quota")
    finally:
        workfolder.os.open = real_open
    check("I3: a full disk at the lock gives a plain message", ok, msg)

    # A run stopped while writing its first stamp leaves stamp.materia.tmp; the
    # next run treats the folder as its own, not as the user's.
    half = os.path.join(base, "half.work")
    os.makedirs(half)
    open(os.path.join(half, "stamp.materia.tmp"), "w").close()
    wf = workfolder.WorkFolder(half, {"k": 1}, os.path.join(base, "half_out"))
    try:
        wf.open()
        ok, msg = True, ""
    except workfolder.UserError as err:
        ok, msg = False, str(err)
    finally:
        wf.release()
    check("a half-written first stamp does not make the folder foreign", ok, msg)

    # G2: a second copy of a job finds the first one's output lock and stops
    # before it touches the first job's half-written results.
    src = _safety_input(base)
    out = os.path.join(base, "g2.csv")
    folder_name = os.path.basename(out_folder(out))
    staging = os.path.join(base, f".{folder_name}.materia-new")
    os.makedirs(staging)
    partial = os.path.join(staging, f"{folder_name}.csv.partial")
    with open(partial, "w") as f:
        f.write("being written by the first job")
    plant(os.path.join(base, f".{folder_name}.materia-lock"),
          {"host": here, "pid": os.getppid(), "token": "first-job"})
    ok, msg = _refused(lambda: run("lite", src, out, model_dir=MODEL_DIR, quiet=True),
                       "writing its results")
    check("G2: the copy stops on the output folder's lock", ok, msg)
    check("G2: ... and leaves the first job's half-written results alone",
          os.path.isfile(partial))
    os.remove(os.path.join(base, f".{folder_name}.materia-lock"))
    os.remove(partial)
    os.rmdir(staging)
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
    check("G2: the output lock is released at the end of a run",
          summary["rows_scored"] == 3
          and not os.path.exists(os.path.join(base, f".{folder_name}.materia-lock")))

    # G4: the stray-byte count survives a re-import of the package. In a child
    # process, so that the reload cannot change the classes the other tests use.
    path = os.path.join(base, "stray.csv")
    with open(path, "wb") as f:
        f.write("sics,text\nFN-CB,Zürich café\n".encode() + b"FN-CB,M\xfcnchen\n")
    child = subprocess.run(
        [sys.executable, "-c",
         "import importlib, json, sys; sys.path.insert(0, %r); "
         "from materia_core import tables; importlib.reload(tables); "
         "import materia_core.tables as again; "
         "print(json.dumps(again.TableSource(%r).encoding_report))" % (ROOT, path)],
        capture_output=True, text=True)
    report = json.loads(child.stdout.strip().splitlines()[-1]) if child.returncode == 0 else {}
    check("G4: the stray-byte count is right after a re-import",
          report.get("repaired_bytes") == 1
          and "1 byte on 1 line" in (report.get("note") or ""),
          str(report) or child.stderr[-300:])


def test_use_cpu(folder):
    print("\n23. --use-cpu")
    base = os.path.join(folder, "cpu")
    os.makedirs(base)
    src = _safety_input(base)
    summary = run("lite", src, os.path.join(base, "cpu.csv"), model_dir=MODEL_DIR,
                  quiet=True, use_cpu=True, batch_size=8)
    check("--use-cpu scores on the processor and the manifest says so",
          summary["device"] == "cpu"
          and summary["repeat"]["processor"] == "processor"
          and summary["repeat"]["device_name"] is None, str(summary["repeat"]))
    check("a run on one device records that device for every sentence",
          len(summary["repeat"]["devices"]) == 1
          and summary["repeat"]["devices"][0]["device"]["kind"] == "processor"
          and summary["repeat"]["devices"][0]["sentences"] == summary["rows_scored"],
          str(summary["repeat"]["devices"]))

    # Begun on the processor, stopped, resumed on the graphics card: allowed, said
    # at the start, and recorded in the manifest with a count per device.
    import contextlib
    import io
    torch = run.__globals__["scoring_torch"]()
    if not torch.cuda.is_available():
        print("  [SKIP] no graphics card: the mixed-device resume needs one")
        return
    texts = [f"Scope {i} emissions fell by {i} percent in {2000 + i}." for i in range(12)]
    mixed_src = _safety_input(base, "mixed.csv", rows=[["EM-EP", t] for t in texts])
    mixed_out = os.path.join(base, "mixed.csv")
    _interrupt_after(3, lambda: run("lite", mixed_src, mixed_out, model_dir=MODEL_DIR,
                                    quiet=True, use_cpu=True, chunk_rows=3,
                                    batch_size=4))
    said = io.StringIO()
    with contextlib.redirect_stdout(said):
        mixed = run("lite", mixed_src, mixed_out, model_dir=MODEL_DIR, quiet=False,
                    chunk_rows=3, batch_size=4)
    kinds = {d["device"]["kind"]: d["sentences"] for d in mixed["repeat"]["devices"]}
    check("a resume on another device goes ahead and says so at the start",
          mixed["rows_scored"] == 12
          and "were scored on the processor in an earlier attempt" in said.getvalue()
          and "--use-cpu" in said.getvalue(), said.getvalue()[-600:])
    check("the manifest counts the sentences of each device",
          kinds == {"processor": 6, "graphics card": 6}, str(kinds))
    check("a mixed-device run is not an exact repeat, and says why",
          mixed["repeat"]["exact"] is False
          and any("more than one device" in r for r in mixed["repeat"]["reasons"]),
          str(mixed["repeat"]["reasons"]))
    with open(os.path.join(out_folder(mixed_out),
                           os.path.basename(out_folder(mixed_out)) + ".manifest.json"),
              encoding="utf-8") as f:
        written = json.load(f)
    check("... and the written manifest holds the same record",
          written["repeat"]["devices"] == mixed["repeat"]["devices"])
    check("M2: the manifest's device says the scores are mixed",
          mixed["device"] == "mixed (see repeat.devices)"
          and mixed["device_this_attempt"] == "cuda" and written["device"] == mixed["device"],
          f"{mixed['device']} {mixed['device_this_attempt']}")

    # M2: every score reused from a graphics-card attempt, this attempt on the
    # processor: the manifest's device names the graphics card.
    gpu_src = _safety_input(base, "gpu.csv", rows=[["EM-EP", t] for t in texts[:5]])
    gpu_out = os.path.join(base, "gpu.csv")
    run("lite", gpu_src, gpu_out, model_dir=MODEL_DIR, quiet=True, batch_size=4,
        keep_work=True)
    reused = run("lite", gpu_src, gpu_out, model_dir=MODEL_DIR, quiet=True,
                 use_cpu=True, batch_size=4)
    check("M2: a run that only reuses graphics-card scores says device cuda",
          reused["device"] == "cuda" and reused["device_this_attempt"] == "cpu"
          and reused["repeat"]["processor"] == "graphics card",
          f"{reused['device']} {reused['device_this_attempt']} {reused['repeat']['devices']}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--keep", action="store_true", help="keep the temp folder")
    args = parser.parse_args()

    print("=" * 70)
    print("MaterIA launcher -- end-to-end tests")
    print(f"model: {MODEL_DIR}")
    print("=" * 70)
    if not os.path.isdir(MODEL_DIR):
        print(f"model directory not found: {MODEL_DIR}")
        return 1

    folder = tempfile.mkdtemp(prefix="materia_test_")
    try:
        test_output_contract(folder)
        test_three_status_paths(folder)
        test_noisy_or_arithmetic(folder)
        test_loud_failure(folder)
        test_lookup_paths(folder)
        test_version_stamp(folder)
        test_weights_id(folder)
        test_published_registry()
        test_model_location()
        test_excel_round_trip(folder)
        test_splitter(folder)
        test_split_sentences_flag(folder)
        test_over_length_warning(folder)
        test_hardware_guard()
        test_column_collision(folder)
        test_allow_no_industry(folder)
        test_parquet_round_trip(folder)
        test_checkpoints_and_resume(folder)
        test_calibration_log(folder)
        test_audit_work_folder(folder)
        test_audit_input_collisions(folder)
        test_audit_checkpoints(folder)
        test_audit_publishing(folder)
        test_audit_reading(folder)
        test_edit_tolerance(folder)
        test_locks(folder)
        test_use_cpu(folder)
    finally:
        if args.keep:
            print(f"\ntemp folder kept: {folder}")
        else:
            shutil.rmtree(folder, ignore_errors=True)

    print("\n" + "=" * 70)
    print(f"{len(PASSED)} passed, {len(FAILED)} failed")
    for name in FAILED:
        print(f"  FAILED: {name}")
    print("=" * 70)
    return 1 if FAILED else 0


if __name__ == "__main__":
    raise SystemExit(main())
