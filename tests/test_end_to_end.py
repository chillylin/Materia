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
from materia_core.run import run  # noqa: E402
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
    table = tables.read_table(out)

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
    table2 = tables.read_table(out2)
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
    table = tables.read_table(out)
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
    table = tables.read_table(out)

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
    check("no output file was written", not os.path.exists(out))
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
    table = tables.read_table(out)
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
          tables.read_table(out2).get("sics")[0] == "FN-CB")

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
    table = tables.read_table(out)

    expected = _expected_stamp()
    check("every row carries the family name and the short weights ID",
          set(table.get("model")) == {expected["stamp"]}, str(set(table.get("model"))))
    check("the stamp is '<family> <12 hex digits>'",
          expected["stamp"].startswith("MaterIA-")
          and len(expected["short_id"]) == 12
          and all(c in "0123456789abcdef" for c in expected["short_id"]),
          expected["stamp"])

    manifest_path = os.path.splitext(out)[0] + ".manifest.json"
    check("a manifest is written beside the output", os.path.exists(manifest_path))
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
    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
    check("unlisted weights still score, and the run says they are unpublished",
          summary["weights"]["published_as"] is None
          and "NOT a published release" in summary["weights_description"])
    published[base] = {"family": "lite", "version": "v9.9.9",
                                       "published": "2099-01-01", "doi": "test"}
    try:
        summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
        check("listed weights are recognised as their published version",
              summary["versions"]["published_as"] == "v9.9.9"
              and "published MaterIA-Lite v9.9.9" in summary["weights_description"])
        check("the row stamp stays the weights ID, not the version",
              tables.read_table(out).get("model")[0]
              == f"MaterIA-Lite {base[:12]}")
    finally:
        del published[base]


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
    table = tables.read_table(out)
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
    table = tables.read_table(out)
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
    two_step = tables.read_table(two_step_out)
    check("one step and two steps (materia-split, then score) give the same file",
          two_step.columns == table.columns
          and two_step.get("score_GHG") == table.get("score_GHG"))
    check("the work folder is removed after a successful run",
          not os.path.exists(out + ".work"))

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
    pq_out = os.path.join(folder, "docs_split.parquet")
    run("lite", pq_src, pq_out, model_dir=MODEL_DIR, quiet=True,
        lookup_path=user_lookup(folder), split_sentences=True)
    result = pq.read_table(pq_out)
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
          os.path.exists(out) and summary["rows_scored"] == 2)
    check("row counts are untouched by the launcher",
          tables.read_table(out).n_rows == 2)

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
        # The remedy is offered only while the small model is downloadable. Naming a
        # command whose weights are not published yet is a dead end, not a remedy.
        if model_info("lite").get("status") == "released":
            check("it names materia-lite as the remedy", "materia-lite" in message)
        else:
            check("it does not send the user after unpublished weights",
                  "materia-lite" not in message)
        check("it states how much memory is needed and how much exists",
              "999" in message and "GB" in message)
        check("it is not a CUDA traceback",
              "CUDA" not in message and "Traceback" not in message)
        check("it offers the escape hatch", "--allow-slow" in message)
    finally:
        version.MODEL_REGISTRY["large"]["min_gpu_gb"] = original

    check("the small model never refuses",
          scoring.check_hardware("lite") is not None)


def test_column_collision(folder):
    print("\n11. a user file that already uses our column names")
    src = write_csv(os.path.join(folder, "col.csv"), ["sics", "model", "text"], [
        ["TC-HW", "my own notes", "Product take-back recovered e-waste."],
    ])
    out = os.path.join(folder, "col_out.csv")
    run("lite", src, out, model_dir=MODEL_DIR, quiet=True)
    table = tables.read_table(out)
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
    table = tables.read_table(out)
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
    result = pq.read_table(out)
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
    csv_out = os.path.join(folder, "pq_out.csv")
    run("lite", src, csv_out, model_dir=MODEL_DIR, quiet=True)
    as_csv = tables.read_table(csv_out)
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
    work = out + ".work"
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
          interrupted and not os.path.exists(out)
          and not os.path.exists(out + ".partial"))
    check("it leaves its first checkpoint behind",
          len([f for f in os.listdir(work) if f.startswith("done_")]) == 1)

    summary = run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=2)
    check("the rerun resumes", summary["resumed"] is True)
    check("and removes the work folder once the file is written",
          not os.path.exists(work))
    a = [float(v) for v in tables.read_table(out).get("score_GHG")]
    b = [float(v) for v in tables.read_table(whole).get("score_GHG")]
    # Not bit-equal on a GPU: half-precision arithmetic depends on how the
    # sentences were batched, and chunking changes the batches.
    check("chunked + resumed scores match a single pass",
          max(abs(x - y) for x, y in zip(a, b)) < 0.01)

    run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=2,
        keep_work=True)
    check("--keep-work keeps the folder", os.path.isdir(work))
    try:
        run("lite", src, out, model_dir=MODEL_DIR, quiet=True, chunk_rows=3)
        refused = False
    except UserError as err:
        refused = "does not match" in str(err) and "chunk_rows" in str(err)
    check("a work folder from different settings is refused, with the reason",
          refused)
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
