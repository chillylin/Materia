"""The core: one function that both launchers call.

`materia-lite` and `materia-large` differ by exactly one argument. Everything that
could go wrong -- reading the file, finding the text, resolving the industry,
checking the sentence length, scoring, joining, writing -- happens here, once.
"""

import datetime as _dt
import gc
import hashlib
import json
import math
import os
import shutil
import sys

import numpy as np

from . import (calibration, identity as weights_identity, length_check, materiality,
               splitter, tables)
from .lookup import SASB_NAVIGATOR_URL, SicsLookup
from .scoring import MateriaScorer, _progress_bar
from .tables import UserError, normalise_name
from .taxonomy import CODES, FIXED_OUTPUT_COLUMNS, FLAG_COLUMNS, SCORE_COLUMNS
from .version import LAUNCHER_VERSION, MAPPING_VERSION, model_info, version_block

# Rows read from the input per step. Bounds memory; changes no result.
READ_ROWS = 100_000

# Distinct sentences scored per checkpoint. An interrupted run loses at most one
# checkpoint's worth of GPU time; a smaller number costs a little speed.
DEFAULT_CHUNK_ROWS = 100_000

# How the distinct sentences are put in scoring order. Part of the checkpoint
# stamp: a change here must invalidate every half-finished run.
SCORING_ORDER = "length-desc-then-first-seen-v2"


def run(variant: str, input_path: str, output_path: str,
        text_column: "str | None" = None, lookup_path: "str | None" = None,
        batch_size: "int | None" = None, allow_slow: bool = False,
        model_dir: "str | None" = None, quiet: bool = False,
        allow_no_industry: bool = False, chunk_rows: int = DEFAULT_CHUNK_ROWS,
        work_dir: "str | None" = None, keep_work: bool = False,
        recalibrate: bool = False, split_sentences: bool = False) -> dict:
    """Score a file and write the 55-column output. Returns the run summary dict.

    The file is never held in memory whole, and neither is anything that grows
    with it: what must outlive one chunk is kept in the work folder on disk. The
    file is read twice:

      1. a survey: count the rows, copy each sentence to the work folder, resolve
         the industry codes and check sentence length -- everything that can stop
         a run is found here, before the GPU starts. The DISTINCT sentences are
         then found by sorting a 16-byte hash of each one;
      2. scoring: the distinct sentences, longest first, in checkpoints written to
         the work folder. A rerun of the same command resumes from the last
         checkpoint, which is what a batch job on a cluster needs when it is
         pre-empted or runs out of wall time;
      3. assembly: the file is read again and every row gets the scores of its
         sentence, its industry join, and the fixed 55 columns.

    Each sentence is scored once however often it repeats, so the score of a
    repeated sentence is identical across its rows by construction.

    `batch_size` None means: use this machine's calibration (calibration.py).

    `split_sentences` True first splits every row of the text column into
    sentences (splitter.py) and scores the sentences: the output then has one row
    per sentence, with `document_index` and `sentence_index`. It is never switched
    on by the file's content, because a user may mean to score short paragraphs.
    """
    info = model_info(variant)
    started = _dt.datetime.now()
    if int(chunk_rows) < 1:
        raise UserError("--chunk-rows must be at least 1.")
    if batch_size is not None and int(batch_size) < 1:
        raise UserError("--batch-size must be at least 1.")
    if os.path.abspath(input_path) == os.path.abspath(output_path):
        raise UserError("The output file would overwrite the input file. "
                        "Choose a different name with -o.")

    # ---------------------------------------------------------------- 1. open
    source = tables.TableSource(input_path)
    out_format = tables.output_format(output_path)
    columns = source.columns             # the user's own, before any split
    header = tables.Table(columns)
    text_column = tables.resolve_text_column(header, text_column)
    lookup = SicsLookup.load(lookup_path)

    _say(quiet, f"MaterIA -- {info['name']}")
    _say(quiet, f"  input        {os.path.abspath(input_path)}")
    _say(quiet, f"  text column  '{text_column}'")
    if split_sentences:
        _say(quiet, "  split        yes (--split-sentences): each row is split into "
                    "sentences,\n               and the output has one row per "
                    "sentence")
    if lookup.source_path is None:
        _say(quiet, "  lookup       none (industries come from your own 'sics' column)")
    else:
        _say(quiet, f"  lookup       {lookup.source_path}  [your table, "
                    f"{lookup.size():,} identifiers]")

    scorer = MateriaScorer(variant, model_dir=model_dir, allow_slow=allow_slow,
                           quiet=quiet)
    tokenizer = _peek_tokenizer(scorer)
    identity = weights_identity.identify(variant, scorer.parts, scorer.max_len)
    _say(quiet, f"  weights      {weights_identity.describe(identity)}")
    if identity["family_mismatch"] and not quiet:
        print(f"Note: these are the published {identity['family']} weights, run with "
              f"materia-{variant}. The output is stamped {identity['family']}.",
              flush=True)

    work = work_dir or f"{output_path}.work"
    stamp = {
        "launcher": LAUNCHER_VERSION,
        "variant": variant,
        "input": _file_identity(input_path),
        "text_column": text_column,
        "chunk_rows": int(chunk_rows),
        "max_len": scorer.max_len,
        "order": SCORING_ORDER,
        "weights_id": identity["weights_id"],
    }
    # Added only when asked for, so a work folder from a run without it still
    # matches its own stamp.
    if split_sentences:
        stamp["split_sentences"] = True
    resumed = _open_work_dir(work, stamp)
    split_report = None

    # -------------------------------------------------------------- 2. survey
    matrix = materiality.MaterialityMatrix()
    try:
        if split_sentences:
            source, split_report = _split_into_work(source, text_column, work, quiet)
            header = tables.Table(source.columns)
        sics_column = tables.find_column(header, tables.SICS_COLUMN_CANDIDATES)
        id_columns = lookup.columns_we_can_use(header)
        survey = _load_survey(work)
        if survey is None:
            survey = _survey(source, text_column, sics_column, id_columns, lookup,
                             matrix, tokenizer, scorer.max_len, work, quiet)
        n_rows, n_unique = survey["rows"], survey["distinct_sentences"]
        if n_rows == 0:
            raise UserError(f"'{input_path}' has no rows.")
        _say(quiet, f"  rows         {n_rows:,}  ({n_unique:,} distinct sentences)")

        # The status of every row is knowable before a single sentence is scored,
        # so a run that cannot possibly produce a materiality answer stops here
        # instead of after an hour on the GPU -- unless the user has said they
        # only want the scores and will bring the industries themselves.
        if not survey["status_counts"].get("ok"):
            if not allow_no_industry:
                raise UserError(_no_usable_sics_message(
                    tables.Table(columns), survey["sics_report"],
                    survey["invalid_codes"]))
            _say(quiet, "  industry     none matched; --allow-no-industry was given, "
                        "so every row gets\n               its 26 scores and "
                        "materiality_status 'missing_sics' or 'invalid_sics'")
        if out_format == "excel" and n_rows + 1 > tables.EXCEL_MAX_ROWS:
            raise UserError(tables.excel_too_many_rows(output_path, n_rows))
    except UserError:
        # Nothing expensive is lost by a stop at this point, and a work folder
        # left behind would only puzzle the user.
        if not resumed:
            shutil.rmtree(work, ignore_errors=True)
        raise

    length_report = survey["length_report"]
    # A tokenizer that would not load leaves the check counting words instead of
    # tokens, which is a different and weaker check. Say so in the manifest rather
    # than let a run claim a length check it did not perform.
    length_report["tokenizer_loaded"] = tokenizer is not None
    if tokenizer is None:
        length_report["tokenizer_error"] = _peek_tokenizer.last_error
        if not quiet:
            print(f"Note: the model's tokenizer would not load, so the sentence-length "
                  f"check counted sentence endings only, not tokens.\n"
                  f"      ({_peek_tokenizer.last_error})", flush=True)
    warning = length_check.warning_text(length_report, input_path, text_column)
    if warning and not quiet:
        print(warning, flush=True)
    elif not warning and not quiet and length_check.over_length_note(length_report):
        print(length_check.over_length_note(length_report), flush=True)
    if length_report["empty_rows"] and not quiet:
        print(f"Note: {length_report['empty_rows']:,} rows have no text. They are "
              f"scored anyway so your row count does not change.", flush=True)

    # ------------------------------------------------------------- 3. scoring
    n_chunks = math.ceil(n_unique / chunk_rows)
    _say(quiet, f"  work folder  {os.path.abspath(work)}  "
                f"({n_chunks:,} checkpoint{'s' if n_chunks != 1 else ''})")
    plan = _score(scorer, work, n_unique, n_chunks, int(chunk_rows), batch_size,
                  recalibrate, quiet)

    # ------------------------------------------------------------ 4. assembly
    status_counts = _assemble(source, output_path, out_format, text_column,
                              sics_column, lookup, matrix, scorer, work, n_rows,
                              n_unique, identity["stamp"], quiet)
    if not keep_work:
        gc.collect()   # Windows cannot delete a file that is still memory-mapped
        shutil.rmtree(work, ignore_errors=True)

    summary = {
        "model": identity["stamp"],
        "weights": {
            "family": identity["family"],
            "weights_id": identity["weights_id"],
            "short_id": identity["short_id"],
            "scheme": identity["scheme"],
            "published_as": identity["published"],
            "hashed": identity["document"],
        },
        "weights_description": weights_identity.describe(identity),
        "mapping_version": MAPPING_VERSION,
        "launcher_version": LAUNCHER_VERSION,
        "versions": version_block(identity),
        "model_dir": os.path.abspath(scorer.root),
        "input": os.path.abspath(input_path),
        "output": os.path.abspath(output_path),
        "text_column": text_column,
        "rows_in": split_report["documents_in"] if split_report else n_rows,
        "rows_scored": n_rows,
        "split_sentences": split_report,
        "distinct_sentences": n_unique,
        "overwide_input_rows": (split_report["overwide_rows"] if split_report
                                else survey["overwide_rows"]),
        "status_counts": status_counts,
        "allow_no_industry": bool(allow_no_industry),
        "sics_resolution": survey["sics_report"],
        "sentence_length_check": length_report,
        "device": scorer.device,
        "hardware": scorer.hardware,
        "batch_plan": (plan.describe() if plan is not None else
                       {"source": "nothing scored in this run; every checkpoint "
                                  "was already in the work folder"}),
        "chunk_rows": int(chunk_rows),
        "work_dir": os.path.abspath(work),
        "work_dir_kept": bool(keep_work),
        "resumed": bool(resumed),
        "started": started.isoformat(timespec="seconds"),
        "finished": _dt.datetime.now().isoformat(timespec="seconds"),
        "output_columns": _output_columns(source.columns, sics_column),
    }
    summary["manifest"] = _write_manifest(output_path, summary)

    if not quiet:
        _print_summary(summary, warning is not None)
    return summary


# ---------------------------------------------------------------------------
# Pieces
# ---------------------------------------------------------------------------
def _say(quiet, message):
    if not quiet:
        print(message, flush=True)


def _texts(chunk, text_column):
    return [("" if t is None else str(t)) for t in chunk.get(text_column)]


# The work folder. Every file here is either written once and then only read, or
# (the score stores) written in checkpoint-sized slices, each followed by its own
# marker file -- so whatever an interruption leaves behind is either complete or
# visibly absent.
TEXTS = "sentences.bin"         # every row's sentence, UTF-8, back to back
OFFSETS = "sentences.idx"       # int64 start of each row's sentence, plus the end
HASHES = "hashes.bin"           # 16-byte hash per row; deleted after the sort
CHARS = "chars.bin"             # int32 sentence length in characters per row
ROW_SENTENCE = "row_sentence.npy"   # row -> distinct-sentence id (first seen = 0)
FIRST_ROW = "first_row.npy"         # distinct-sentence id -> its first row
SCORE_ORDER = "score_order.npy"     # scoring position -> distinct-sentence id
POSITION = "position.npy"           # distinct-sentence id -> scoring position
SURVEY = "survey.json"              # written last: the survey is complete


def _survey(source, text_column, sics_column, id_columns, lookup, matrix,
            tokenizer, max_len, work, quiet):
    """Pass 1: everything knowable before scoring, in one read of the file."""
    wanted = [text_column] + [c for c in [sics_column] + id_columns
                              if c and c != text_column]
    wanted = list(dict.fromkeys(wanted))
    check = length_check.LengthCheck(tokenizer, max_len=max_len)
    report = {"from_sics_column": 0, "from_lookup": 0, "unresolved": 0,
              "sics_column": sics_column, "lookup_path": lookup.source_path,
              "lookup_rows": lookup.size(), "identifier_columns_used": {},
              "supported_identifier_types": sorted(lookup.supported_types())}
    counts, invalid = {}, set()
    rows = offset = 0
    path = lambda name: os.path.join(work, name)  # noqa: E731
    progress = _progress_bar(source.n_rows, not quiet, desc="reading", unit="row")
    try:
        with open(path(TEXTS), "wb") as f_text, open(path(OFFSETS), "wb") as f_off, \
                open(path(HASHES), "wb") as f_hash, open(path(CHARS), "wb") as f_chars:
            for chunk, _ in source.chunks(READ_ROWS, columns=wanted):
                texts = _texts(chunk, text_column)
                # surrogatepass: a lone surrogate survives the round trip instead
                # of stopping the run on one malformed sentence.
                encoded = [t.encode("utf-8", "surrogatepass") for t in texts]
                sizes = np.fromiter(map(len, encoded), dtype=np.int64,
                                    count=len(encoded))
                f_off.write((offset + np.cumsum(sizes) - sizes).astype("<i8").tobytes())
                f_text.write(b"".join(encoded))
                offset += int(sizes.sum())
                f_hash.write(b"".join(hashlib.blake2b(e, digest_size=16).digest()
                                      for e in encoded))
                f_chars.write(np.fromiter(map(len, texts), dtype="<i4",
                                          count=len(texts)).tobytes())
                check.add(texts)
                for value in _resolve_sics(chunk, sics_column, lookup, report):
                    status = materiality.status_for(value, matrix)
                    if status.startswith("invalid_sics:"):
                        invalid.add(status.split(":", 1)[1])
                        status = "invalid_sics"
                    counts[status] = counts.get(status, 0) + 1
                rows += chunk.n_rows
                if progress is not None:
                    progress.update(chunk.n_rows)
            f_off.write(np.array([offset], dtype="<i8").tobytes())
    finally:
        if progress is not None:
            progress.close()

    survey = {"rows": rows, "distinct_sentences": _deduplicate(work, rows),
              "length_report": check.report(), "sics_report": report,
              "status_counts": counts, "invalid_codes": sorted(invalid),
              "overwide_rows": source.overwide_rows}
    _write_json_atomic(path(SURVEY), survey)
    return survey


SPLIT = "split.json"                # written last: the split input is complete


def _split_into_work(source, text_column, work, quiet):
    """Split the user's file into sentences inside the work folder.

    Returns (TableSource of the sentence file, split report). The sentence file is
    what every later pass reads, so the survey, the checkpoints and the assembly
    all see the same rows. A Parquet input is split to Parquet, which keeps its
    column types; anything else to CSV. A rerun reuses a finished split.
    """
    suffix = ".parquet" if source.kind == "parquet" else ".csv"
    path = os.path.join(work, "sentences" + suffix)
    try:
        with open(os.path.join(work, SPLIT), encoding="utf-8") as f:
            report = json.load(f)
        if os.path.exists(path):
            return tables.TableSource(path), report
    except (OSError, ValueError):
        pass
    _say(quiet, "  splitting    the text into sentences ...")
    report = splitter.split_file(source, text_column, path, quiet=quiet)
    _write_json_atomic(os.path.join(work, SPLIT), report)
    if not quiet:
        splitter.print_report(report)
    return tables.TableSource(path), report


def _load_survey(work):
    """A completed survey from an earlier attempt at this same run, or None."""
    try:
        with open(os.path.join(work, SURVEY), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def _deduplicate(work, rows):
    """Find the distinct sentences by sorting their hashes. Returns how many.

    Two sentences are the same sentence when their 16-byte BLAKE2b hashes are
    equal; a false match needs about 2**64 sentences. Sorting fixed-size hashes
    with numpy takes a few hundred MB for millions of rows, where a Python
    dictionary of the sentences themselves took several GB.
    """
    path = lambda name: os.path.join(work, name)  # noqa: E731
    if rows == 0:
        for name in (ROW_SENTENCE, FIRST_ROW, SCORE_ORDER, POSITION):
            np.save(path(name), np.zeros(0, dtype=np.int64))
        os.remove(path(HASHES))
        return 0
    hashes = np.fromfile(path(HASHES), dtype="<u8").reshape(-1, 2)
    by_hash = np.lexsort((hashes[:, 1], hashes[:, 0]))   # stable
    ordered = hashes[by_hash]
    new = np.ones(rows, dtype=bool)
    new[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    del hashes, ordered
    group_of_sorted = np.cumsum(new) - 1
    # lexsort is stable, so the first member of each run of equal hashes is the
    # sentence's earliest row.
    first = by_hash[new]
    row_group = np.empty(rows, dtype=np.int64)
    row_group[by_hash] = group_of_sorted
    del by_hash, group_of_sorted, new

    # Number the distinct sentences in order of first appearance.
    rank = np.argsort(first, kind="stable")
    sentence_of_group = np.empty_like(rank)
    sentence_of_group[rank] = np.arange(len(rank))
    first_row = first[rank]
    np.save(path(ROW_SENTENCE), sentence_of_group[row_group])
    np.save(path(FIRST_ROW), first_row)
    del row_group, rank, sentence_of_group, first

    # Scoring order: longest first, so a batch that does not fit fails in the
    # first minute; ties in order of first appearance, so the order is fixed.
    chars = np.fromfile(path(CHARS), dtype="<i4")[first_row].astype(np.int64)
    score_order = np.lexsort((np.arange(len(first_row)), -chars))
    position = np.empty_like(score_order)
    position[score_order] = np.arange(len(score_order))
    np.save(path(SCORE_ORDER), score_order)
    np.save(path(POSITION), position)
    os.remove(path(HASHES))
    return int(len(first_row))


class _Sentences:
    """Random access to the sentences the survey copied into the work folder."""

    def __init__(self, work):
        self.offsets = np.memmap(os.path.join(work, OFFSETS), dtype="<i8", mode="r")
        size = os.path.getsize(os.path.join(work, TEXTS))
        # numpy refuses to map an empty file; an all-empty column is all "".
        self.data = (np.memmap(os.path.join(work, TEXTS), dtype=np.uint8, mode="r")
                     if size else None)

    def get(self, rows):
        if self.data is None:
            return ["" for _ in rows]
        o = self.offsets
        return [self.data[o[r]:o[r + 1]].tobytes().decode("utf-8", "surrogatepass")
                for r in rows]


def _score(scorer, work, n_unique, n_chunks, chunk_rows, batch_size, recalibrate,
           quiet):
    """Pass 2: score the distinct sentences into the work folder, resumably.

    Returns the BatchPlan used, or None if every checkpoint was already there.
    """
    score_order = np.load(os.path.join(work, SCORE_ORDER), mmap_mode="r")
    first_row = np.load(os.path.join(work, FIRST_ROW), mmap_mode="r")
    sentences = _Sentences(work)

    done_before = sum(min(chunk_rows, n_unique - k * chunk_rows)
                      for name in scorer.parts for k in range(n_chunks)
                      if os.path.exists(_done_path(work, name, k)))
    if done_before and not quiet:
        print(f"Resuming: {done_before:,} of {n_unique * len(scorer.parts):,} "
              f"sentence scorings are already in the work folder.", flush=True)

    plan = None
    progress = _progress_bar(n_unique * len(scorer.parts), not quiet,
                             initial=done_before)
    try:
        for name in scorer.parts:
            todo = [k for k in range(n_chunks)
                    if not os.path.exists(_done_path(work, name, k))]
            if not todo:
                continue
            store = _score_store(work, name, n_unique,
                                 len(scorer.part_codes(name)), write=True)
            group = scorer.load_group(name)
            try:
                if plan is None:
                    if progress is not None:
                        progress.clear()
                    plan = calibration.plan_for(group, n_unique, batch_size,
                                                recalibrate, quiet)
                for k in todo:
                    lo = k * chunk_rows
                    ids = score_order[lo:lo + chunk_rows]
                    texts = sentences.get(first_row[ids])
                    store[lo:lo + len(ids)] = scorer.score_group(group, texts, plan,
                                                                 progress)
                    store.flush()
                    _touch_atomic(_done_path(work, name, k))
            finally:
                group.release()
                del store
    finally:
        if progress is not None:
            progress.close()
        del sentences, score_order, first_row
    return plan


def _score_store(work, part, n_unique, n_codes, write=False):
    """One part's scores for every distinct sentence, on disk, in scoring order."""
    path = os.path.join(work, f"scores_{part}.f64")
    shape = (max(1, n_unique), n_codes)
    if write and not os.path.exists(path):
        return np.memmap(path, dtype=np.float64, mode="w+", shape=shape)
    return np.memmap(path, dtype=np.float64, mode="r+" if write else "r", shape=shape)


def _done_path(work, part, k):
    return os.path.join(work, f"done_{part}_{k:05d}")


def _touch_atomic(path):
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        f.write("done\n")
    os.replace(tmp, path)


def _write_json_atomic(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _resolve_sics(chunk, sics_column, lookup, report):
    """A SICS code for every row of a chunk: the user's own column, then lookup.

    Adds this chunk's counts to `report` in place.
    """
    values = [""] * chunk.n_rows
    if sics_column is not None:
        values = [materiality.normalise_sics(v) for v in chunk.get(sics_column)]
        report["from_sics_column"] += sum(1 for v in values if v)

    resolved, lookup_report = lookup.resolve_table(chunk)
    used = report["identifier_columns_used"]
    for column, hits in lookup_report["identifier_columns_used"].items():
        used[column] = used.get(column, 0) + hits

    for i, current in enumerate(values):
        if not current and resolved[i]:
            values[i] = resolved[i]
            report["from_lookup"] += 1
    report["unresolved"] += sum(1 for v in values if not v)
    return values


def _no_usable_sics_message(table, report, invalid_codes):
    """The message a user gets when not one row could be joined to an industry."""
    have = ", ".join(map(str, table.columns))
    invalid = sorted(invalid_codes)
    listing = materiality.industry_list_path()
    lines = [
        "Not one row in your file could be matched to a SASB industry, so there is",
        "nothing to join the scores to. I have not written an output file, because a",
        "file of 26 zero columns is worse than no file.",
        "",
        f"Your file has these columns: {have}",
    ]
    if report.get("sics_column"):
        lines.append(f"I read industry codes from the column '{report['sics_column']}'.")
    if invalid:
        shown = ", ".join(invalid[:10]) + (" ..." if len(invalid) > 10 else "")
        lines += [
            "",
            f"These values are not SASB industry codes: {shown}",
            "The 77 valid codes look like 'CG-AA' or 'TC-HW' and are listed in",
            f"    {listing}",
        ]
    else:
        supported = report.get("supported_identifier_types") or []
        lines += [
            "",
            "MaterIA does not ship a company-to-industry table: the ones that exist",
            "are licensed products, so the industry has to come from you. Two ways:",
            "",
            "  1. add a column named 'sics' holding the SASB industry code for each",
            "     row, e.g. 'CG-AA'. The 77 valid codes are listed in",
            f"        {listing}",
            "     To find a company's industry, search it by name, ticker or ISIN in",
            f"     the SASB Standards Navigator: {SASB_NAVIGATOR_URL}",
            "",
            "  2. if you already hold an identifier -> SICS table, pass it with",
            "     --lookup (or set MATERIA_SICS_LOOKUP) and add a column named after",
            "     an identifier it knows.",
        ]
        if supported:
            lines.append(f"     Your table understands: {', '.join(supported)}")
    lines += [
        "",
        "If you want only the 26 scores and will join the industries yourself later,",
        "run again with --allow-no-industry.",
    ]
    return "\n".join(lines)


def _file_identity(path):
    st = os.stat(path)
    return {"path": os.path.abspath(path), "bytes": st.st_size,
            "mtime_ns": st.st_mtime_ns}


def _open_work_dir(work, stamp):
    """Create the work folder, or check that the one there belongs to this run.

    Returns True if it already held a matching half-finished run. A folder from a
    DIFFERENT file, model or setting is never reused: its checkpoints would be
    joined to the wrong sentences without any visible sign.
    """
    stamp_path = os.path.join(work, "stamp.json")
    wanted = json.loads(json.dumps(stamp))
    if os.path.isdir(work) and os.listdir(work):
        try:
            with open(stamp_path) as f:
                found = json.load(f)
        except (OSError, ValueError):
            found = None
        if found != wanted:
            differs = sorted(k for k in set(wanted) | set(found or {})
                             if (found or {}).get(k) != wanted.get(k))
            raise UserError(
                f"The work folder\n    {os.path.abspath(work)}\n"
                f"holds a half-finished run that does not match this one"
                + (f" (it differs in: {', '.join(differs)})" if found else "")
                + ".\nIts checkpoints cannot be reused. Delete the folder, or "
                  "choose another\nwith --work-dir, and run again.")
        return True
    os.makedirs(work, exist_ok=True)
    tmp = f"{stamp_path}.tmp"
    with open(tmp, "w") as f:
        json.dump(wanted, f, indent=2)
    os.replace(tmp, stamp_path)
    return False


def _output_columns(columns, sics_column):
    """Identity block (the user's columns, then 'sics' if new), then the 55."""
    renamed = [f"{c}_input" if c in FIXED_OUTPUT_COLUMNS else c for c in columns]
    sics_out = _sics_output_column(columns)
    if sics_out not in renamed:
        renamed.append(sics_out)
    return renamed + list(FIXED_OUTPUT_COLUMNS)


def _sics_output_column(columns):
    """The column that shows the industry code actually used, so the file explains
    itself later: the user's own 'sics' column, overwritten, or a new one."""
    return next((c for c in columns if normalise_name(c) == "sics"), "sics")


def _assemble(source, output_path, out_format, text_column, sics_column, lookup,
              matrix, scorer, work, n_rows, n_unique, model_stamp, quiet):
    """Pass 3: read the file again and write it out with the 55 columns."""
    columns = _output_columns(source.columns, sics_column)
    collisions = [c for c in source.columns if c in FIXED_OUTPUT_COLUMNS]
    if collisions and not quiet:
        # If the user's own file already has a column called 'score_GHG' (or any
        # other name we are about to write), keep theirs but rename it, so nothing
        # is lost and the contract still holds.
        print(f"Note: your file already had these column names, which MaterIA also "
              f"uses. Yours were kept and renamed with '_input': "
              f"{', '.join(collisions)}", flush=True)
    rename = {c: f"{c}_input" for c in collisions}
    sics_out = _sics_output_column(source.columns)

    column_types = None
    if out_format == "parquet":
        import pyarrow as pa
        column_types = {sics_out: pa.string(), "overall_materiality": pa.float64(),
                        "materiality_status": pa.string(), "model": pa.string()}
        column_types.update({c: pa.float64() for c in SCORE_COLUMNS})
        column_types.update({c: pa.int8() for c in FLAG_COLUMNS})

    # A Parquet input keeps its own column types: only the columns the join needs
    # are turned into text, and the rest pass through untouched.
    native = source.kind == "parquet"
    needed = list(dict.fromkeys(
        [text_column] + [c for c in [sics_column] + lookup.columns_we_can_use(
            tables.Table(source.columns)) if c]))

    index_of = {code: i for i, code in enumerate(CODES)}
    stores = [([index_of[c] for c in scorer.part_codes(name)],
               _score_store(work, name, n_unique, len(scorer.part_codes(name))))
              for name in scorer.parts]
    row_sentence = np.load(os.path.join(work, ROW_SENTENCE), mmap_mode="r")
    position = np.load(os.path.join(work, POSITION), mmap_mode="r")

    sink = tables.TableSink(output_path, out_format, columns, column_types)
    report = {"from_sics_column": 0, "from_lookup": 0, "unresolved": 0,
              "identifier_columns_used": {}}
    counts = {}
    row = 0
    progress = _progress_bar(n_rows, not quiet, desc="writing", unit="row")
    try:
        for chunk, arrow in source.chunks(READ_ROWS, columns=needed if native else None,
                                          native=native):
            n = chunk.n_rows
            if row + n > n_rows:
                raise UserError(f"'{source.path}' changed while it was being scored "
                                f"(it now has more rows). Run again.")
            at = position[row_sentence[row:row + n]]
            row += n
            scores = np.zeros((n, len(CODES)), dtype=np.float64)
            for cols, store in stores:
                scores[:, cols] = store[at]
            sics_values = _resolve_sics(chunk, sics_column, lookup, report)
            flags, overall, status, chunk_counts = materiality.join(
                scores, sics_values, matrix)
            for key, count in chunk_counts.items():
                counts[key] = counts.get(key, 0) + count

            out = tables.Table()
            if arrow is None:
                for c in source.columns:
                    out.set(rename.get(c, c), chunk.get(c))
            else:
                arrow = arrow.rename_columns([rename.get(c, c)
                                              for c in arrow.column_names])
            out.set(sics_out, sics_values)
            rounded = np.round(scores, 6)
            for j, name in enumerate(SCORE_COLUMNS):
                out.set(name, rounded[:, j].tolist())
            flag_array = np.asarray(flags, dtype=np.int8).reshape(n, len(CODES))
            for j, name in enumerate(FLAG_COLUMNS):
                out.set(name, flag_array[:, j].tolist())
            out.set("overall_materiality", np.round(overall, 6).tolist())
            out.set("materiality_status", status)
            out.set("model", [model_stamp] * n)
            sink.write(out, arrow)
            if progress is not None:
                progress.update(n)
        if row != n_rows:
            raise UserError(f"'{source.path}' changed while it was being scored "
                            f"(it now has {row:,} rows, not {n_rows:,}). Run again.")
    except BaseException:
        sink.abort()
        raise
    finally:
        if progress is not None:
            progress.close()
        del stores, row_sentence, position
    sink.close()
    return counts


def _peek_tokenizer(scorer):
    """Load just the tokenizer (a few MB) for the sentence-length check.

    Returns None if it will not load, and records why on the function. The length
    check is advisory, so failing to load a tokenizer must not stop a run that would
    otherwise succeed -- but it does weaken the check from token counting to
    terminator counting, and run() puts that in the manifest.
    """
    try:
        from transformers import AutoTokenizer
        first = next(iter(scorer.parts.values()))
        tokenizer = AutoTokenizer.from_pretrained(first, local_files_only=True)
        _peek_tokenizer.last_error = None
        return tokenizer
    except Exception as exc:
        _peek_tokenizer.last_error = f"{type(exc).__name__}: {exc}"
        return None


_peek_tokenizer.last_error = None


def _write_manifest(output_path, summary):
    base, _ = os.path.splitext(output_path)
    path = f"{base}.manifest.json"
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)
    return os.path.abspath(path)


def _print_summary(summary, had_warning):
    counts = summary["status_counts"]
    resolution = summary["sics_resolution"]
    print("")
    print("-" * 70)
    print("RUN SUMMARY")
    print("-" * 70)
    print(f"  weights              {summary['weights_description']}")
    print(f"  materiality mapping  {summary['mapping_version']}")
    print(f"  launcher             {summary['launcher_version']}")
    print(f"  device               {summary['device']}")
    plan = summary["batch_plan"]
    if "max_batch" in plan:
        print(f"  batches              {plan['source']}: up to "
              f"{plan['max_tokens_per_batch']:,} tokens, {plan['max_batch']:,} "
              f"sentences" + (f" ({plan['out_of_memory_backoffs']} halvings after "
                              f"running out of GPU memory)"
                              if plan["out_of_memory_backoffs"] else ""))
    print("")
    split = summary.get("split_sentences")
    if split:
        print(f"  documents in         {split['documents_in']:,}")
        print(f"  sentences out        {split['sentences_out']:,}  "
              f"(--split-sentences: one output row per sentence)")
    else:
        print(f"  rows in              {summary['rows_in']:,}")
    print(f"  rows scored          {summary['rows_scored']:,}")
    print(f"  distinct sentences   {summary['distinct_sentences']:,}  "
          f"(each scored once)")
    if summary.get("overwide_input_rows"):
        print("")
        print(f"  ** {summary['overwide_input_rows']:,} input rows held more cells than the "
              f"header has columns.")
        print("     The extra cells were dropped. The usual cause is a comma inside a")
        print("     text field that was not quoted, which also shifts the cells before")
        print("     it. Check those rows in the source file.")
    print("")
    print("  industry code came from")
    print(f"    your own column    {resolution['from_sics_column']:,}")
    print(f"    the lookup table   {resolution['from_lookup']:,}")
    print(f"    nowhere            {resolution['unresolved']:,}")
    print("")
    print("  materiality_status")
    for key in ("ok", "missing_sics", "invalid_sics"):
        if key in counts:
            label = key if key != "invalid_sics" else "invalid_sics:<value>"
            print(f"    {label:<20} {counts[key]:,}")
    zero_rows = summary["rows_scored"] - counts.get("ok", 0)
    if zero_rows:
        print("")
        print(f"  {zero_rows:,} rows have all 26 material_* flags = 0 and")
        print("  overall_materiality = 0. That is not a score of zero; it means no")
        print("  industry was matched. The reason is in the materiality_status column.")
    if had_warning:
        print("")
        print("  ** the sentence-length warning above still applies to this file **")
    print("")
    print(f"  written              {summary['output']}")
    print(f"  run details          {summary['manifest']}")
    print("-" * 70)


def main_for(variant, argv=None):
    """Shared command line for materia-lite / materia-large."""
    import argparse

    info = model_info(variant)
    parser = argparse.ArgumentParser(
        prog=f"materia-{variant}",
        description=(f"Score sentences on the 26 SASB categories with "
                     f"{info['name']}, and join them to the industry's material "
                     f"categories."),
        epilog="Every output row is stamped with the model name and version. "
               "Published versions are never withdrawn.",
    )
    parser.add_argument("input", nargs="?",
                        help="your .csv, .xlsx or .parquet file, one sentence per "
                             "row (or one document per row, with --split-sentences)")
    parser.add_argument("-o", "--output",
                        help="where to write the results (.csv, .xlsx or .parquet)")
    parser.add_argument("--text-column", default=None,
                        help="name of the column holding the sentence "
                             "(default: found automatically)")
    parser.add_argument("--lookup", default=None,
                        help="the identifier -> SICS table "
                             "(default: $MATERIA_SICS_LOOKUP; none is shipped)")
    parser.add_argument("--batch-size", type=int, default=None,
                        help="sentences per batch. Default: measured once on this "
                             "machine and kept in the calibration log (32 without "
                             "a GPU)")
    parser.add_argument("--recalibrate", action="store_true",
                        help="measure this machine's batch size again, even if the "
                             "calibration log already has it")
    parser.add_argument("--model-dir", default=None,
                        help="where the model files are "
                             f"(default: $MATERIA_{variant.upper()}_DIR, else the "
                             f"installed location)")
    parser.add_argument("--split-sentences", action="store_true",
                        help="split each row's text into sentences first and score "
                             "the sentences. The output then has one row per "
                             "sentence, with 'document_index' and 'sentence_index'. "
                             "Off unless given: without it every row is scored as "
                             "it is, which is what you want for short paragraphs")
    parser.add_argument("--allow-slow", action="store_true",
                        help="run even if this machine is too small; it will use the "
                             "processor and be very slow")
    parser.add_argument("--allow-no-industry", action="store_true",
                        help="write the 26 scores even if no row can be matched to an "
                             "industry (the materiality columns are then all 0)")
    parser.add_argument("--work-dir", default=None,
                        help="where checkpoints go while the run is in progress "
                             "(default: <output>.work). Rerunning the same command "
                             "resumes from them")
    parser.add_argument("--keep-work", action="store_true",
                        help="keep the work folder after a successful run")
    parser.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS,
                        help=f"distinct sentences per checkpoint "
                             f"(default {DEFAULT_CHUNK_ROWS:,})")
    parser.add_argument("--identify", action="store_true",
                        help="print the weights ID of the model and stop; compare it "
                             "with the release page to check your copy")
    parser.add_argument("--quiet", action="store_true", help="print less")
    args = parser.parse_args(argv)
    if not args.identify and (not args.input or not args.output):
        parser.error("give your input file and -o <output file> "
                     "(or --identify to check the model)")


    try:
        if args.identify:
            weights_identity.main_identify(variant, model_dir=args.model_dir)
            return 0
        run(variant, args.input, args.output,
            text_column=args.text_column, lookup_path=args.lookup,
            batch_size=args.batch_size, allow_slow=args.allow_slow,
            model_dir=args.model_dir, quiet=args.quiet,
            allow_no_industry=args.allow_no_industry, chunk_rows=args.chunk_rows,
            work_dir=args.work_dir, keep_work=args.keep_work,
            recalibrate=args.recalibrate, split_sentences=args.split_sentences)
    except UserError as err:
        print("", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
        print("STOP -- MaterIA did not produce a file.", file=sys.stderr)
        print("=" * 70, file=sys.stderr)
        print(str(err), file=sys.stderr)
        print("", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\nCancelled.", file=sys.stderr)
        return 130
    return 0
