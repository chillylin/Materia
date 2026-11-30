"""The core: one function that both launchers call.

`materia-lite` and `materia-large` differ by exactly one argument. Everything that
could go wrong -- reading the file, finding the text, resolving the industry,
checking the sentence length, scoring, joining, writing -- happens here, once.
"""

import datetime as _dt
import gc
import hashlib
import json
import os
import sys

import numpy as np

from . import (calibration, identity as weights_identity, length_check, materiality,
               splitter, tables, workfolder)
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

# How the distinct sentences are put in scoring order. Recorded in the manifest.
SCORING_ORDER = "length-desc-then-first-seen-v2"

# The layout of the score store in a work folder. Part of the work-folder stamp:
# a change here must make every older work folder unusable.
STORE_FORMAT = "materia-sentence-store-v1"


def run(variant: str, input_path: str, output_path: str,
        text_column: "str | None" = None, lookup_path: "str | None" = None,
        batch_size: "int | None" = None, use_cpu: bool = False,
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
    lookup_file = lookup_path or os.environ.get("MATERIA_SICS_LOOKUP")
    input_at_start = None

    # ---------------------------------------------------------------- 1. open
    source = tables.TableSource(input_path)
    input_at_start = _file_identity(input_path)
    columns = source.columns             # the user's own, before any split
    header = tables.Table(columns)
    text_column = tables.resolve_text_column(header, text_column)
    lookup = SicsLookup.load(lookup_path)

    _say(quiet, f"MaterIA -- {info['name']}")
    _say(quiet, f"  input        {os.path.abspath(input_path)}")
    _say(quiet, f"  text column  '{text_column}'")
    _print_reading_notes(source, quiet)
    if split_sentences:
        _say(quiet, "  split        yes (--split-sentences): each row is split into "
                    "sentences,\n               and the output has one row per "
                    "sentence")
    if lookup.source_path is None:
        _say(quiet, "  lookup       none (industries come from your own 'sics' column)")
    else:
        _say(quiet, f"  lookup       {lookup.source_path}  [your table, "
                    f"{lookup.size():,} identifiers]")

    scorer = MateriaScorer(variant, model_dir=model_dir, use_cpu=use_cpu,
                           quiet=quiet)
    tokenizer = _peek_tokenizer(scorer)
    identity = weights_identity.identify(variant, scorer.parts, scorer.max_len)
    _say(quiet, f"  weights      {weights_identity.describe(identity)}")
    if identity["family_mismatch"] and not quiet:
        print(f"Note: these are the published {identity['family']} weights, run with "
              f"materia-{variant}. The output is stamped {identity['family']}.",
              flush=True)

    # The output folder and file are named after the model version, so the name
    # of every file a run writes says which version produced it.
    output_dir, output_path = output_location(output_path, identity["label"])
    out_format = tables.output_format(output_path)
    say = (lambda text: None) if quiet else (lambda text: print(text, flush=True))

    # One run at a time writes into an output folder. The lock is taken before
    # anything in or beside the output folder is looked at, so a second copy of a
    # running job stops before it can touch the first job's half-written results.
    out_lock = _output_lock(output_dir, say)
    out_lock.acquire()
    out_lock.start_heartbeat()
    try:
        _check_output_folder(input_path, lookup_file, output_dir, output_path, quiet)
        _say(quiet, f"  output       {os.path.abspath(output_dir)}")

        # The work folder sits BESIDE the output folder, so the output folder holds
        # only what belongs in the archive, even with --keep-work. Its stamp names
        # the model and the settings that decide a sentence's score, and nothing
        # about the input: scores are kept per sentence, so an edited input reuses
        # them.
        work = work_dir or f"{os.path.normpath(output_dir)}.work"
        stamp = {
            "store": STORE_FORMAT,
            "variant": variant,
            "weights_id": identity["weights_id"],
            "max_len": scorer.max_len,
        }
        wf = workfolder.WorkFolder(work, stamp, output_dir,
                                   protected_files=[input_path, lookup_file], say=say)
        resumed = wf.open()
        try:
            return _run_in_work(
                wf=wf, resumed=resumed, variant=variant, info=info, started=started,
                input_path=input_path, output_path=output_path,
                output_dir=output_dir, source=source, out_format=out_format,
                columns=columns, header=header, text_column=text_column,
                lookup=lookup, scorer=scorer, tokenizer=tokenizer, identity=identity,
                work=work, allow_no_industry=allow_no_industry,
                chunk_rows=chunk_rows, batch_size=batch_size,
                recalibrate=recalibrate, keep_work=keep_work, quiet=quiet,
                split_sentences=split_sentences, input_at_start=input_at_start,
                lookup_file=lookup_file)
        finally:
            wf.release()
    finally:
        out_lock.release()


def _output_lock(output_dir, say):
    """The lock of an output folder: a hidden file beside it, held for the run."""
    parent, stem = os.path.split(os.path.abspath(os.path.normpath(output_dir)))
    try:
        os.makedirs(parent, exist_ok=True)
    except OSError as exc:
        raise UserError(f"I cannot create the folder\n    {parent}\nfor the results "
                        f"({exc.strerror or exc}). Check the -o path.")
    return workfolder.RunLock(
        os.path.join(parent, f".{stem}.materia-lock"),
        os.path.join(parent, f".{stem}.materia-probe"),
        lambda holder: _output_in_use_message(output_dir, holder), say=say)


def _output_in_use_message(output_dir, holder):
    who = (f"process {holder.get('pid')} on {holder.get('host')}, started "
           f"{holder.get('started')}") if holder.get("pid") else "another run"
    return (f"Another MaterIA run is writing its results to\n"
            f"    {os.path.abspath(output_dir)}\n"
            f"right now ({who}). This run has not changed anything. Wait for that "
            f"run to finish, or give this one its own output name with -o.\n"
            f"If that run has stopped, run this command again: MaterIA takes over "
            f"once it sees that the run has ended.")


def _run_in_work(*, wf, resumed, variant, info, started, input_path, output_path,
                 output_dir, source, out_format, columns, header, text_column,
                 lookup, scorer, tokenizer, identity, work, allow_no_industry,
                 chunk_rows, batch_size, recalibrate, keep_work, quiet,
                 split_sentences, input_at_start, lookup_file):
    """run(), from the moment the work folder is held. The caller releases it."""
    split_report = None
    input_reading = _input_reading(source)

    # -------------------------------------------------------------- 2. survey
    matrix = materiality.MaterialityMatrix()
    try:
        if split_sentences:
            source, split_report = _split_into_work(source, text_column, work, quiet)
            header = tables.Table(source.columns)
        sics_column = tables.find_column(header, tables.SICS_COLUMN_CANDIDATES)
        id_columns = lookup.columns_we_can_use(header)
        key = _survey_key(source, text_column, sics_column, id_columns, lookup,
                          scorer.max_len)
        survey = _load_survey(work, key)
        if survey is None:
            # Made again from the input. Scores are kept by sentence, so this
            # costs a read of the file and no scoring.
            survey = _save_survey(work, _survey(
                source, text_column, sics_column, id_columns, lookup, matrix,
                tokenizer, scorer.max_len, work, quiet), key)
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
        # left behind would only puzzle the user. Only MaterIA's own files go.
        if not resumed:
            wf.release()
            wf.clean()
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
    _say(quiet, f"  work folder  {os.path.abspath(work)}  (a checkpoint every "
                f"{int(chunk_rows):,} sentences)")
    plan, reused, batching = _score(scorer, identity, work, n_unique,
                                    int(chunk_rows), batch_size, recalibrate, quiet)

    # ------------------------------------------------- 4. assembly and publishing
    # Results and manifest are written into a staging folder beside the output
    # folder and replace it in one step (_publish), so the folder always holds a
    # matching pair: the old one or the new one. The work folder is removed only
    # after that, so a failure here costs no scoring.
    staging, _ = _staging_paths(output_dir)
    staged_results = os.path.join(staging, os.path.basename(output_path))
    owned = _owned_output_names(output_path)
    try:
        if os.path.isdir(staging):
            _remove_tree_of_own(staging, owned)
        os.makedirs(staging)
        status_counts = _assemble(source, staged_results, out_format, text_column,
                                  sics_column, lookup, matrix, scorer, work, n_rows,
                                  n_unique, identity["stamp"], quiet)
        _check_unchanged(input_path, input_at_start)
        results_file = {"name": os.path.basename(output_path), "rows": n_rows,
                        "bytes": os.path.getsize(staged_results),
                        "sha256": _file_sha256(staged_results)}
    except OSError as exc:
        _remove_tree_of_own(staging, owned)
        raise UserError(_write_failed_message(exc, output_dir, work))
    except BaseException:
        _remove_tree_of_own(staging, owned)
        raise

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
        "output_folder": os.path.abspath(output_dir),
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
        "device": _scores_device(batching.get("devices", []), scorer.device),
        "device_this_attempt": scorer.device,
        "hardware": scorer.hardware,
        "repeat": _repeat_record(scorer, batch_size, chunk_rows, batching),
        "batch_plan": (plan.describe() if plan is not None else
                       {"source": "nothing scored in this run; every checkpoint "
                                  "was already in the work folder"}),
        "chunk_rows": int(chunk_rows),
        "work_dir": os.path.abspath(work),
        "work_dir_kept": bool(keep_work),
        "resumed": bool(resumed),
        "sentences_reused": reused,
        "started": started.isoformat(timespec="seconds"),
        "finished": _dt.datetime.now().isoformat(timespec="seconds"),
        "output_columns": _output_columns(source.columns, sics_column),
        "results_file": results_file,
        "input_reading": input_reading,
        "manifest": os.path.abspath(manifest_path_for(output_path)),
    }
    try:
        _write_manifest(staged_results, summary)
        final_dir = _publish(staging, output_dir, owned, quiet)
    except OSError as exc:
        _remove_tree_of_own(staging, owned)
        raise UserError(_write_failed_message(exc, output_dir, work))
    except BaseException:
        if os.path.isdir(staging):
            _remove_tree_of_own(staging, owned)
        raise
    if final_dir != output_dir:
        summary["output_folder"] = os.path.abspath(final_dir)
        summary["output"] = os.path.join(summary["output_folder"],
                                         os.path.basename(output_path))
        summary["manifest"] = os.path.abspath(
            manifest_path_for(summary["output"]))

    if not keep_work:
        gc.collect()   # Windows cannot delete a file that is still memory-mapped
        wf.release()
        left = wf.clean()
        if left and not quiet:
            print(f"Note: the work folder {os.path.abspath(work)} was kept, because "
                  f"it also holds files MaterIA did not write: "
                  f"{', '.join(sorted(left)[:5])}", flush=True)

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


# ---------------------------------------------------------------------------
# The work folder
# ---------------------------------------------------------------------------
# Every file in it has a MaterIA-only extension (workfolder.py), and there are two
# kinds, neither of which a hand edit can turn into a wrong score:
#
#   * The SURVEY of this input: every row's sentence, which distinct sentence each
#     row holds, and the scoring order. survey.materia records the input it was
#     made from and a SHA-256 of each file, and the survey is made again from the
#     input when any of that no longer holds. That costs one read of the file and
#     no scoring.
#   * The SCORE STORE: segments of scored sentences. A segment is a file of 16-byte
#     sentence hashes, a file of their scores, and a marker holding the model that
#     produced them and a SHA-256 of both files. A segment that fails its check is
#     removed and its sentences are scored again. The store is keyed by sentence,
#     not by row, so it survives any change to the input: a run scores only the
#     sentences the store does not hold.
TEXTS = "sentences.materia-text"            # every row's sentence, UTF-8
OFFSETS = "sentences.materia-index"         # int64 start of each row's sentence
ROW_HASHES = "row_hashes.materia-hash"      # per row; removed after the sort
CHARS = "lengths.materia-index"             # int32 length in characters per row
ROW_SENTENCE = "row_sentence.materia-index"   # row -> distinct sentence (first seen = 0)
FIRST_ROW = "first_row.materia-index"         # distinct sentence -> its first row
SCORE_ORDER = "score_order.materia-index"     # scoring position -> distinct sentence
SENTENCE_HASHES = "sentence_hashes.materia-hash"  # distinct sentence -> its hash
SURVEY = "survey.materia"                   # written last: the survey is complete
SURVEY_FILES = (TEXTS, OFFSETS, CHARS, ROW_SENTENCE, FIRST_ROW, SCORE_ORDER,
                SENTENCE_HASHES)
SPLIT = "split.materia"                     # written last: the split is complete
SPLIT_FILE = "split_sentences.materia-split"


def _save_array(path, array):
    # A file handle, so numpy does not add ".npy" to a MaterIA-only name.
    with open(path, "wb") as f:
        np.save(f, array)


def _load_array(path):
    return np.load(path, mmap_mode="r")


def _survey_key(source, text_column, sics_column, id_columns, lookup, max_len):
    """What a survey depends on. A survey made under another key is made again."""
    return {"input": _file_identity(source.path), "text_column": text_column,
            "sics_column": sics_column, "id_columns": list(id_columns),
            "lookup": (_file_identity(lookup.source_path) if lookup.source_path
                       else None),
            "max_len": int(max_len), "order": SCORING_ORDER}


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
                open(path(ROW_HASHES), "wb") as f_hash, \
                open(path(CHARS), "wb") as f_chars:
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

    return {"rows": rows, "distinct_sentences": _deduplicate(work, rows),
            "length_report": check.report(), "sics_report": report,
            "status_counts": counts, "invalid_codes": sorted(invalid),
            "overwide_rows": source.overwide_rows}


def _save_survey(work, survey, key):
    survey = dict(survey, key=key,
                  files={n: _file_sha256(os.path.join(work, n)) for n in SURVEY_FILES})
    _write_json_atomic(os.path.join(work, SURVEY), survey)
    return survey


def _load_survey(work, key):
    """A survey of this same input from an earlier attempt, or None.

    None when it was made from another version of the input (or other settings),
    or when any of its files is missing or has changed since it was written.
    """
    try:
        with open(os.path.join(work, SURVEY), encoding="utf-8") as f:
            survey = json.load(f)
        if survey.get("key") != json.loads(json.dumps(key)):
            return None
        for name in SURVEY_FILES:
            if _file_sha256(os.path.join(work, name)) != survey["files"][name]:
                return None
        return survey
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None


def _split_into_work(source, text_column, work, quiet):
    """Split the user's file into sentences inside the work folder.

    Returns (TableSource of the sentence file, split report). The sentence file is
    what every later pass reads. A Parquet input is split to Parquet, which keeps
    its column types; anything else to CSV, under a MaterIA-only file name either
    way. A finished split of the same input is reused if it is unchanged.
    """
    kind = "parquet" if source.kind == "parquet" else "csv"
    path = os.path.join(work, SPLIT_FILE)
    key = {"input": _file_identity(source.path), "text_column": text_column,
           "kind": kind}
    try:
        with open(os.path.join(work, SPLIT), encoding="utf-8") as f:
            record = json.load(f)
        if (record["key"] == key and os.path.exists(path)
                and _file_sha256(path) == record["sha256"]):
            return tables.TableSource(path, kind=kind), record["report"]
    except (OSError, ValueError, KeyError, TypeError):
        pass
    _say(quiet, "  splitting    the text into sentences ...")
    report = splitter.split_file(source, text_column, path, quiet=quiet, fmt=kind)
    _write_json_atomic(os.path.join(work, SPLIT),
                       {"key": key, "sha256": _file_sha256(path), "report": report})
    if not quiet:
        splitter.print_report(report)
    return tables.TableSource(path, kind=kind), report


def _deduplicate(work, rows):
    """Find the distinct sentences by sorting their hashes. Returns how many.

    Two sentences are the same sentence when their 16-byte BLAKE2b hashes are
    equal; a false match needs about 2**64 sentences. Sorting fixed-size hashes
    with numpy takes a few hundred MB for millions of rows, where a Python
    dictionary of the sentences themselves took several GB.
    """
    path = lambda name: os.path.join(work, name)  # noqa: E731
    if rows == 0:
        for name in (ROW_SENTENCE, FIRST_ROW, SCORE_ORDER):
            _save_array(path(name), np.zeros(0, dtype=np.int64))
        _save_array(path(SENTENCE_HASHES), np.zeros((0, 2), dtype="<u8"))
        os.remove(path(ROW_HASHES))
        return 0
    hashes = np.fromfile(path(ROW_HASHES), dtype="<u8").reshape(-1, 2)
    by_hash = np.lexsort((hashes[:, 1], hashes[:, 0]))   # stable
    ordered = hashes[by_hash]
    new = np.ones(rows, dtype=bool)
    new[1:] = np.any(ordered[1:] != ordered[:-1], axis=1)
    del ordered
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
    _save_array(path(ROW_SENTENCE), sentence_of_group[row_group])
    _save_array(path(FIRST_ROW), first_row)
    _save_array(path(SENTENCE_HASHES), np.ascontiguousarray(hashes[first_row]))
    del row_group, rank, sentence_of_group, first, hashes

    # Scoring order: longest first, so a batch that does not fit fails in the
    # first minute; ties in order of first appearance, so the order is fixed.
    chars = np.fromfile(path(CHARS), dtype="<i4")[first_row].astype(np.int64)
    score_order = np.lexsort((np.arange(len(first_row)), -chars))
    _save_array(path(SCORE_ORDER), score_order)
    os.remove(path(ROW_HASHES))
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


# ---------------------------------------------------------------- score store
def _segment_path(work, part, seg, kind):
    return os.path.join(work, f"seg_{part}_{seg:05d}.materia-{kind}")


def _segment_ids(work, part):
    prefix = f"seg_{part}_"
    ids = set()
    for name in os.listdir(work):
        if name.startswith(prefix) and ".materia-" in name:
            try:
                ids.add(int(name[len(prefix):].split(".", 1)[0]))
            except ValueError:
                continue
    return sorted(ids)


def _model_key(identity, scorer, part):
    """What decides a part's scores. A segment made under another key is not used."""
    return {"weights_id": identity["weights_id"], "max_len": int(scorer.max_len),
            "part": part, "codes": list(scorer.part_codes(part))}


def _load_store(work, part, n_codes, model_key):
    """The segments of `part` that pass their check: [(segment id, rows)].

    A segment without its marker (the run stopped while writing it), with files
    of the wrong size, with contents that no longer match the marker's SHA-256, or
    made by another model, is removed.
    """
    valid = []
    for seg in _segment_ids(work, part):
        files = {k: _segment_path(work, part, seg, k)
                 for k in ("hash", "scores", "done")}
        try:
            with open(files["done"], encoding="utf-8") as f:
                marker = json.load(f)
            n = int(marker["rows"])
            ok = (marker["model"] == model_key
                  and os.path.getsize(files["hash"]) == 16 * n
                  and os.path.getsize(files["scores"]) == 8 * n_codes * n
                  and _file_sha256(files["hash"]) == marker["sha256_hash"]
                  and _file_sha256(files["scores"]) == marker["sha256_scores"])
        except (OSError, ValueError, KeyError, TypeError):
            ok = False
        if ok:
            valid.append((seg, n, marker.get("batching")))
        else:
            for f in files.values():
                if os.path.exists(f):
                    os.remove(f)
    return valid


def _store_index(work, part, segments):
    """Sorted sentence hashes of the store, with where each one's scores are."""
    if not segments:
        empty = np.zeros(0, dtype="<u8")
        return empty, empty, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    keys = np.concatenate([np.fromfile(_segment_path(work, part, s, "hash"),
                                       dtype="<u8").reshape(-1, 2)
                           for s, _, _ in segments])
    seg = np.concatenate([np.full(n, s, dtype=np.int64) for s, n, _ in segments])
    off = np.concatenate([np.arange(n, dtype=np.int64) for _, n, _ in segments])
    order = np.lexsort((keys[:, 1], keys[:, 0]))
    return keys[order, 0], keys[order, 1], seg[order], off[order]


def _lookup(index, query):
    """For each 16-byte hash in `query`: found?, its segment, its row in it."""
    a, b, seg, off = index
    n = len(query)
    found = np.zeros(n, dtype=bool)
    where_seg = np.full(n, -1, dtype=np.int64)
    where_off = np.zeros(n, dtype=np.int64)
    if n == 0 or len(a) == 0:
        return found, where_seg, where_off
    lo = np.searchsorted(a, query[:, 0], side="left")
    hi = np.searchsorted(a, query[:, 0], side="right")
    one = np.flatnonzero(hi - lo == 1)
    hit = one[b[lo[one]] == query[one, 1]]
    found[hit] = True
    where_seg[hit] = seg[lo[hit]]
    where_off[hit] = off[lo[hit]]
    # The first 8 bytes of two different hashes agree about once in 2**64 pairs;
    # then the second 8 bytes decide.
    for i in np.flatnonzero(hi - lo > 1):
        for j in range(lo[i], hi[i]):
            if b[j] == query[i, 1]:
                found[i], where_seg[i], where_off[i] = True, seg[j], off[j]
                break
    return found, where_seg, where_off


def _write_segment(work, part, seg, hashes, scores, model_key, batching):
    """Write one segment; the marker last, so a half-written segment has none."""
    paths = {k: _segment_path(work, part, seg, k) for k in ("hash", "scores", "done")}
    for kind, data in (("hash", np.ascontiguousarray(hashes, dtype="<u8")),
                       ("scores", np.ascontiguousarray(scores, dtype="<f8"))):
        with open(paths[kind], "wb") as f:
            f.write(data.tobytes())
            f.flush()
            os.fsync(f.fileno())
    _write_json_atomic(paths["done"], {
        "model": model_key, "rows": int(len(hashes)), "batching": batching,
        "sha256_hash": _file_sha256(paths["hash"]),
        "sha256_scores": _file_sha256(paths["scores"])})


def _device_record(scorer):
    """The device a segment was scored on, in the detail that can change a score.

    The graphics card and the processor differ in the last digits (up to about
    0.005 measured), and so may two models of graphics card, another precision,
    or other versions of torch and CUDA. A checkpoint carries this record, so a
    run resumed on another device can say which scores came from where."""
    from .scoring import _autocast_dtype
    torch = scoring_torch()
    gpu = scorer.device == "cuda"
    dtype = _autocast_dtype(scorer.device)
    return {"kind": "graphics card" if gpu else "processor",
            "name": scorer.hardware.get("name") if gpu else None,
            "precision": (f"{str(dtype).replace('torch.', '')} autocast"
                          if dtype is not None else "float32"),
            "torch": getattr(torch, "__version__", None),
            "cuda": getattr(getattr(torch, "version", None), "cuda", None) if gpu else None}


NOT_RECORDED = {"kind": "not recorded"}


def _scores_device(devices, this_attempt):
    """The manifest's "device": where the scores in the output came from.

    A resumed run can reuse scores from another device, so this is not always
    the device of this attempt (that is "device_this_attempt"); "repeat" ->
    "devices" has the count for each device."""
    kinds = {(d.get("device") or NOT_RECORDED).get("kind")
             for d in devices if d.get("sentences")}
    if not kinds:
        return this_attempt
    if kinds == {"graphics card"}:
        return "cuda"
    if kinds == {"processor"}:
        return "cpu"
    if kinds == {"not recorded"}:
        return "not recorded"
    return "mixed (see repeat.devices)"


def _device_key(record):
    return json.dumps(record or NOT_RECORDED, sort_keys=True)


def _describe_device(record):
    record = record or NOT_RECORDED
    if record.get("kind") == "graphics card":
        return f"the graphics card ({record.get('name')}, {record.get('precision')})"
    if record.get("kind") == "processor":
        return "the processor"
    return "a device that the checkpoint does not record"


def _location_path(work, part):
    return os.path.join(work, f"location_{part}.materia-index")


def _score(scorer, identity, work, n_unique, chunk_rows, batch_size, recalibrate,
           quiet):
    """Pass 2: make sure every distinct sentence has its scores in the store.

    Sentences already in the store, from an earlier attempt at this run or at a
    run on another version of the input, are not scored again. The others are
    scored in the fixed scoring order, in segments of `chunk_rows`, so a run that
    is interrupted and resumed forms the same batches as one that is not.

    Writes, for each part, where each distinct sentence's scores are. Returns
    (the BatchPlan used or None, {part: sentences reused}).
    """
    hashes = _load_array(os.path.join(work, SENTENCE_HASHES))
    score_order = _load_array(os.path.join(work, SCORE_ORDER))
    first_row = _load_array(os.path.join(work, FIRST_ROW))
    sentences = _Sentences(work)

    # What decides the batches, besides the batch plan: the order the sentences
    # are scored in and the checkpoint size. A segment records both, so a run can
    # tell whether every score it uses was computed in the batches it would form.
    order_digest = hashlib.sha256(
        np.ascontiguousarray(np.asarray(hashes)[np.asarray(score_order)]).tobytes()
    ).hexdigest()
    device = _device_record(scorer)
    here = _device_key(device)
    located, reused, batchings = {}, {}, {}
    devices = {here: {"device": device, "sentences": 0}}
    for name in scorer.parts:
        key = _model_key(identity, scorer, name)
        segments = _load_store(work, name, len(scorer.part_codes(name)), key)
        found, seg, off = _lookup(_store_index(work, name, segments), hashes)
        located[name] = (key, found, seg, off,
                         max([s for s, _, _ in segments], default=-1) + 1)
        reused[name] = int(found.sum())
        used = set(np.unique(seg[found]).tolist())
        batchings[name] = [b for s, _, b in segments if s in used]
        # Which device each reused sentence was scored on.
        seg_device = {s: (b or {}).get("device") for s, _, b in segments}
        ids, counts = np.unique(seg[found], return_counts=True)
        for s, c in zip(ids.tolist(), counts.tolist()):
            record = seg_device.get(s) or NOT_RECORDED
            entry = devices.setdefault(_device_key(record),
                                       {"device": record, "sentences": 0})
            entry["sentences"] += int(c)
        devices[here]["sentences"] += int(len(found) - found.sum())
    total = n_unique * len(scorer.parts)
    done_before = sum(reused.values())
    if done_before and not quiet:
        print(f"Reusing: {done_before:,} of {total:,} sentence scorings are already "
              f"in the work folder and are not scored again.", flush=True)
    elsewhere = {k: v for k, v in devices.items() if k != here and v["sentences"]}
    if elsewhere and devices[here]["sentences"] and not quiet:
        lines = [f"Note: {v['sentences']:,} of {total:,} sentences were scored on "
                 f"{_describe_device(v['device'])} in an earlier attempt."
                 for v in elsewhere.values()]
        print("\n".join(lines) + "\n"
              f"This attempt uses {_describe_device(device)}. Scores from different "
              f"devices can differ in the last digits (up to about 0.005 measured\n"
              f"between a graphics card and a processor). The manifest records how "
              f"many sentences each device scored. To score every sentence on one\n"
              f"device, delete the work folder and start again"
              + (", or add --use-cpu" if device["kind"] != "processor" else "")
              + ".", flush=True)

    plan = None
    progress = _progress_bar(total, not quiet, initial=done_before)
    try:
        for name in scorer.parts:
            key, found, seg, off, next_seg = located[name]
            missing = np.asarray(score_order)[~found[np.asarray(score_order)]]
            if len(missing):
                group = scorer.load_group(name)
                try:
                    if plan is None:
                        if progress is not None:
                            progress.clear()
                        plan = calibration.plan_for(group, len(missing), batch_size,
                                                    recalibrate, quiet)
                    for lo in range(0, len(missing), chunk_rows):
                        ids = missing[lo:lo + chunk_rows]
                        texts = sentences.get(first_row[ids])
                        backoffs = plan.backoffs
                        scores = scorer.score_group(group, texts, plan, progress)
                        batching = {"order": order_digest, "chunk_rows": chunk_rows,
                                    "max_batch": plan.max_batch,
                                    "max_tokens": plan.max_tokens,
                                    "source": plan.source,
                                    "halved": plan.backoffs != backoffs,
                                    "device": device}
                        _write_segment(work, name, next_seg, hashes[ids], scores, key,
                                       batching)
                        batchings[name].append(batching)
                        seg[ids] = next_seg
                        off[ids] = np.arange(len(ids))
                        next_seg += 1
                finally:
                    group.release()
            if np.any(seg < 0):
                raise RuntimeError("internal error: a sentence has no scores")
            _save_array(_location_path(work, name), np.stack([seg, off]))
    finally:
        if progress is not None:
            progress.close()
        del sentences, score_order, first_row, hashes
    return plan, reused, {"order": order_digest, "chunk_rows": chunk_rows,
                          "segments": batchings,
                          "devices": [v for v in devices.values() if v["sentences"]]}


class _StoreReader:
    """Reads the scores of distinct sentences of one part from the store."""

    def __init__(self, work, part, n_codes):
        self.work, self.part, self.n_codes = work, part, n_codes
        location = _load_array(_location_path(work, part))
        self.seg, self.off = location[0], location[1]
        self._open = {}

    def _segment(self, seg):
        if seg not in self._open:
            path = _segment_path(self.work, self.part, int(seg), "scores")
            rows = os.path.getsize(path) // (8 * self.n_codes)
            self._open[seg] = np.memmap(path, dtype="<f8", mode="r",
                                        shape=(rows, self.n_codes))
        return self._open[seg]

    def get(self, ids):
        out = np.empty((len(ids), self.n_codes), dtype=np.float64)
        segs, offs = np.asarray(self.seg[ids]), np.asarray(self.off[ids])
        for s in np.unique(segs):
            mask = segs == s
            out[mask] = self._segment(s)[offs[mask]]
        return out

    def close(self):
        self._open.clear()


def _write_json_atomic(path, data):
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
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
    stores = [(np.asarray([index_of[c] for c in scorer.part_codes(name)]),
               _StoreReader(work, name, len(scorer.part_codes(name))))
              for name in scorer.parts]
    row_sentence = _load_array(os.path.join(work, ROW_SENTENCE))
    # The sentences as the survey read them. Every row read now must hold the
    # same sentence, or its scores would be attached to a different sentence.
    surveyed = _Sentences(work)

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
            texts = _texts(chunk, text_column)
            before = surveyed.get(range(row, row + n))
            if texts != before:
                bad = row + next(i for i in range(n) if texts[i] != before[i])
                raise UserError(
                    f"'{source.path}' changed while it was being scored: data row "
                    f"{bad + 1:,} no longer holds the sentence that was scored for "
                    f"it. No results were written. Leave the file unchanged while "
                    f"MaterIA runs, and run the same command again: the sentences "
                    f"already scored are kept, and only new ones are scored.")
            ids = np.asarray(row_sentence[row:row + n])
            row += n
            scores = np.zeros((n, len(CODES)), dtype=np.float64)
            for cols, store in stores:
                scores[:, cols] = store.get(ids)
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
        for _, store in stores:
            store.close()
        del stores, row_sentence, surveyed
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


def _check_output_folder(input_path, lookup_file, output_dir, output_path, quiet):
    """Everything about the output folder that must hold before any work starts.

    A run replaces its output folder as a whole (see _publish), so the folder may
    hold nothing but one run's results and manifest, and none of the user's input.
    """
    manifest_path = manifest_path_for(output_path)
    for label, path in (("input file", input_path), ("lookup table", lookup_file)):
        if not path or not os.path.exists(path):
            continue
        if (tables.same_file(path, output_path) or tables.same_file(path, manifest_path)
                or workfolder._inside(path, output_dir)):
            raise UserError(
                f"Your {label}\n    {os.path.abspath(path)}\nis inside the output "
                f"folder\n    {os.path.abspath(output_dir)}\nwhich this run replaces "
                f"with its results. Choose a different name with -o.")
    _recover_interrupted_publish(output_dir, _owned_output_names(output_path), quiet)
    if os.path.exists(output_dir) and not os.path.isdir(output_dir):
        raise UserError(f"The results go into a folder named '{output_dir}', but a "
                        f"file of that name already exists. Choose a different name "
                        f"with -o.")
    if os.path.isdir(output_dir):
        mine = {os.path.basename(output_path), os.path.basename(manifest_path)}
        other = sorted(n for n in os.listdir(output_dir) if n not in mine)
        if other:
            shown = ", ".join(other[:5]) + (" ..." if len(other) > 5 else "")
            raise UserError(
                f"The output folder\n    {os.path.abspath(output_dir)}\nalready "
                f"holds other files: {shown}\nAn output folder holds one run: its "
                f"results file and that file's manifest. This run would leave those "
                f"files beside a manifest that does not describe them. Choose a "
                f"different name with -o, or move those files out of the folder.")


def _staging_paths(output_dir):
    """The two sibling folders used to replace an output folder as one unit."""
    parent, stem = os.path.split(os.path.normpath(output_dir))
    return (os.path.join(parent, f".{stem}.materia-new"),
            os.path.join(parent, f".{stem}.materia-old"))


def _recover_interrupted_publish(output_dir, owned, quiet):
    """Undo what an interrupted _publish left: the old folder set aside, a new one
    half-written. The old results are put back; the half-written ones are removed."""
    new, old = _staging_paths(output_dir)
    if os.path.isdir(old):
        if not os.path.exists(output_dir):
            os.rename(old, output_dir)
            _say(quiet, f"Note: an earlier run was interrupted while replacing "
                        f"{output_dir}; its previous results were put back.")
        else:
            _remove_tree_of_own(old, owned)
    if os.path.isdir(new):
        _remove_tree_of_own(new, owned)


def _remove_tree_of_own(folder, owned):
    """Remove a staging folder's files of this run's names, then the folder if it
    is empty. A file of any other name is left where it is."""
    if not os.path.isdir(folder):
        return
    for name in os.listdir(folder):
        full = os.path.join(folder, name)
        if name in owned and os.path.isfile(full):
            os.remove(full)
    try:
        os.rmdir(folder)
    except OSError:
        pass


def output_location(requested, label):
    """Where the results go.

    `-o scored.csv` with the label "MaterIA-Large-v1.0.0" gives the folder
    `scored_MaterIA-Large-v1.0.0` holding `scored_MaterIA-Large-v1.0.0.csv` and its
    manifest. The folder holds one run, and its name and every file name in it
    carry the model version. A name that already ends in the label is not labelled
    twice, so `-o scored_MaterIA-Large-v1.0.0.csv` writes to the same place.
    """
    requested = os.path.normpath(requested)
    parent, name = os.path.split(requested)
    stem, ext = os.path.splitext(name)
    if not stem:
        raise UserError(f"'{requested}' is not a file name. Give the output as a "
                        f"file name such as -o scored.csv.")
    if not stem.endswith(f"_{label}"):
        stem = f"{stem}_{label}"
    folder = os.path.join(parent, stem)
    return folder, os.path.join(folder, stem + ext)


def manifest_path_for(output_path):
    """The manifest beside a results file: 'scored/scored.manifest.json'."""
    base, _ = os.path.splitext(output_path)
    return f"{base}.manifest.json"


def _write_manifest(output_path, summary):
    path = manifest_path_for(output_path)
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(tmp, path)
    return os.path.abspath(path)


def _owned_output_names(output_path):
    """The only file names a run ever writes into its output folder."""
    results = os.path.basename(output_path)
    manifest = os.path.basename(manifest_path_for(output_path))
    return {results, f"{results}.partial", manifest, f"{manifest}.tmp"}


def _publish(staging, output_dir, owned, quiet):
    """Replace the output folder by the staging folder, as one unit.

    Returns the folder the results ended up in: `output_dir`, or, if files that
    are not this run's appeared in the output folder while the run was working, a
    new dated folder beside it, so that nothing of the user's is moved or removed.
    """
    _fsync_dir(staging)
    parent = os.path.dirname(os.path.abspath(output_dir))
    _, old = _staging_paths(output_dir)
    if os.path.isdir(output_dir):
        other = [n for n in os.listdir(output_dir) if n not in owned]
        if other:
            target = f"{output_dir}_{_dt.datetime.now():%Y%m%d-%H%M%S}"
            os.rename(staging, target)
            _fsync_dir(parent)
            if not quiet:
                print(f"Note: {output_dir} gained other files while this run worked "
                      f"({', '.join(sorted(other)[:5])}), so it was left as it is and "
                      f"the results were written to {target}.", flush=True)
            return target
        os.rename(output_dir, old)
        try:
            os.rename(staging, output_dir)
        except OSError:
            os.rename(old, output_dir)       # put the previous results back
            raise
        _fsync_dir(parent)
        _remove_tree_of_own(old, owned)
    else:
        os.rename(staging, output_dir)
        _fsync_dir(parent)
    return output_dir


def _fsync_dir(path):
    """Make a rename durable. Not possible (or needed) on Windows."""
    if os.name == "nt":
        return
    try:
        fd = os.open(path, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError:
        pass
    finally:
        os.close(fd)


def _file_sha256(path, block=1 << 22):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(block)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _check_unchanged(input_path, recorded):
    """Stop if the input file was changed after this run started reading it."""
    now = _file_identity(input_path)
    if (now["bytes"], now["mtime_ns"]) != (recorded["bytes"], recorded["mtime_ns"]):
        raise UserError(
            f"'{input_path}' was changed while it was being scored, so the scores "
            f"may belong to other rows. No results were written; your previous "
            f"results, if any, are untouched. Save the file, leave it alone, and run "
            f"the same command again: the sentences already scored are kept, and "
            f"only new ones are scored.")


def _write_failed_message(exc, output_dir, work):
    import errno
    full = getattr(exc, "errno", None) in (errno.ENOSPC, getattr(errno, "EDQUOT", -1))
    advice = " (free some disk space, or ask for more quota)" if full else ""
    return (f"Writing the results failed: {exc.strerror or exc}"
            + (f" ({exc.filename})" if getattr(exc, "filename", None) else "") + ".\n"
            f"Nothing in {os.path.abspath(output_dir)} was changed: if it held earlier "
            f"results, they are still there, with their own manifest.\n"
            f"The scores computed so far are kept in the work folder\n"
            f"    {os.path.abspath(work)}\n"
            f"so once the problem is solved{advice}, the same command finishes "
            f"without scoring again.")


def _repeat_record(scorer, batch_size, chunk_rows, batching):
    """Whether another run can give exactly these scores, and how.

    The same model version and the same settings give the same scores, digit for
    digit, on the same kind of processor. Exactly the same batches are needed for
    that, so the record says whether every score in this run was computed in the
    batches a repeat would form: one batch size chosen with --batch-size, never
    halved, the same scoring order (the same input) and the same checkpoint size.
    """
    import platform
    torch = scoring_torch()
    software = {"python": platform.python_version(), "numpy": np.__version__,
                "torch": getattr(torch, "__version__", None),
                "cuda": getattr(getattr(torch, "version", None), "cuda", None)}
    try:
        import transformers
        software["transformers"] = transformers.__version__
    except ImportError:
        pass
    processor = "graphics card" if scorer.device == "cuda" else "processor"
    device_name = scorer.hardware.get("name") if scorer.device == "cuda" else None
    devices = batching.get("devices", [])
    if len(devices) == 1 and devices[0]["device"].get("kind") in ("graphics card",
                                                                   "processor"):
        # Every score came from one device, which may not be this run's: a run
        # that only reused the scores of an earlier attempt names that device.
        processor = devices[0]["device"]["kind"]
        device_name = devices[0]["device"].get("name")
    used = [b for part in batching["segments"].values() for b in part]
    kinds = {(b.get("max_batch"), b.get("max_tokens"), b.get("source")) for b in used}
    reasons = []
    if batch_size is None:
        reasons.append("its batch size was measured on this machine; choose one "
                       "with --batch-size")
    if any(b.get("halved") for b in used):
        reasons.append("its batches were halved when the GPU ran out of memory; run "
                       "on a GPU that nothing else is using")
    if len(kinds) > 1 or any(b.get("source") != "--batch-size" for b in used
                             if batch_size is not None):
        reasons.append("its scores were computed with different batch sizes")
    if any(d["device"].get("kind") == "not recorded" for d in devices):
        reasons.append("some scores come from checkpoints that do not record their "
                       "device; use a new work folder")
    if len(devices) > 1:
        reasons.append("its scores come from more than one device ("
                       + "; ".join(f"{d['sentences']:,} sentences on "
                                   f"{_describe_device(d['device'])}"
                                   for d in batching["devices"])
                       + "); scores from different devices can differ in the "
                         "last digits")
    if any(b.get("order") != batching["order"]
           or b.get("chunk_rows") != batching["chunk_rows"] for b in used):
        reasons.append("some scores were kept from an attempt on another version of "
                       "the input or with another --chunk-rows; use a new work folder")
    options = f"--batch-size {int(batch_size)}" if batch_size is not None else ""
    if int(chunk_rows) != DEFAULT_CHUNK_ROWS:
        options += f" --chunk-rows {int(chunk_rows)}"
    exact = not reasons
    advice = (f"same model version, {options.strip()}, on a {processor}" if exact
              else "not exactly: " + "; ".join(reasons))
    return {"exact": exact, "batch_size": batch_size, "chunk_rows": int(chunk_rows),
            "processor": processor, "device_name": device_name,
            "software": software, "devices": batching.get("devices", []),
            "advice": advice, "reasons": reasons}


def scoring_torch():
    from .scoring import _torch
    return _torch()


def _print_reading_notes(source, quiet):
    """Say how the file was read when that was anything but plain."""
    if quiet:
        return
    note = (source.encoding_report or {}).get("note")
    if note:
        print(f"Note: {note}", flush=True)
    if source.sheets_skipped:
        print(f"Note: only the first worksheet, '{source.sheet_read}', is read. "
              f"Not read: {', '.join(repr(n) for n in source.sheets_skipped)}. To "
              f"score another sheet, move it to the front in Excel, or save it as "
              f"its own .csv file.", flush=True)


def _input_reading(source):
    """How the input file was read, for the manifest."""
    return {"encoding": source.encoding_report,
            "excel_sheet_read": source.sheet_read,
            "excel_sheets_skipped": source.sheets_skipped}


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
    repeat = summary.get("repeat") or {}
    if repeat.get("advice"):
        print(f"  to repeat exactly    {repeat['advice']}")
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
    print(f"  output folder        {summary['output_folder']}")
    print(f"    results            {os.path.basename(summary['output'])}")
    print(f"    run details        {os.path.basename(summary['manifest'])}")
    print("  Keep the whole folder: the run details record the weights, the")
    print("  materiality mapping and the settings that produced these results.")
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
                        help="the results file (.csv, .xlsx or .parquet). It is written, with "
                             "its manifest, into a folder of the same name: "
                             "-o scored.csv writes scored/scored.csv and "
                             "scored/scored.manifest.json")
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
                             f"(default: $MATERIA_{variant.upper()}_DIR, else "
                             f"model/{info['folder_name']} in the program folder)")
    parser.add_argument("--split-sentences", action="store_true",
                        help="split each row's text into sentences first and score "
                             "the sentences. The output then has one row per "
                             "sentence, with 'document_index' and 'sentence_index'. "
                             "Off unless given: without it every row is scored as "
                             "it is, which is what you want for short paragraphs")
    parser.add_argument("--use-cpu", action="store_true",
                        help="score on the processor, even on a machine with a GPU. "
                             "materia-large needs it on a machine without a GPU of "
                             "4 GB or more (about 20,000 sentences an hour on an "
                             "8-core desktop)")
    parser.add_argument("--allow-no-industry", action="store_true",
                        help="write the 26 scores even if no row can be matched to an "
                             "industry (the materiality columns are then all 0)")
    parser.add_argument("--work-dir", default=None,
                        help="where checkpoints go while the run is in progress "
                             "(default: <output file>.work, beside the output "
                             "folder). Rerunning the same command resumes "
                             "from them")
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
            batch_size=args.batch_size, use_cpu=args.use_cpu,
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
