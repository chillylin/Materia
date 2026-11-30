"""Sentence splitter -- the splitter that built MaterIA's own training corpus.

Ported from the SEC corpus pipeline: `clean_text()`, `split_sentences()` and
`_regex_split_block()` in `anonymize_10Q_parquet.py`, the module that
`MLM/scripts/reanonymize.py` imports for its splitter when it rebuilds the v1.0
adaptation corpus from the raw filings. So a document split here is cut where the
model's own corpus was cut. It is a rule over punctuation, uses only the standard
library, and needs no extra package.

What it does, in order, to each document:

1. repairs mojibake ("â€™" for an apostrophe, "Â " for a non-breaking space);
2. removes zero-width characters and folds non-breaking and other odd spaces to a
   plain space;
3. turns every bullet glyph into a hard break, so a bulleted list becomes one
   sentence per item instead of one long run-on sentence;
4. treats every line break as a hard break, then splits each line at '.', '!' or
   '?' followed by whitespace and a capital, digit, quote or bracket. A '.' after a
   known abbreviation ("Inc.", "Dr.", "e.g.") or a single letter ("J.") is not a
   boundary.

Three deliberate differences from the corpus code, each because a scoring tool is
not a corpus builder:

* A line break followed by a lowercase letter is joined with a space, not broken.
  Text pasted from a PDF or a word-wrapped cell breaks lines inside sentences; SEC
  filings did not. Bullets are converted after this join, so a list item that
  starts in lowercase still starts a new sentence.
* No minimum length. The corpus dropped pieces shorter than 15 characters, which
  suits language-model training. Here every piece is kept, because a scoring tool
  must not lose text the user gave it.
* Mojibake is repaired with the corpus code's own fallback table only, never with
  `ftfy` even when installed, so the same file splits the same way on every
  machine.
"""

import argparse
import os
import re
import sys

from . import tables
from .tables import UserError

# Rows read from the input per step. Bounds memory; changes no result.
READ_ROWS = 100_000

# The two columns the split adds. Both count from 0.
SENTENCE_INDEX_COLUMN = "sentence_index"
DOCUMENT_INDEX_COLUMN = "document_index"

# ---------------------------------------------------------------------------
# Cleaning -- verbatim from the corpus pipeline
# ---------------------------------------------------------------------------
_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍⁠﻿"), None)
_SPACE_LIKE = {ord(c): " " for c in
               "       　\t"}
# Glyphs that START a new list item -> force a HARD sentence break.
_BULLETS = ("•‣⁃∙▪●○■◦‧"
            "·☒☑☐▶◆⁌⁍✱")
_BULLET_RE = re.compile("[" + re.escape(_BULLETS) + "]")

# UTF-8 read as cp1252. Order matters (longest first).
_MOJIBAKE = [
    ("â€™", "’"), ("â€˜", "‘"),
    ("â€œ", "“"), ("â€\x9d", "”"), ("â€\x9c", "“"),
    ("â€”", "—"), ("â€“", "–"),
    ("â€¢", "•"), ("â€¦", "…"),
    ("â€", "”"),                        # bare trailing double-quote
    ("Â\xa0", " "), ("Â ", " "), ("Â", ""),  # NBSP mojibake -> space; stray Â
    ("Ã©", "é"), ("Ã¨", "è"), ("Ã±", "ñ"), ("Ã¼", "ü"), ("Ã¶", "ö"),
]

# Not in the corpus code; see the module docstring.
_NEWLINES = re.compile(r"\r\n?")
_SOFT_WRAP = re.compile(r"[ ]*\n[ ]*(?=[a-z])")


def repair_mojibake(s):
    """Fix text that was UTF-8 but got decoded as cp1252/Latin-1.

    Only touches strings that carry the tell-tale markers, so clean text passes
    through untouched.
    """
    if not ("Â" in s or "Ã" in s or "â€" in s):
        return s
    for bad, good in _MOJIBAKE:
        if bad in s:
            s = s.replace(bad, good)
    return s


def clean_text(s):
    """Encoding repair + hazard normalisation, run before splitting."""
    s = repair_mojibake(s)
    s = s.translate(_ZERO_WIDTH)          # drop zero-width chars
    s = s.translate(_SPACE_LIKE)          # NBSP/odd spaces -> normal space
    s = _NEWLINES.sub("\n", s)
    s = _SOFT_WRAP.sub(" ", s)            # a wrapped line is not a break
    s = _BULLET_RE.sub("\n", s)           # bullets -> hard break
    return s


# ---------------------------------------------------------------------------
# Splitting -- verbatim from the corpus pipeline
# ---------------------------------------------------------------------------
_ABBR = {
    "inc", "corp", "co", "ltd", "llc", "llp", "lp", "plc", "gmbh", "sa", "ag",
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "ave", "rd", "no", "nos",
    "vs", "etc", "al", "fig", "figs", "pp", "sec", "secs", "art", "dept",
    "u.s", "u.k", "e.g", "i.e", "cf", "approx", "est", "ca",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec",
}
_MULTISPACE = re.compile(r"\s+")
# Candidate boundary: sentence-final punctuation (+ optional close-quote/paren),
# whitespace, then something that can START a sentence.
_SENT_CAND = re.compile(r'([.!?])(["\')\]”’]?)(\s+)(?=[A-Z0-9"“‘(\[])')
_ALPHA_TAIL = re.compile(r'([A-Za-z]+)$')


def _regex_split_block(block):
    """Split one newline-free block into sentences. A '.' candidate is REJECTED
    as a boundary when the word before it is a known abbreviation or a single
    letter (initials like 'J.' / 'U.S.'); '!' and '?' always split. Decimals
    and 'U.S.' need no special-casing -- they have no space after the dot, so
    they never match _SENT_CAND in the first place."""
    out, start = [], 0
    for mm in _SENT_CAND.finditer(block):
        if block[mm.start(1)] == '.':                # only dots can be abbrevs
            wm = _ALPHA_TAIL.search(block, start, mm.start(1))
            if wm and (len(wm.group(1)) == 1 or wm.group(1).lower() in _ABBR):
                continue                             # not a real boundary
        out.append(block[start:mm.end(2)])           # include the punctuation
        start = mm.end(3)                            # skip the whitespace
    if start < len(block):
        out.append(block[start:])
    return out


def split_sentences(text):
    """The sentences of one document, in order. Blank text gives an empty list.

    Newlines (including bullet-derived ones) are hard breaks; each sentence has
    its internal whitespace collapsed to single spaces.
    """
    out = []
    for block in clean_text("" if text is None else str(text)).split("\n"):
        if not block.strip():
            continue
        for piece in _regex_split_block(block):
            piece = _MULTISPACE.sub(" ", piece).strip()
            if piece:
                out.append(piece)
    return out


def split_sentences_batch(texts):
    """One list of sentences per input text, same length and order as the input."""
    return [split_sentences(t) for t in texts]


def split_one(text):
    """Split a single string."""
    return split_sentences(text)


# ---------------------------------------------------------------------------
# Tables and files
# ---------------------------------------------------------------------------
def _split_chunk(chunk, text_column, first_document):
    """Explode one chunk of documents. Returns (Table, parent row per output row,
    number of blank documents).

    A document with no text keeps one row with empty text, so every input row is
    still in the output and `document_index` has no gaps.
    """
    carried = [c for c in chunk.columns
               if c not in (SENTENCE_INDEX_COLUMN, DOCUMENT_INDEX_COLUMN)]
    columns = carried + [c for c in (DOCUMENT_INDEX_COLUMN, SENTENCE_INDEX_COLUMN)
                         if c not in carried]
    out = {name: [] for name in columns}
    parents, blank = [], 0
    for i, text in enumerate(chunk.get(text_column)):
        sentences = split_sentences(text)
        if not sentences:
            sentences, blank = [""], blank + 1
        for position, sentence in enumerate(sentences):
            for name in carried:
                out[name].append(sentence if name == text_column
                                 else chunk.get(name)[i])
            out[DOCUMENT_INDEX_COLUMN].append(first_document + i)
            out[SENTENCE_INDEX_COLUMN].append(position)
            parents.append(i)
    return tables.Table(columns, out), parents, blank


def split_table(table, text_column):
    """Explode a whole in-memory table of documents into a table of sentences.

    Every other column is carried down onto each sentence. Two columns are added:
    `document_index`, the input row each sentence came from, and `sentence_index`,
    its position within that row. An input that already has either column has its
    values replaced: they describe a row grouping that no longer exists.
    """
    if not table.has(text_column):
        raise UserError(f"the table has no column '{text_column}'")
    out, _, _ = _split_chunk(table, text_column, 0)
    return out


def split_file(source, text_column, output_path, quiet=True, fmt=None):
    """Split a whole file of documents into a file of sentences, chunk by chunk.

    `source` is a tables.TableSource. A Parquet input keeps its column types,
    because the carried columns are copied row by row from the input's own
    Arrow table. `fmt` overrides the format the file name implies (the work
    folder's split file has a MaterIA-only extension). Returns a report dict.
    """
    fmt = fmt or tables.output_format(output_path)
    native = source.kind == "parquet" and fmt == "parquet"
    replaced = [c for c in (DOCUMENT_INDEX_COLUMN, SENTENCE_INDEX_COLUMN)
                if c in source.columns]
    carried = [c for c in source.columns if c not in replaced]
    columns = carried + [DOCUMENT_INDEX_COLUMN, SENTENCE_INDEX_COLUMN]
    column_types = None
    if fmt == "parquet":
        pa = tables._pyarrow()
        column_types = {DOCUMENT_INDEX_COLUMN: pa.int64(),
                        SENTENCE_INDEX_COLUMN: pa.int64()}

    sink = tables.TableSink(output_path, fmt, columns, column_types)
    documents = sentences = blank = 0
    progress = None
    if not quiet:
        from .scoring import _progress_bar
        progress = _progress_bar(source.n_rows, True, desc="splitting", unit="doc")
    try:
        for chunk, arrow in source.chunks(READ_ROWS, native=native):
            out, parents, chunk_blank = _split_chunk(chunk, text_column, documents)
            if arrow is not None:
                # Only the split text and the two new columns come from `out`; every
                # other column is the input's own, repeated per sentence.
                taken = arrow.take(tables._pyarrow().array(parents, type="int64"))
                out = tables.Table(
                    [text_column, DOCUMENT_INDEX_COLUMN, SENTENCE_INDEX_COLUMN],
                    {c: out.get(c) for c in (text_column, DOCUMENT_INDEX_COLUMN,
                                             SENTENCE_INDEX_COLUMN)})
                sink.write(out, taken)
            else:
                sink.write(out)
            documents += chunk.n_rows
            sentences += out.n_rows
            blank += chunk_blank
            if progress is not None:
                progress.update(chunk.n_rows)
    except BaseException:
        sink.abort()
        raise
    finally:
        if progress is not None:
            progress.close()
    sink.close()
    return {"documents_in": documents, "sentences_out": sentences,
            "blank_documents": blank, "replaced_columns": replaced,
            "overwide_rows": source.overwide_rows,
            "splitter": "MaterIA corpus rule splitter (regex, no model)"}


def print_report(report):
    """The lines both commands print after a split. Never silenced: the row count
    changed, and that is the one thing a user must not miss."""
    print(f"  documents in   {report['documents_in']:,}", flush=True)
    print(f"  sentences out  {report['sentences_out']:,}", flush=True)
    if report["blank_documents"]:
        print(f"  documents with no text, kept as one empty row each: "
              f"{report['blank_documents']:,}", flush=True)
    if report["overwide_rows"]:
        print(f"  rows with more cells than the header has columns, whose extra cells "
              f"were dropped: {report['overwide_rows']:,}", flush=True)
    for name in report["replaced_columns"]:
        print(f"  the input already had a '{name}' column; its values were replaced",
              flush=True)


# ---------------------------------------------------------------------------
# Command line: materia-split
# ---------------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="materia-split",
        description="Split documents or paragraphs into one sentence per row, "
                    "ready for materia-lite / materia-large. To split and score "
                    "in one step, give those commands --split-sentences instead.",
    )
    parser.add_argument("input", help="your .csv, .xlsx or .parquet file")
    parser.add_argument("-o", "--output", required=True,
                        help="where to write the sentences (.csv, .xlsx or .parquet)")
    parser.add_argument("--text-column", default=None,
                        help="name of the column holding the text "
                             "(default: found automatically)")
    parser.add_argument("--quiet", action="store_true", help="print less")
    args = parser.parse_args(argv)

    def say(message=""):
        if not args.quiet:
            print(message, flush=True)

    try:
        if tables.same_file(args.input, args.output):
            raise UserError("The output file would overwrite the input file "
                            f"(both names lead to {os.path.realpath(args.input)}). "
                            "Choose a different name with -o.")
        source = tables.TableSource(args.input)
        text_column = tables.resolve_text_column(tables.Table(source.columns),
                                                 args.text_column)
        say(f"Splitting column '{text_column}' of {args.input} ...")
        report = split_file(source, text_column, args.output, quiet=args.quiet)
    except UserError as err:
        print(f"\nSTOP. {err}\n", file=sys.stderr)
        return 2

    say()
    print_report(report)
    say(f"  written to     {os.path.abspath(args.output)}")
    say()
    say("Your row count has changed: one row per sentence now. The other columns")
    say("were copied down onto every sentence; 'document_index' says which input")
    say("row each sentence came from and 'sentence_index' its position in that row.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
