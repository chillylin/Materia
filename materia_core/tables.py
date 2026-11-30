"""Reading and writing the user's spreadsheet.

WHY THERE IS NO pandas HERE
---------------------------
The tool needs exactly two things installed that a user does not already have:
`torch` and `transformers`. Everything else is either already pulled in by those
two, or optional. pandas is the single most common source of "my Python
environment broke" on a university laptop, and this file is the only reason the
tool would have needed it -- a table here is read, given some extra columns, and
written back out. The standard library's `csv` module does that.

So the whole tool works on the small `Table` class below. It is deliberately
boring: an ordered list of column names, and one list of values per column.

Excel (.xlsx) needs `openpyxl`, which is OPTIONAL. If it is missing, the user is
told to save as .csv instead, which every version of Excel can do. Parquet needs
`pyarrow`, also OPTIONAL, and only for files that are already Parquet.

LARGE FILES
-----------
A run of millions of rows cannot hold the file in memory as Python lists, so the
launcher never reads the whole file at once: `TableSource` hands it over in chunks
and `TableSink` writes the result chunk by chunk. `read_table` and `write_table`
remain for the small tables (lookup, materiality matrix, the splitter) that are
read whole.
"""

import codecs
import csv
import os
import sys

CSV_SUFFIXES = (".csv", ".txt")
TSV_SUFFIXES = (".tsv",)
EXCEL_SUFFIXES = (".xlsx", ".xlsm")
PARQUET_SUFFIXES = (".parquet", ".pq")

# Excel's hard limit, header row included.
EXCEL_MAX_ROWS = 1_048_576

# Column names we accept for the sentence text, in order of preference.
TEXT_COLUMN_CANDIDATES = [
    "text", "sentence", "sentences", "content", "body",
    "disclosure", "statement", "paragraph", "situation", "transcript",
]

# Column names we accept for a SICS industry code, in order of preference.
SICS_COLUMN_CANDIDATES = ["sics", "sics_code", "sics_industry", "industry_code"]

# Some spreadsheets are enormous in one cell (a whole 10-K in a single field).
csv.field_size_limit(min(sys.maxsize, 2 ** 31 - 1))


class UserError(Exception):
    """An error caused by the input, not by a bug.

    These are printed as a plain instruction with no Python traceback, because the
    person reading them did not write this program.
    """


class Table:
    """A spreadsheet held in memory: column names, and a list of values per column."""

    def __init__(self, columns: "list[str] | None" = None,
                 data: "dict[str, list] | None" = None) -> None:
        self.columns = list(columns or [])
        self.data = {name: list(data[name]) for name in self.columns} if data else {
            name: [] for name in self.columns}
        # Ragged columns are a programming error, and a SILENT one: n_rows reports the
        # first column's length, and the csv writer stops at the shortest, so a column
        # that was appended to twice per row loses its tail at write time with nothing
        # said. `set()` has always checked this; construction did not, and that is the
        # path a builder loop takes. Check it once here so the class cannot hold a
        # misaligned table at all.
        lengths = {name: len(self.data[name]) for name in self.columns}
        if len(set(lengths.values())) > 1:
            raise ValueError(
                "columns have different lengths, so the rows do not line up: "
                + ", ".join(f"{name}={n}" for name, n in lengths.items()))
        # How many input rows held more cells than the header has columns. The reader
        # sets this; everything built in memory keeps the 0. See _read_csv().
        self.overwide_rows = 0

    # -- basics -------------------------------------------------------------
    @property
    def n_rows(self):
        for name in self.columns:
            return len(self.data[name])
        return 0

    def has(self, name: str) -> bool:
        return name in self.data

    def get(self, name: str) -> list:
        try:
            return self.data[name]
        except KeyError:
            raise UserError(f"the table has no column '{name}'")

    def set(self, name: str, values) -> "Table":
        values = list(values)
        if self.columns and len(values) != self.n_rows:
            raise ValueError(
                f"column '{name}' has {len(values)} values but the table has "
                f"{self.n_rows} rows")
        if name not in self.data:
            self.columns.append(name)
        self.data[name] = values
        return self

    def rename(self, mapping):
        self.columns = [mapping.get(c, c) for c in self.columns]
        self.data = {mapping.get(k, k): v for k, v in self.data.items()}
        return self

    def reorder(self, columns):
        missing = [c for c in columns if c not in self.data]
        if missing:
            raise ValueError(f"cannot reorder onto missing columns: {missing}")
        return Table(columns, {c: self.data[c] for c in columns})

    def select(self, columns):
        return self.reorder(list(columns))

    def rows(self):
        """Iterate the table one row at a time, as dictionaries."""
        for i in range(self.n_rows):
            yield {name: self.data[name][i] for name in self.columns}

    def copy(self):
        return Table(self.columns, self.data)

    @classmethod
    def from_rows(cls, rows, columns=None):
        rows = list(rows)
        if columns is None:
            columns = []
            for row in rows:
                for key in row:
                    if key not in columns:
                        columns.append(key)
        return cls(columns, {c: [row.get(c, "") for row in rows] for c in columns})


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_table(path: str) -> Table:
    """Read a whole .csv, .tsv, .xlsx or .parquet into a Table. Every value is text.

    For the small tables the tool reads whole. The scoring run itself streams the
    user's file through `TableSource`.
    """
    source = TableSource(path)
    parts = [chunk for chunk, _ in source.chunks(1_000_000)]
    if not parts:
        table = Table(source.columns)
    else:
        table = Table(source.columns, {c: [v for part in parts for v in part.get(c)]
                                       for c in source.columns})
    table.overwide_rows = source.overwide_rows
    return table


def _text(value):
    return "" if value is None else str(value)


class TableSource:
    """The user's file, read in chunks of rows.

    `chunks()` yields `(Table, native)` pairs. The Table holds the requested columns
    as text, which is what the industry join and the scorer need. `native` is the
    same rows as a pyarrow Table when the file is Parquet (so dates, integers and
    booleans pass through to a Parquet output with their own types) and None
    otherwise.
    """

    def __init__(self, path: str, kind: "str | None" = None) -> None:
        if not os.path.exists(path):
            raise UserError(
                f"I cannot find the file '{path}'.\n"
                f"Check the spelling, and check that you are in the right folder."
            )
        self.path = path
        suffix = os.path.splitext(path)[1].lower()
        # `kind` overrides the extension, for MaterIA's own files ("csv" or
        # "parquet") whose extension no other program should recognise.
        if kind == "parquet" or (kind is None and suffix in PARQUET_SUFFIXES):
            self.kind = "parquet"
        elif kind is None and suffix in EXCEL_SUFFIXES:
            self.kind = "excel"
        else:
            self.kind = "csv"
            self.delimiter = "\t" if kind is None and suffix in TSV_SUFFIXES else ","
        # How many input rows held more cells than the header has columns, counted
        # by the most recent full pass. See _csv_rows().
        self.overwide_rows = 0
        self.n_rows = None
        # What the reader had to do to the bytes of a CSV (see _detect_encoding), and
        # which worksheets of an Excel file were not read. Both go to the manifest.
        self.encoding_report = None
        self.sheet_read = None
        self.sheets_skipped = []
        if self.kind == "csv":
            self.encoding_report = _detect_encoding(path)
            self.encoding = self.encoding_report["encoding"]
            self.encoding_errors = self.encoding_report["errors"]
            reader = self._csv_reader()
            header = next(reader, None)
            reader.close()
            if header is None:
                _empty(path)
            self.columns = _dedupe(_clean_header(header))
        elif self.kind == "excel":
            workbook, rows = _excel_rows(path)
            header = next(rows, None)
            self.sheet_read = workbook.sheetnames[0]
            self.sheets_skipped = list(workbook.sheetnames[1:])
            workbook.close()
            if header is None:
                _empty(path)
            self.columns = _dedupe(_clean_header(
                ["" if h is None else str(h) for h in header]))
        else:
            pq = _pyarrow_parquet()
            self._parquet = pq.ParquetFile(path)
            self.columns = list(self._parquet.schema_arrow.names)
            self.n_rows = self._parquet.metadata.num_rows

    # -- reading ------------------------------------------------------------
    def chunks(self, chunk_rows: int, columns=None, native: bool = False):
        """Yield (Table of `columns` as text, pyarrow Table of ALL columns or None)."""
        wanted = list(self.columns if columns is None else columns)
        if self.kind == "parquet":
            yield from self._parquet_chunks(chunk_rows, wanted, native)
            return
        rows = self._csv_rows() if self.kind == "csv" else self._excel_rows()
        index = [self.columns.index(c) for c in wanted]
        batch = []
        for values in rows:
            batch.append(values)
            if len(batch) >= chunk_rows:
                yield Table(wanted, {c: [r[i] for r in batch]
                                     for c, i in zip(wanted, index)}), None
                batch = []
        if batch:
            yield Table(wanted, {c: [r[i] for r in batch]
                                 for c, i in zip(wanted, index)}), None

    def _parquet_chunks(self, chunk_rows, wanted, native):
        pa = _pyarrow()
        names = self.columns if native else wanted
        for batch in self._parquet.iter_batches(batch_size=chunk_rows, columns=names):
            arrow = pa.Table.from_batches([batch])
            text = Table(wanted, {c: [_text(v) for v in arrow.column(c).to_pylist()]
                                  for c in wanted})
            yield text, (arrow if native else None)

    def _csv_reader(self):
        handle = open(self.path, newline="", encoding=self.encoding,
                      errors=self.encoding_errors)
        try:
            yield from csv.reader(handle, delimiter=self.delimiter)
        finally:
            handle.close()

    def _csv_rows(self):
        """Data rows, each exactly as wide as the header."""
        reader = self._csv_reader()
        next(reader, None)
        width = len(self.columns)
        overwide = 0
        for values in reader:
            # A row WIDER than the header loses its extra cells. The usual cause is
            # an unquoted comma inside the text column, which shifts every later
            # cell left and drops the last one -- so the row is not merely
            # shortened, it is wrong. Nothing here can repair that (the delimiter
            # and the datum are the same character), but the count travels into the
            # run summary and the manifest so it is never silent.
            if len(values) > width:
                overwide += 1
                values = values[:width]
            elif len(values) < width:
                values = values + [""] * (width - len(values))
            yield values
        self.overwide_rows = overwide

    def _excel_rows(self):
        workbook, rows = _excel_rows(self.path)
        next(rows, None)
        width = len(self.columns)
        try:
            for values in rows:
                values = list(values) + [None] * max(0, width - len(values))
                if all(v is None for v in values[:width]):
                    continue
                yield ["" if v is None else str(v) for v in values[:width]]
        finally:
            workbook.close()


def _empty(path):
    raise UserError(f"'{path}' is empty.")


# A UTF-8 file with a few stray bytes from another encoding is common: one row
# pasted from an old Windows file into an otherwise UTF-8 export. Each byte that is
# not valid UTF-8 is read as the Windows-1252 character it most likely was
# ("\xfc" -> "ü"), and only that byte: every valid UTF-8 character stays as it is.
# Five byte values are undefined in Windows-1252 and are read as Latin-1.
_STRAY_BYTE_HANDLER = "materia-stray-bytes"


def _stray_bytes_as_cp1252(err):
    bad = err.object[err.start:err.end]
    text = "".join(bytes([b]).decode("cp1252", errors="ignore") or chr(b) for b in bad)
    return text, err.end


codecs.register_error(_STRAY_BYTE_HANDLER, _stray_bytes_as_cp1252)

# How many line numbers of repaired lines the report keeps.
_REPAIRED_LINES_SHOWN = 10


def _detect_encoding(path):
    """How to decode a CSV, decided from the WHOLE file before any row is read.

    Returns a report: {"encoding", "errors", "repaired_bytes", "repaired_lines",
    "note"}. The file is read once, in blocks, because a bad byte a million rows
    down would otherwise surface halfway through a run.

      * Valid UTF-8 throughout: read as UTF-8. utf-8-sig strips the byte-order mark
        Excel writes; without it the first column would be named '\ufeffcik'.
      * Mostly UTF-8 (it holds valid multi-byte UTF-8 characters) with some bytes
        that are not: read as UTF-8, each stray byte read on its own as
        Windows-1252, and the lines concerned are reported. Reading such a file
        whole as Windows-1252 would turn every correct "é" in it into "Ã©".
      * No multi-byte UTF-8 at all: a legacy Windows file, read as Windows-1252
        (or Latin-1, which decodes any byte).
    """
    try:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            while handle.read(1 << 20):
                pass
        return {"encoding": "utf-8-sig", "errors": "strict", "repaired_bytes": 0,
                "repaired_lines": [], "note": None}
    except UnicodeDecodeError:
        pass

    valid_multibyte = repaired_bytes = 0
    repaired_lines = []
    n_repaired_lines = 0
    with open(path, "rb") as handle:
        for number, raw in enumerate(handle, start=1):
            # surrogateescape turns each byte that is not valid UTF-8 into one lone
            # surrogate, which valid UTF-8 can never produce, so counting them
            # counts the stray bytes exactly. No state outside this function.
            text = raw.decode("utf-8", errors="surrogateescape")
            bad = sum(1 for ch in text if "\udc80" <= ch <= "\udcff")
            if bad:
                n_repaired_lines += 1
                if len(repaired_lines) < _REPAIRED_LINES_SHOWN:
                    repaired_lines.append(number)
                repaired_bytes += bad
            valid_multibyte += sum(1 for ch in text
                                   if ord(ch) > 127 and not "\udc80" <= ch <= "\udcff")

    if valid_multibyte:
        note = (f"'{os.path.basename(path)}' is UTF-8 except for {repaired_bytes:,} "
                f"byte{'s' if repaired_bytes != 1 else ''} on {n_repaired_lines:,} "
                f"line{'s' if n_repaired_lines != 1 else ''} of the file (first: "
                f"{', '.join(map(str, repaired_lines))}). Each of those bytes was "
                f"read as the Windows-1252 character it most likely is; check "
                f"those lines.")
        return {"encoding": "utf-8-sig", "errors": _STRAY_BYTE_HANDLER,
                "repaired_bytes": repaired_bytes, "repaired_lines": repaired_lines,
                "repaired_line_count": n_repaired_lines, "note": note}

    for encoding in ("cp1252", "latin-1"):
        try:
            with open(path, encoding=encoding, newline="") as handle:
                while handle.read(1 << 20):
                    pass
            return {"encoding": encoding, "errors": "strict", "repaired_bytes": 0,
                    "repaired_lines": [],
                    "note": (f"'{os.path.basename(path)}' is not UTF-8; it was read "
                             f"as {'Windows-1252' if encoding == 'cp1252' else 'Latin-1'}.")}
        except UnicodeDecodeError:
            continue
    raise UserError(
        f"I cannot work out the text encoding of '{path}'.\n"
        f"Open it in Excel and re-save it as 'CSV UTF-8'."
    )


def same_file(a, b):
    """True when two paths name the same file, through any symlink or hard link.

    Comparing absolute paths misses /home/u -> /gpfs/u and hard links, and a
    rename onto either destroys the user's file.
    """
    if os.path.realpath(a) == os.path.realpath(b):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:
        return False


def _excel_rows(path):
    try:
        from openpyxl import load_workbook
    except ImportError:
        raise UserError(
            f"Reading Excel files needs one extra package that is not installed.\n"
            f"Either install it:\n"
            f"    pip install openpyxl\n"
            f"or, simpler, open '{os.path.basename(path)}' in Excel and use\n"
            f"    File > Save As > CSV UTF-8\n"
            f"then run this command again on the .csv file."
        )
    workbook = load_workbook(path, read_only=True, data_only=True)
    sheet = workbook[workbook.sheetnames[0]]
    return workbook, sheet.iter_rows(values_only=True)


def _pyarrow():
    try:
        import pyarrow
        return pyarrow
    except ImportError:
        raise UserError(
            "Reading or writing Parquet files needs one extra package that is not\n"
            "installed. Install it with:\n"
            "    pip install pyarrow"
        )


def _pyarrow_parquet():
    _pyarrow()
    import pyarrow.parquet as pq
    return pq


def _clean_header(header):
    out = []
    for i, name in enumerate(header):
        name = ("" if name is None else str(name)).strip()
        out.append(name or f"column_{i + 1}")
    return out


def _dedupe(names):
    """Excel happily produces two columns called 'text'. Keep both, distinguishably."""
    seen, out = {}, []
    for name in names:
        if name in seen:
            seen[name] += 1
            out.append(f"{name}_{seen[name]}")
        else:
            seen[name] = 0
            out.append(name)
    return out


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
def output_format(path, warn=True):
    """'csv', 'tsv', 'excel' or 'parquet', chosen by the file name you gave.

    An unrecognised suffix gets CSV, and says so. Silence here was the worst option:
    a file of comma-separated text with a name that promises another format, found
    out when the user's reader fails hours later.
    """
    suffix = os.path.splitext(path)[1].lower()
    if suffix in EXCEL_SUFFIXES:
        return "excel"
    if suffix in PARQUET_SUFFIXES:
        return "parquet"
    if suffix in TSV_SUFFIXES:
        return "tsv"
    if suffix not in CSV_SUFFIXES and warn:
        print(f"Note: '{suffix or os.path.basename(path)}' is not a format this writes, "
              f"so '{os.path.basename(path)}' holds CSV.\n"
              f"      Use .csv, .tsv, .xlsx or .parquet to choose the format "
              f"deliberately.", file=sys.stderr)
    return "csv"


def write_table(table: Table, path: str) -> str:
    """Write a whole Table to .csv, .tsv, .xlsx or .parquet."""
    sink = TableSink(path, output_format(path), table.columns)
    try:
        sink.write(table)
    except BaseException:
        sink.abort()
        raise
    sink.close()
    return path


class TableSink:
    """An output file written chunk by chunk.

    Everything goes to `<path>.partial` first and is renamed onto `path` only by
    `close()`, so an interrupted run never leaves a file that looks finished.

    `write()` takes a Table (values written as they are), optionally with a pyarrow
    Table of the same rows whose columns are used in place of the Table's for a
    Parquet output, so that the user's own column types survive the round trip.
    """

    def __init__(self, path, fmt, columns, column_types=None):
        self.path = path
        self.fmt = fmt
        self.columns = list(columns)
        # Arrow types for columns this program creates; everything else is text
        # unless the input supplied its own type.
        self.column_types = dict(column_types or {})
        self.partial = f"{path}.partial"
        self.rows = 0
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._handle = self._writer = self._book = self._sheet = None
        self._schema = None
        if fmt in ("csv", "tsv"):
            self._handle = open(self.partial, "w", newline="", encoding="utf-8-sig")
            self._writer = csv.writer(self._handle,
                                      delimiter="\t" if fmt == "tsv" else ",")
            self._writer.writerow(self.columns)
        elif fmt == "excel":
            try:
                from openpyxl import Workbook
            except ImportError:
                raise UserError(
                    "Writing Excel files needs one extra package that is not "
                    "installed.\n"
                    "Either install it:\n"
                    "    pip install openpyxl\n"
                    "or ask for a .csv instead, which Excel opens just as well:\n"
                    f"    -o \"{os.path.splitext(path)[0]}.csv\""
                )
            self._book = Workbook(write_only=True)
            self._sheet = self._book.create_sheet("MaterIA")
            self._sheet.append(self.columns)
        elif fmt == "parquet":
            _pyarrow()
        else:
            raise ValueError(f"unknown output format {fmt!r}")

    def write(self, table, native=None):
        if self.fmt == "parquet":
            self._write_parquet(table, native)
        else:
            columns = [self._python_column(table, native, c) for c in self.columns]
            if self.fmt == "excel":
                if self.rows + table.n_rows + 1 > EXCEL_MAX_ROWS:
                    raise UserError(excel_too_many_rows(self.path, self.rows
                                                        + table.n_rows))
                for row in zip(*columns):
                    self._sheet.append(list(row))
            else:
                self._writer.writerows(zip(*columns))
        self.rows += table.n_rows

    @staticmethod
    def _python_column(table, native, name):
        if table.has(name):
            return table.get(name)
        return native.column(name).to_pylist()

    def _write_parquet(self, table, native):
        pa = _pyarrow()
        import pyarrow.parquet as pq
        arrays = []
        for name in self.columns:
            if native is not None and not table.has(name):
                arrays.append(native.column(name))
            else:
                arrays.append(pa.array(table.get(name),
                                       type=self.column_types.get(name, pa.string())))
        batch = pa.Table.from_arrays(arrays, names=self.columns)
        if self._writer is None:
            self._schema = batch.schema
            self._writer = pq.ParquetWriter(self.partial, self._schema)
        else:
            batch = batch.cast(self._schema)
        self._writer.write_table(batch)

    def close(self):
        if self.fmt == "parquet":
            if self._writer is None:   # no rows at all: still write a valid file
                self._write_parquet(Table(self.columns), None)
            self._writer.close()
        elif self.fmt == "excel":
            self._book.save(self.partial)
        else:
            self._handle.close()
        os.replace(self.partial, self.path)
        return self.path

    def abort(self):
        try:
            if self.fmt == "parquet" and self._writer is not None:
                self._writer.close()
            elif self._handle is not None:
                self._handle.close()
        finally:
            if os.path.exists(self.partial):
                os.remove(self.partial)


def excel_too_many_rows(path, n_rows):
    base = os.path.splitext(path)[0]
    return (f"Excel holds at most {EXCEL_MAX_ROWS - 1:,} rows, and this output has "
            f"{n_rows:,}.\n"
            f"Ask for a format without that limit:\n"
            f"    -o \"{base}.csv\"      or      -o \"{base}.parquet\"")


# ---------------------------------------------------------------------------
# Finding the right column
# ---------------------------------------------------------------------------
def normalise_name(name):
    return str(name).strip().lower().replace(" ", "_").replace("-", "_")


def find_column(table, candidates):
    """Return the first column whose name matches a candidate, else None.

    Matching ignores case, spaces and hyphens, so 'Sentence Text' matches
    'sentence_text' and 'SICS' matches 'sics'.
    """
    lookup = {normalise_name(c): c for c in table.columns}
    for want in candidates:
        if want in lookup:
            return lookup[want]
    return None


def resolve_text_column(table, explicit=None):
    """Work out which column holds the sentence. Ask rather than guess if unclear."""
    if explicit is not None:
        actual = find_column(table, [normalise_name(explicit)])
        if actual is None:
            raise UserError(
                f"You asked me to use the column '{explicit}', but your file does not\n"
                f"have it. Your file has: {', '.join(map(str, table.columns))}"
            )
        return actual

    matches = [c for c in table.columns if normalise_name(c) in TEXT_COLUMN_CANDIDATES]
    if len(matches) == 1:
        return matches[0]
    if len(matches) == 0:
        raise UserError(
            "I cannot tell which column holds the sentences.\n"
            f"Your file has: {', '.join(map(str, table.columns))}\n"
            "Either rename the column to 'text', or tell me which one to use:\n"
            "    --text-column \"<the column name>\""
        )
    raise UserError(
        "Your file has more than one column that could hold the sentences:\n"
        f"    {', '.join(map(str, matches))}\n"
        "I will not guess. Tell me which one to use:\n"
        f"    --text-column \"{matches[0]}\""
    )
