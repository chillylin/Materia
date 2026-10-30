"""Company identifier -> SICS industry code, from a table the USER supplies.

NOTHING OF THE SORT IS SHIPPED, AND THAT IS DELIBERATE
------------------------------------------------------
The tool ships exactly one mapping: SICS industry -> material SASB categories,
which is published by the IFRS Foundation and carries no company-level data. It
does not ship, and will not ship, a company -> SICS table. Every such table we
know of is a commercial asset: the IFRS Foundation sells the bulk company->SICS
mapping, and the vendor files that carry one (FactSet/TruValue, and the ESG
modules of the usual accounting data providers) are licensed products. Bundling a
derived copy would redistribute somebody's data under our name, and shipping a
toy stand-in invites a real run against fake industries.

So the launcher asks the user for the industry, and offers two ways to give it:

    * a `sics` column in their own file, holding codes like `TC-HW`; or
    * their own identifier -> SICS table, passed with

          --lookup /path/to/identifier_to_sics.csv     (per run)
          export MATERIA_SICS_LOOKUP=/path/to/file.csv (once, for every run)

A user who needs to find a company's SICS industry can look it up, free and
authoritatively, in the SASB Standards Navigator's Materiality Finder, which
resolves a company by name, ticker or ISIN:

    https://navigator.sasb.ifrs.org

The 77 industries and their codes are listed in the IFRS Foundation's own SICS
industry list, and in `data/sics_industry_list.csv` here. Note that a free
per-company lookup is not a licence to extract a universe; a user who needs
thousands of companies needs the licensed mapping.

REQUIRED SCHEMA (long format, one row per identifier)
-----------------------------------------------------
    identifier_type   str   what kind of identifier this row holds. Free text,
                            matched case-insensitively against the column names
                            in the user's file. Examples: ticker, cik, permno,
                            gvkey, isin, cusip, lei.
    identifier        str   the identifier value itself.
    sics_code         str   the SICS industry code, e.g. "TC-HW". Must be one of
                            the 77 codes in data/sics_gic_matrix_77x26.csv.

    Optional and ignored if absent:
    company_name      str   used only in messages.
    valid_from        date  ) reserved; the current version ignores them and
    valid_to          date  ) treats every row as currently valid.

    .csv and .xlsx are both accepted.

MATCHING RULES (applied to both the table and the user's data, so the two agree)
    * whitespace is stripped and letters are upper-cased;
    * for identifier types whose values are all digits (CIK, PERMNO, GVKEY),
      leading zeros are removed, so 0000320193 and 320193 are the same company;
    * a duplicate (identifier_type, identifier) with two different SICS codes is
      an error in the table and is reported, not silently resolved.
"""

import os

from . import tables
from .tables import UserError, normalise_name

# Where a user goes to find a company's SICS industry, quoted in error messages.
SASB_NAVIGATOR_URL = "https://navigator.sasb.ifrs.org"

# When the user's file offers several usable identifier columns, we try them in
# this order and then anything else the lookup supports. Most specific first.
IDENTIFIER_PREFERENCE = ["cik", "permno", "gvkey", "isin", "cusip", "lei", "ticker"]

REQUIRED_COLUMNS = ["identifier_type", "identifier", "sics_code"]


def normalise_identifier(value):
    """Upper-case, strip, and drop leading zeros from all-digit identifiers."""
    if value is None:
        return ""
    text = str(value).strip().upper()
    if text.endswith(".0") and text[:-2].isdigit():
        text = text[:-2]          # Excel turned the CIK into a float
    if text.isdigit():
        text = text.lstrip("0") or "0"
    return text


class SicsLookup:
    """A loaded identifier -> SICS table. Swap the file, keep the interface."""

    def __init__(self, mapping, source_path):
        # mapping: {identifier_type_lower: {normalised_identifier: sics_code}}
        self._mapping = mapping
        self.source_path = source_path

    # -- construction -------------------------------------------------------
    @classmethod
    def load(cls, path: "str | None" = None) -> "SicsLookup":
        """Load the lookup from `path`, else $MATERIA_SICS_LOOKUP, else nothing.

        There is no shipped default. With no table the launcher still runs; it
        just needs the industry to come from a `sics` column in the user's file.
        """
        source = path or os.environ.get("MATERIA_SICS_LOOKUP")
        if not source:
            return cls({}, source_path=None)

        if not os.path.exists(source):
            raise UserError(
                f"I cannot find the lookup table '{source}'.\n"
                f"Check the path you gave to --lookup (or $MATERIA_SICS_LOOKUP)."
            )

        table = tables.read_table(source)
        renamed = {}
        for want in REQUIRED_COLUMNS + ["company_name"]:
            found = tables.find_column(table, [want])
            if found is not None:
                renamed[found] = want
        table.rename(renamed)

        missing = [c for c in REQUIRED_COLUMNS if not table.has(c)]
        if missing:
            raise UserError(
                f"The lookup table '{source}' is missing the column(s): "
                f"{', '.join(missing)}.\n"
                f"It has: {', '.join(map(str, table.columns))}\n"
                f"A lookup table needs at least these three columns:\n"
                f"    identifier_type, identifier, sics_code"
            )

        # company_name is optional and is used for exactly one thing: naming the
        # company in a conflict report. "cik=320193: TC-HW vs TC-SI" tells the user
        # which row to fix only if they can read a CIK; the name tells anyone.
        names = (table.get("company_name") if table.has("company_name")
                 else [""] * table.n_rows)

        mapping, conflicts = {}, []
        for id_type, identifier, sics, name in zip(table.get("identifier_type"),
                                                   table.get("identifier"),
                                                   table.get("sics_code"),
                                                   names):
            key_type = normalise_name(id_type)
            key_id = normalise_identifier(identifier)
            value = str(sics).strip().upper()
            if not key_type or not key_id or not value:
                continue
            bucket = mapping.setdefault(key_type, {})
            if key_id in bucket and bucket[key_id] != value:
                label = f" ({str(name).strip()})" if str(name).strip() else ""
                conflicts.append(
                    f"{key_type}={key_id}{label}: {bucket[key_id]} vs {value}")
            bucket[key_id] = value

        if conflicts:
            shown = "\n    ".join(conflicts[:10])
            raise UserError(
                f"The lookup table '{source}' maps the same company to two different\n"
                f"SICS codes. Fix the table, then run again. Conflicts:\n    {shown}"
            )

        return cls(mapping, source_path=source)

    # -- interface ----------------------------------------------------------
    def supported_types(self):
        """The identifier types this table can resolve, e.g. {'ticker', 'cik'}."""
        return set(self._mapping)

    def size(self):
        return sum(len(v) for v in self._mapping.values())

    def resolve(self, identifier_type: str, value) -> "str | None":
        """One identifier -> SICS code, or None if this table does not know it."""
        bucket = self._mapping.get(normalise_name(identifier_type))
        if not bucket:
            return None
        return bucket.get(normalise_identifier(value))

    def columns_we_can_use(self, table):
        """Which of the user's columns are identifiers this table can resolve.

        Returned in the order we will try them, most specific identifier first.
        """
        present = {}
        for column in table.columns:
            key = normalise_name(column)
            if key in self._mapping:
                present.setdefault(key, column)
        ordered = [present[k] for k in IDENTIFIER_PREFERENCE if k in present]
        ordered += [c for k, c in present.items() if c not in ordered]
        return ordered

    def resolve_table(self, table):
        """Resolve a whole table.

        Returns (list_of_sics_or_blank, report). A row is tried against every
        usable identifier column in order and stops at the first hit.
        """
        usable = self.columns_we_can_use(table)
        resolved = [""] * table.n_rows
        per_column = {}

        for column in usable:
            key = normalise_name(column)
            values = table.get(column)
            hits = 0
            for i, current in enumerate(resolved):
                if current:
                    continue
                found = self.resolve(key, values[i])
                if found:
                    resolved[i] = found
                    hits += 1
            per_column[column] = hits

        return resolved, {
            "lookup_path": self.source_path,
            "lookup_rows": self.size(),
            "identifier_columns_used": per_column,
            "supported_identifier_types": sorted(self.supported_types()),
        }
