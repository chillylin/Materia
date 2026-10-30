"""The category x industry join -- the thing that makes this MaterIA and not a scorer.

The shipped matrix says, for each of the 77 SICS industries, which of the 26 SASB
General Issue Categories are material for that industry. A score alone answers
"is this sentence about water?"; the join answers "does water matter for THIS
company?", which is the question the accounting literature actually asks.

Provenance of the matrix: data/SICS_MAPPING_PROVENANCE.md. It was extracted from
the IFRS Foundation's own Materiality Finder endpoints, not inferred.
"""

import math
import os

from . import tables
from .tables import UserError
from .taxonomy import CODES

MATRIX_FILENAME = "sics_gic_matrix_77x26.csv"
INDUSTRY_LIST_FILENAME = "sics_industry_list.csv"

# Guard against log(0) in the noisy-OR; the same epsilon the project's label
# builder uses (build_model0_labels.py).
_EPS = 1e-12


def data_dir():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")


def matrix_path():
    return os.path.join(data_dir(), MATRIX_FILENAME)


def industry_list_path():
    return os.path.join(data_dir(), INDUSTRY_LIST_FILENAME)


class MaterialityMatrix:
    """The 77 x 26 binary matrix, loaded once."""

    def __init__(self, path=None):
        self.path = path or matrix_path()
        if not os.path.exists(self.path):
            raise UserError(f"the shipped materiality matrix is missing: {self.path}")
        table = tables.read_table(self.path)
        for code in CODES:
            if not table.has(code):
                raise UserError(f"{self.path} has no column for category {code}")

        codes_column = table.get("industry_code")
        columns = [table.get(code) for code in CODES]

        self.flags = {}
        self.industry_name = {}
        self.sector = {}
        names = table.get("industry_name")
        sectors = table.get("sector")
        for i, raw in enumerate(codes_column):
            industry = normalise_sics(raw)
            if not industry:
                continue
            self.flags[industry] = tuple(1 if str(col[i]).strip() in ("1", "1.0", "True")
                                         else 0 for col in columns)
            self.industry_name[industry] = names[i]
            self.sector[industry] = sectors[i]

    def known(self, sics_code):
        return normalise_sics(sics_code) in self.flags

    def flags_for(self, sics_code):
        """26 flags (1 = material for this industry) or None if the code is unknown."""
        return self.flags.get(normalise_sics(sics_code))

    def industry_codes(self):
        return sorted(self.flags)


def normalise_sics(value):
    """'  tc-hw ' -> 'TC-HW'. Missing or placeholder -> ''."""
    if value is None:
        return ""
    text = str(value).strip().upper()
    if text in ("", "NAN", "NONE", "NA", "N/A", "#N/A", "NULL"):
        return ""
    return text


def noisy_or(probabilities):
    """1 - prod(1 - p), computed in log space. An empty selection gives 0.

    This is the project's own aggregation rule (see build_model0_labels.py): a
    sentence is materially ESG-relevant if it is relevant to *any* of the
    industry's material categories, and independent-ish evidence accumulates
    rather than being replaced by the maximum.
    """
    total = 0.0
    any_value = False
    for p in probabilities:
        any_value = True
        p = min(max(float(p), 0.0), 1.0 - _EPS)
        total += math.log1p(-p)
    if not any_value:
        return 0.0
    return 1.0 - math.exp(total)


def status_for(value, matrix):
    """The materiality_status of one row, knowable before anything is scored."""
    code = normalise_sics(value)
    if code == "":
        return "missing_sics"
    if matrix.flags_for(code) is None:
        return f"invalid_sics:{code}"
    return "ok"


def join(scores, sics_values, matrix):
    """Perform the category x industry join for a whole run.

    Parameters
    ----------
    scores       list of length-26 sequences of category probabilities, in
                 taxonomy.CODES order.
    sics_values  matching sequence of SICS codes (may contain blanks).
    matrix       a MaterialityMatrix.

    Returns
    -------
    flags    list of length-26 lists of 0/1
    overall  list of floats
    status   list of materiality_status strings
    counts   {status_value: number of rows}
    """
    n_codes = len(CODES)
    flags, overall, status, counts = [], [], [], {}

    for i, row_scores in enumerate(scores):
        row_status = status_for(sics_values[i], matrix)
        if row_status == "ok":
            row_flags = list(matrix.flags_for(sics_values[i]))
            material = [row_scores[j] for j in range(n_codes) if row_flags[j]]
            row_overall = noisy_or(material)
        else:
            row_flags = [0] * n_codes
            row_overall = 0.0

        flags.append(row_flags)
        overall.append(row_overall)
        status.append(row_status)
        key = "invalid_sics" if row_status.startswith("invalid_sics") else row_status
        counts[key] = counts.get(key, 0) + 1

    return flags, overall, status, counts
