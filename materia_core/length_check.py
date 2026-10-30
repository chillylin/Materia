"""Is the user feeding whole documents to a sentence-level model?

This is the quietest way to get a wrong answer out of MaterIA. A missing SICS
column produces a column of zeros, which is obviously broken. A paragraph fed to a
sentence model produces plausible numbers that mean very little: the encoder sees
at most `max_len` tokens, everything after that is thrown away without a word, and
the score describes an average of several claims rather than one claim.

So we look for it explicitly, on two independent signals -- how many sentence
terminators the text contains, and how many tokens the model's own tokenizer makes
of it -- and say so loudly.
"""

import random
import re

# A sentence terminator followed by whitespace or the end of the string. Kept
# deliberately crude: this is a smoke alarm, not the splitter.
_TERMINATOR = re.compile(r"[.!?][\"')\]]?(?:\s|$)")


def count_terminators(text):
    return len(_TERMINATOR.findall(str(text)))


def _median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def inspect(texts, tokenizer, max_len=256, sample=20000):
    """Report how much of the input is not a single sentence."""
    check = LengthCheck(tokenizer, max_len=max_len, sample=sample)
    check.add(texts)
    return check.report()


class LengthCheck:
    """The same report, accumulated over a file read in chunks.

    Token counting is the expensive half, so on very large inputs we count tokens
    on a random sample and scale the result; terminator counting is cheap and is
    always done on every row. The sample is a reservoir, so it is uniform over the
    whole file without knowing its length in advance, and seeded, so the same file
    gives the same report.
    """

    def __init__(self, tokenizer, max_len=256, sample=20000):
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.sample = sample
        self.rows = 0
        self.multi_sentence = 0
        self.empty = 0
        self._reservoir = []
        self._random = random.Random(0)

    def add(self, texts):
        for t in texts:
            t = "" if t is None else str(t)
            if count_terminators(t) >= 2:
                self.multi_sentence += 1
            if not t.strip():
                self.empty += 1
            if len(self._reservoir) < self.sample:
                self._reservoir.append(t)
            else:
                j = self._random.randrange(self.rows + 1)
                if j < self.sample:
                    self._reservoir[j] = t
            self.rows += 1

    def report(self):
        n = self.rows
        over_length = 0
        token_counts = []
        if self.tokenizer is not None and self._reservoir:
            encoded = self.tokenizer(self._reservoir, add_special_tokens=True,
                                     truncation=False)["input_ids"]
            token_counts = [len(ids) for ids in encoded]
            over_length = sum(1 for c in token_counts if c > self.max_len)
            if n > self.sample:
                over_length = int(round(over_length * n / len(token_counts)))

        return {
            "rows": n,
            "empty_rows": self.empty,
            "multi_sentence_rows": self.multi_sentence,
            "over_length_rows": over_length,
            "over_length_is_estimate": n > self.sample,
            "max_tokens_seen": max(token_counts) if token_counts else 0,
            "median_tokens": _median(token_counts),
            "max_len": self.max_len,
        }


# The terminator count is crude: "U.S.", "J.P. Morgan" and middle initials all
# count as sentence ends. On a 16.7M-row earnings-call file that was already split
# into sentences it flagged 1.5% of rows, and about three in four of those were
# abbreviations. A file of paragraphs flags most of its rows. So the warning is
# shown only from this share upwards, where it is evidence of paragraphs and not
# of abbreviations; below it the counts go to the manifest only.
MULTI_SENTENCE_WARNING_SHARE = 0.10


def warning_text(report, input_path, text_column):
    """The prominent warning, or None if the input looks like sentences.

    The warning names a command line rather than describing one, because the point
    is that the user can copy it.
    """
    multi = report["multi_sentence_rows"]
    over = report["over_length_rows"]
    rows = report["rows"]
    if not rows or multi < MULTI_SENTENCE_WARNING_SHARE * rows:
        return None

    lines = [
        "",
        "!" * 78,
        "!!  WARNING -- this does not look like one sentence per row.",
        "!" * 78,
        "",
        f"MaterIA scores ONE SENTENCE at a time. Of your {rows:,} rows:",
        f"    {multi:,} ({multi / rows:.0%}) contain two or more sentences",
    ]
    if over:
        estimate = " (estimated from a sample)" if report["over_length_is_estimate"] else ""
        lines.append(
            f"    {over:,} are longer than {report['max_len']} tokens and will be "
            f"CUT SHORT{estimate}")
        lines.append(f"        longest row seen: {report['max_tokens_seen']:,} tokens")
    lines += [
        "",
        "A score for a paragraph is not a score for any one of its sentences.",
        "To score sentence by sentence, split the text first:",
        "",
        f"    materia-split \"{input_path}\" -o sentences.csv "
        f"--text-column \"{text_column}\"",
        "",
        "then run this command again on sentences.csv. Or do both in one step:",
        "run this same command again with --split-sentences added.",
        "",
        "This run continues and scores each row as it is.",
        "!" * 78,
        "",
    ]
    return "\n".join(lines)


def over_length_note(report):
    """One line about truncation, for a file that otherwise looks like sentences.

    Unlike the sentence count, this is measured with the model's own tokenizer, so
    it is not a guess: those rows really are scored on their first max_len tokens.
    """
    over = report["over_length_rows"]
    if not over:
        return None
    about = "about " if report["over_length_is_estimate"] else ""
    return (f"Note: {about}{over:,} rows are longer than {report['max_len']} tokens; "
            f"only their first {report['max_len']} tokens are scored.")
