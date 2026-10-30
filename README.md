# MaterIA — scoring sentences on the 26 SASB categories

*[Version française](README.fr.md)*

MaterIA reads a spreadsheet of sentences and adds, for every sentence:

- a **score** for each of the 26 SASB General Issue Categories — how strongly the
  sentence speaks to that category;
- a **materiality flag** for each of those 26 categories — whether that category is
  material *for that company's industry*, according to SASB's own standards;
- one **overall materiality** number combining the categories that matter for that
  industry;
- a **status** column saying whether the industry could be identified, and
- the **weights ID** of the exact model that produced the row.

You do not need to know any Python. You need to be able to open a terminal, run one
install command once, and then run one command per file.

---

## Contents

1. [Installing](#1-installing)
2. [Your first run](#2-your-first-run)
3. [What the output file contains](#3-what-the-output-file-contains)
4. [Preparing your input file](#4-preparing-your-input-file)
5. [One sentence per row — the thing most likely to go wrong](#5-one-sentence-per-row--the-thing-most-likely-to-go-wrong)
6. [Where the industry code comes from](#6-where-the-industry-code-comes-from)
7. [Which model to run](#7-which-model-to-run)
8. [Which weights produced my file?](#8-which-weights-produced-my-file)
9. [Large files and clusters](#9-large-files-and-clusters)
10. [When something goes wrong](#10-when-something-goes-wrong)
11. [For a colleague who does read code](#11-for-a-colleague-who-does-read-code)

---

## 1. Installing

MaterIA needs **two** things installed that you probably do not have yet: PyTorch
(which runs the model) and Transformers (which loads it). Everything else it needs
comes with those two. In particular it does **not** need pandas.

Open a terminal in this folder and run:

```bash
pip install -r requirements.txt
pip install -e .
```

That is the whole install. It gives you three new commands: `materia-lite`,
`materia-large` and `materia-split`.

**If your laptop has no NVIDIA graphics card** (this includes every Mac and most
university-issue laptops), install the smaller processor-only build of PyTorch
first — it is about a tenth of the size and works fine for MaterIA-Lite:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pip install -e .
```

**If you would rather not install anything at all**, use the Colab notebook in
`colab/MaterIA_Colab.ipynb`. It runs in a web browser, on any computer, with
no install and no graphics card. Upload your CSV, run the cells, download the
result.

### Two optional extras

You only need these if you use the feature they belong to:

| If you want to… | run |
|---|---|
| read or write `.xlsx` files directly | `pip install -e ".[excel]"` |
| read or write `.parquet` files (section 9) | `pip install -e ".[parquet]"` |
| both | `pip install -e ".[all]"` |

If you skip them, MaterIA tells you exactly which one to install at the moment you
need it. Saving your spreadsheet as CSV from Excel avoids the first one entirely.

### Getting the model

The software and the weights are distributed separately: the weights are too large
for a code repository, and they carry their own DOI. Each release page lists the
published versions with their weights ID (section 8).

| model | size | where |
|---|---|---|
| **MaterIA-Large** | 1.7 GB | <https://doi.org/10.5281/zenodo.22005141> |
| **MaterIA-Lite** | 376 MB | not published yet; the DOI reserved for it is `10.5281/zenodo.22005195` |

Unpack the archive into MaterIA's own folder and it is found automatically:

```
~/.cache/materia/materia-large/
```

(Set `MATERIA_CACHE_DIR` to put that folder somewhere else.)

If you would rather keep the model where you already have it, say so once per shell:

```bash
export MATERIA_LARGE_DIR=/path/to/the/model
```

(On Windows PowerShell: `$env:MATERIA_LARGE_DIR="C:\path\to\the\model"`.)

Or per run, with `--model-dir`. MaterIA looks in exactly that order — `--model-dir`,
then the environment variable, then the cache folder — and if none of the three holds
a model it tells you all three.

---

## 2. Your first run

There are example files in `examples/`. Try one:

```bash
materia-lite examples/example_sentences.csv -o scored.csv
```

You will see a progress bar, then a summary like this:

```
MaterIA -- MaterIA-Lite
  input        /home/you/materia_launcher/examples/example_sentences.csv
  text column  'text'
  lookup       none (industries come from your own 'sics' column)
  weights      MaterIA-Lite a1b2c3d4e5f6  = published MaterIA-Lite v1.0.0
  rows         6  (6 distinct sentences)

----------------------------------------------------------------------
RUN SUMMARY
----------------------------------------------------------------------
  weights              MaterIA-Lite a1b2c3d4e5f6  = published MaterIA-Lite v1.0.0
  materiality mapping  sics-sasb-2026-08-10
  launcher             1.0.0
  device               cuda

  rows in              6
  rows scored          6

  industry code came from
    your own column    6
    the lookup table   0
    nowhere            0

  materiality_status
    ok                   6

  written              /home/you/scored.csv
  run details          /home/you/scored.manifest.json
----------------------------------------------------------------------
```

Open `scored.csv` in Excel. **Always read the run summary.** It is the only place
that tells you how many rows actually got a materiality answer.

Two files are written: your results, and a `.manifest.json` recording exactly which
model, which materiality mapping and which settings produced them. Keep it with the
results — it is what makes the run reproducible a year from now.

---

## 3. What the output file contains

Your own columns come first, unchanged. Then MaterIA always adds **the same 55
columns**, in the same order, no matter what your input looked like:

| how many | columns | what they are |
|---|---|---|
| 26 | `score_GHG`, `score_AQ`, … `score_BMR` | how strongly the sentence speaks to that category, between 0 and 1. **Always filled in.** |
| 26 | `material_GHG`, `material_AQ`, … `material_BMR` | 1 if that category is material for this company's industry, 0 if not |
| 1 | `overall_materiality` | the categories that matter for this industry, combined into one number |
| 1 | `materiality_status` | `ok`, `missing_sics`, or `invalid_sics:<what you wrote>` |
| 1 | `model` | the model and the weights ID that produced this row, e.g. `MaterIA-Large a1b2c3d4e5f6` (section 8) |

MaterIA also adds a `sics` column showing the industry code it actually used, so
the file explains itself when you reopen it months later.

### The scores and the flags answer different questions

`score_WWM` answers *"is this sentence about water?"*. `material_WWM` answers
*"does water matter for this industry, according to SASB?"*. A sentence can score
high on a category that is not material for the firm — that is a meaningful
finding, not an error, which is why **all 26 scores are always reported** even when
they are excluded from the summary.

`overall_materiality` combines only the categories where `material_* = 1`. It is a
noisy-OR: `1 − (1−p₁)(1−p₂)…`. In words: it rises towards 1 when the sentence
speaks to *any* of the industry's material categories, and several weak signals add
up rather than the strongest one simply winning.

### Rows of zeros are a deliberate alarm

If `materiality_status` is not `ok`, then all 26 `material_*` flags are `0` and
`overall_materiality` is `0`.

**That is not a score of zero. It means MaterIA could not tell what industry the
company is in**, so it refused to guess which categories are material. The reason
is written in `materiality_status`, in the file, so a co-author who opens the
spreadsheet next year can see it without asking you.

| status | meaning | what to do |
|---|---|---|
| `ok` | industry identified, flags are real | nothing |
| `missing_sics` | no industry code and no recognised company identifier | see section 6 |
| `invalid_sics:XYZ` | you supplied `XYZ`, which is not a SASB industry code | check it against `materia_core/data/sics_industry_list.csv` |

If **no** row can be matched, MaterIA writes no file at all and tells you why.
A spreadsheet full of zeros is worse than no spreadsheet.

If you want only the 26 scores and will join the industries yourself later, say
so with `--allow-no-industry`. Every row then gets its scores, and its
`materiality_status` says why the flags are 0.

---

## 4. Preparing your input file

A `.csv`, `.xlsx` or `.parquet` file with a header row and **one sentence per
row**. If you have whole documents or paragraphs instead, put one per row and add
`--split-sentences` (section 5). For more than about a million rows, see section 9.

**The text column.** MaterIA finds it automatically if it is called `text`,
`sentence`, `content`, `disclosure`, `statement`, `paragraph`, or similar. If it
cannot tell — or if two columns could be it — it stops and asks, rather than
guessing:

```bash
materia-lite mydata.csv -o scored.csv --text-column "Sentence Text"
```

**Everything else you already have** — firm ids, years, filing ids — is carried
straight through to the output, so you can join the results back to your panel.

**The industry.** Either a `sics` column, or a company identifier column
(`ticker`, `cik`, …) — see section 6.

---

## 5. One sentence per row — the thing most likely to go wrong

MaterIA scores **one sentence at a time**. That is what it was trained on.

If you give it a paragraph, an MD&A block, or a whole filing in one cell, you will
still get numbers, and they will still look reasonable. They will just not mean
much: the model reads at most 256 tokens and silently discards the rest, and the
score describes a blend of several claims rather than one claim.

**This is the failure mode to watch for, because nothing looks broken.**

So MaterIA checks every run. When at least 10% of your rows contain more than
one sentence, it warns you loudly, telling you how many rows are affected and
giving you the exact command to fix it:

```
!!  WARNING -- this does not look like one sentence per row.

MaterIA scores ONE SENTENCE at a time. Of your 4,120 rows:
    3,880 (94%) contain two or more sentences
    2,145 are longer than 256 tokens and will be CUT SHORT
        longest row seen: 4,905 tokens

A score for a paragraph is not a score for any one of its sentences.
To score sentence by sentence, split the text first:

    materia-split "mydata.csv" -o sentences.csv --text-column "text"

then run this command again on sentences.csv. Or do both in one step:
run this same command again with --split-sentences added.

This run continues and scores each row as it is.
```

Below 10% there is no warning. The check counts sentence endings, and
abbreviations such as "U.S." or "J.P. Morgan" look like sentence endings to it, so
in a file that is already one sentence per row it still counts a few percent of
rows; a warning there would be about abbreviations, not about your data. The
counts are always recorded in the manifest (`sentence_length_check`). Rows longer
than 256 tokens are measured exactly, with the model's own tokenizer, so they get
a one-line note whenever there are any.

### Splitting only when you ask

Splitting **changes your row count** — 4,120 paragraphs become perhaps 38,000
sentences. If MaterIA did that on its own, the file you got back would no longer
line up with the dataset you joined it to. And a short paragraph is sometimes the
unit you mean to score. So MaterIA never splits unless you ask, in one of two ways.

**In one step.** Add `--split-sentences` to the scoring command, and put one whole
document (or paragraph) per row:

```bash
materia-lite mydocs.csv -o scored.csv --split-sentences
```

**In two steps**, if you want to look at the sentences before scoring them:

```bash
materia-split mydocs.csv -o sentences.csv
materia-lite sentences.csv -o scored.csv
```

Both give the same file. Each output row is one sentence; all your other columns
are copied down onto it, and two columns are added after them:

| column | means |
|---|---|
| `document_index` | which input row the sentence came from, counting the first data row as 0 |
| `sentence_index` | the sentence's position within that row, counting from 0 |

To get back to your documents, group by `document_index` (or by your own id
columns). A row with no text keeps one empty row, so every input row is still
there. The run summary and the manifest (`split_sentences`) report both counts.

### The splitter

It is the splitter that cut MaterIA's own training corpus, so your documents are
cut where the model's corpus was cut. It is a rule over punctuation and needs no
extra package. Before splitting, it repairs mis-decoded characters (`â€™` for an
apostrophe), and it treats bullets (•, ▪, …) and line breaks as sentence breaks,
so a bulleted list becomes one sentence per item. A line break followed by a
lowercase letter is a line wrapped inside a sentence, and is joined instead. A
full stop after a common abbreviation ("Inc.", "Dr.", "e.g.") or an initial
("J.") is not a sentence end.

---

## 6. Where the industry code comes from

A category is material *for an industry*. So MaterIA needs to know each company's
**SICS® industry** — SASB's own industry classification, with codes like `CG-AA`
(Apparel, Accessories & Footwear) or `TC-HW` (Hardware). All 77 are listed in
`materia_core/data/sics_industry_list.csv`, together with the categories SASB
considers material for each.

You have two ways to supply it, and MaterIA tries them in this order:

**1. A `sics` column in your file.** Simplest and always works.

**2. Your own identifier → SICS table.** Nobody's data is keyed by SICS —
accounting datasets carry tickers, CIKs, PERMNOs. If you already hold a table
mapping those to SICS industries, point MaterIA at it and it will resolve the
industry for any row whose column name matches an identifier type your table
knows. It handles the usual annoyances: leading zeros on CIKs, and CIKs that Excel
has turned into numbers.

```bash
materia-large input.csv -o out.csv --lookup /path/to/identifier_to_sics.csv
export MATERIA_SICS_LOOKUP=/path/to/identifier_to_sics.csv   # or once, for every run
```

The table is long format, one row per identifier, with the columns
`identifier_type`, `identifier`, `sics_code` and an optional `company_name`. A
company with both a ticker and a CIK gets two rows. If the same identifier appears
twice with different industries, MaterIA refuses to run and names the conflict
rather than silently picking one.

The run summary always tells you how many rows came from each route.

**Your own column wins, even when it is wrong.** MaterIA reads the `sics` column
first and only falls back to the lookup table for rows where that column is empty.
A row holding `BANKING` — not a SICS code — is therefore reported as
`invalid_sics:BANKING` even if the same row has a `cik` the lookup could have
resolved. That is deliberate: a value you typed is a statement about that row, and
quietly overruling it would hide a systematic mistake in your file behind results
that look fine. Blank the bad cells and the lookup takes over.

> **MaterIA ships no company-to-industry table, and this is deliberate.**
> What ships is the industry → material-category mapping, which the IFRS
> Foundation publishes and which contains no company-level data. Company → SICS is
> a different asset: the IFRS Foundation sells the bulk mapping, and the vendor
> files that carry one are licensed products. Redistributing a derived copy would
> mean handing on somebody else's data under our name, and shipping a toy
> stand-in would invite real runs against invented industries.
>
> **To find one company's industry**, search it by name, ticker or ISIN in the
> SASB Standards Navigator's Materiality Finder: <https://navigator.sasb.ifrs.org>.
> It is free and authoritative. For a whole universe you need the licensed mapping
> — a free per-company lookup is not a licence to extract thousands of rows.

---

## 7. Which model to run

There are two commands, not one command with an option, because a forgotten option
on a two-hour run is expensive and a second command name is not.

| | `materia-lite` | `materia-large` |
|---|---|---|
| what it is | one model, 26 categories | one model, 26 categories |
| download | ~376 MB | ~1.7 GB |
| runs on a laptop with no graphics card | yes | not sensibly |
| needs a graphics card of at least | — | 4 GB |
| use it for | almost everything | the most accurate scores |
| published | **not yet** | yes |

**MaterIA-Lite is not published yet.** Until it is, `materia-large` is the command
to run, and the rest of this README applies to it unchanged: same arguments, same
55 output columns. Where an example below says `materia-lite`, use `materia-large`.

They take exactly the same arguments and produce exactly the same columns.

**You cannot silently run the wrong one**: every output row is stamped with the
model name and weights ID in the `model` column, so a mix-up is visible in the file
itself and not only in your shell history.

If you run `materia-large` on a machine that cannot host it, you get an
instruction, not a crash:

```
MaterIA-Large needs about 4 GB of GPU memory, and this machine has no usable GPU.

Use the small model instead -- same 26 categories, same output file:
    materia-lite <your file> -o <output file>
```

---

## 8. Which weights produced my file?

Every row's `model` column names the model and a **weights ID**, for example
`MaterIA-Large a1b2c3d4e5f6`. The ID is computed by MaterIA, at the start of every
run, from the model files themselves: the weights, the tokenizer, and the settings
that turn the model's output into scores. Two copies of the same model always
have the same ID, wherever they came from; a model that differs in any way that
can change a score has a different one. Nobody assigns it, so it cannot be wrong.

**Version numbers are on the release pages.** Each page (Zenodo, Hugging Face)
lists every published version with its weights ID:

| version | weights ID |
|---|---|
| MaterIA-Large v1.0.0 | *(listed on the release page)* |

MaterIA carries the same list. When your weights are a published version, the run
says so (`= published MaterIA-Large v1.0.0`) and the manifest records it. When
they are not -- a pre-release copy, or a model someone changed -- the run still
works, and says `NOT a published release`. That is worth noticing before you
report results.

**To check a copy of the model** without scoring anything:

```bash
materia-large --identify --model-dir /path/to/the/model
```

It prints the full ID, and the hash of each file, so a mismatch with the release
page points to the file that differs.

**A published version is never changed and never withdrawn.** A retrained model
is published as a new version, with a new ID, and the old one stays available.
So a number in a paper traces back, through the ID in its output file, to the
exact weights that produced it, which anyone can download to reproduce it.

The run manifest (`.manifest.json` beside your results) records three things:

| what | pins | example |
|---|---|---|
| weights | the model, by its full weights ID | `MaterIA-Large a1b2c3d4e5f6…` |
| mapping | the SASB materiality matrix, which SASB itself revises | `sics-sasb-2026-08-10` |
| launcher | this program | `1.0.0` |

---

## 9. Large files and clusters

MaterIA never holds your file in memory whole, so it scores millions of rows on
an ordinary machine: a file of 16.7 million sentences needed about 2 GB of RAM
plus the model. What would otherwise fill memory goes to the work folder on disk
instead (below); for that file it took about 5 GB, freed when the run ends.

**Use Parquet for big files.** It reads and writes in a fraction of the time CSV
takes, and your own columns keep their types (dates stay dates):

```bash
pip install -e ".[parquet]"
materia-large calls.parquet -o calls_scored.parquet --text-column sentence
```

**Each distinct sentence is scored once.** Repeated sentences ("Thank you.",
"Next question, please.") get the score of their first occurrence, so a file
with many repeats runs faster, and a repeated sentence always has the same score.
The run summary reports how many distinct sentences there were.

**An interrupted run resumes.** While it works, MaterIA saves its progress in a
folder next to the output, `<output>.work`, every 100,000 sentences. Run the
same command again and it continues from the last save. The folder is deleted
when the output file is written; `--keep-work` keeps it. The folder remembers
which file, model and settings it belongs to, and MaterIA refuses to reuse one
from a different run. Put it elsewhere with `--work-dir` (on a cluster, use
scratch space), and change the save interval with `--chunk-rows`.

On a cluster, this means a batch job that runs out of time or is pre-empted can
simply be resubmitted. A minimal Slurm script:

```bash
#!/bin/bash
#SBATCH --gpus-per-node=1
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --requeue

export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
materia-large calls.parquet -o calls_scored.parquet \
    --model-dir /path/to/materia-large \
    --work-dir "$SCRATCH/materia_work"
```

**The batch size is measured, once per machine.** How many sentences fit on the
GPU at once, and how many it takes before the GPU is as fast as it gets, depends
on the card. The first time MaterIA scores a large file (10,000 distinct
sentences or more) on a GPU, it spends a few seconds measuring this and writes
the answer to `calibration.json` in the launcher's own folder. Later runs read it.
Each answer is tied to a fingerprint of the hardware and software it was
measured on -- GPU model and memory, PyTorch and CUDA versions, the model's
architecture -- and is used only where that fingerprint matches, so a copy of the
folder on another computer measures again rather than borrowing a wrong answer.

MaterIA writes nothing outside its own folder, your output and the work folder.
If it is installed where it should not write (a plain `pip install` into
Python's site-packages), it does not keep the log and measures on each large
run instead; set `MATERIA_CALIBRATION_LOG=/some/file.json` to keep it elsewhere.
`--recalibrate` measures again; `--batch-size N` skips all of this and uses N.

If the GPU runs out of memory anyway (something else started using it), MaterIA
halves its batches for the rest of the run and carries on. It scores the longest
sentences first, so this shows up in the first minute rather than hours in.

**Excel** holds at most 1,048,575 rows. MaterIA checks before it starts scoring
and asks you to choose `.csv` or `.parquet` for anything larger.

---

## 10. When something goes wrong

MaterIA never shows you a Python traceback for a problem with your data. It tells
you what is wrong, what your file actually contains, and what to do about it. If
you ever *do* see a traceback, that is a bug — please report it.

| what you see | what to do |
|---|---|
| `I cannot tell which column holds the sentences` | add `--text-column "<name>"` |
| `Not one row in your file could be matched to a SASB industry` | add a `sics` or `ticker` column — section 6 |
| `WARNING -- this does not look like one sentence per row` | add `--split-sentences`, or run `materia-split` — section 5 |
| `MaterIA-Large needs about 4 GB of GPU memory` | run `materia-lite` instead |
| `The GPU ran out of memory` | MaterIA already halved its batches to one sentence: close other programs using the GPU, or use `materia-lite` |
| `Reading Excel files needs one extra package` | `pip install openpyxl`, or save as CSV |
| a long silent pause at the start | the model is loading; the progress bar follows |

---

## 11. For a colleague who does read code

```
materia_core/
  run.py           the whole pipeline, in the order it happens; both commands call run()
  tables.py        reading/writing .csv, .xlsx and .parquet, in chunks
  lookup.py        identifier -> SICS; the swappable lookup interface
  materiality.py   the SASB matrix, the flags, the noisy-OR
  scoring.py       loading a model and producing 26 probabilities
  identity.py      the weights ID: a hash of what decides the scores
  calibration.py   the once-per-machine batch-size measurement
  splitter.py      the sentence splitter and `materia-split`
  length_check.py  detecting documents fed to a sentence model
  taxonomy.py      the 26 categories and the output contract
  version.py       the model families and the table of published weights
  data/            the SASB matrix and the industry list (no company data)
tests/
  test_end_to_end.py    behaviour: the three status paths, the contract, the guards
  test_dependencies.py  proves the dependency list is honest (see below)
```

Both commands are one call to `materia_core.run.run()` with a different `variant`.
There is no other difference between them.

**Dependencies.** `torch` and `transformers` only. `numpy`, `tqdm`, `safetensors`
and `tokenizers` arrive as dependencies of `transformers`; pandas is not used at
all. `openpyxl` and `pyarrow` are optional and imported lazily at the point of use;
the sentence splitter uses the standard library only.

That claim is *tested*, not just documented: `tests/test_dependencies.py` removes
pandas, spacy, openpyxl and sentencepiece from the Python import system entirely
and then runs a complete scoring job, so the list cannot quietly drift.

```bash
python tests/test_dependencies.py
python tests/test_end_to_end.py
```

**Scoring.** Reproduces the training pipeline's `DimScorer` exactly:
`sigmoid(logit / temperature[head])`, the "natural" prior. Retargeting the prior is
a research operation and is deliberately not exposed here.

**The materiality matrix** was extracted from the IFRS Foundation's own Materiality
Finder endpoints on 2026-08-10 — 77 industries, 26 categories, 421 material pairs.
Provenance: `materia_core/data/SICS_MAPPING_PROVENANCE.md`.
