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

## TL;DR

Install once (section 1), download the model (section 1, *Getting the model*), then
run **one** of these two commands. Which one depends on what a row of your file holds.

**1. Rows hold whole documents or paragraphs: the whole process.** MaterIA splits
each row into sentences, scores every sentence on the 26 categories, flags the
categories that SASB identifies as material for each company's industry, and
combines the flagged scores into one industry score:

```bash
materia-large mydocs.csv -o scored.csv --split-sentences --batch-size 32
```

**2. Rows already hold one sentence each.** MaterIA scores each row as it is, then
flags and combines exactly as in command 1:

```bash
materia-large mysentences.csv -o scored.csv --batch-size 32
```

On a computer without a graphics card of 4 GB or more, add `--use-cpu` (section 7).

`--batch-size 32` makes the run repeatable: the same model version with the same
batch size gives the same scores, digit for digit, on any computer with the same
kind of processor (section 8). Without it, MaterIA chooses a batch size for speed
on each machine.

> **MaterIA splits text into sentences only when you add `--split-sentences`.**
> Without it, every row is scored as it is, however long. If a row holds a
> paragraph, its score describes the paragraph as a whole, and anything past the
> model's 256-token limit is cut off. MaterIA warns you when many of your rows hold
> more than one sentence (section 5), but it never splits them on its own.

Both commands write a **folder** named after the output file and the model
version, which holds two files named the same way:

```
scored_MaterIA-Large-v1.0.0/
  scored_MaterIA-Large-v1.0.0.csv             your rows, with the 26 scores, the 26 flags and the industry score
  scored_MaterIA-Large-v1.0.0.manifest.json   which model, which SASB mapping and which settings produced them
```

**Keep and archive the whole folder.** The results without the manifest cannot be
traced to the model version, the SASB mapping or the settings that produced them
(section 8). Each run has its own folder, so one run can be archived or shared by
copying one folder.

Both models take the same arguments: use `materia-lite` in place of
`materia-large` for a very large study without a graphics card, or on a small
computer (section 7). Your file also needs each company's SASB industry,
in a `sics` column or through a lookup table (section 6).

---

## Contents

- [TL;DR](#tldr)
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
12. [Citation](#12-citation)

---

## 1. Installing

MaterIA needs **two** things installed that you probably do not have yet: PyTorch
(which runs the model) and Transformers (which loads it). Everything else it needs
comes with those two. In particular it does **not** need pandas.

The simplest way is from PyPI:

```bash
pip install MaterIA-SASB
```

Or, in a copy of this folder (from GitHub), open a terminal in the folder and run:

```bash
pip install -r requirements.txt
pip install -e .
```

Either way, that is the whole install. It gives you three new commands: `materia-lite`,
`materia-large` and `materia-split`.

**If your laptop has no NVIDIA graphics card** (this includes every Mac and most
university-issue laptops), install the smaller processor-only build of PyTorch
first — it is about a tenth of the size and runs both models:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install MaterIA-SASB
```

**If you would rather not install anything at all**, use the Colab notebook in
`colab/MaterIA_Colab.ipynb`. It runs in a web browser, on any computer, with
no install and no graphics card. Upload your CSV, run the cells, download the
result.

### Two optional extras

You only need these if you use the feature they belong to:

| If you want to… | run |
|---|---|
| read or write `.xlsx` files directly | `pip install "MaterIA-SASB[excel]"` |
| read or write `.parquet` files (section 9) | `pip install "MaterIA-SASB[parquet]"` |
| both | `pip install "MaterIA-SASB[all]"` |

(In a copy of this folder: `pip install -e ".[excel]"`, and so on.)

If you skip them, MaterIA tells you exactly which one to install at the moment you
need it. Saving your spreadsheet as CSV from Excel avoids the first one entirely.

### Getting the model

The software and the weights are distributed separately: the weights are too large
for a code repository, and they carry their own DOI. Each release page lists the
published versions with their weights ID (section 8).

| model | size | v1.0.0 | all versions |
|---|---|---|---|
| **MaterIA-Large** | 1.7 GB | <https://doi.org/10.5281/zenodo.22005141> | <https://doi.org/10.5281/zenodo.22005140> |
| **MaterIA-Lite** | 376 MB | <https://doi.org/10.5281/zenodo.22005195> | <https://doi.org/10.5281/zenodo.22005194> |

Cite the version DOI in a paper: it names the exact weights you used. The
all-versions DOI always leads to the newest version.

Each Zenodo record holds the model files themselves. Download all of them, and put
them in one folder inside the `model` folder of this program, which is the folder
holding this README. MaterIA then finds them without any setting:

```
materia_scorer/
  README.md
  model/
    MaterIA-Large/     config.json, model.safetensors, head.pt, scoring_meta.json,
                       tokenizer.json, tokenizer_config.json, ...
    MaterIA-Lite/      the same file names
```

**If you installed from PyPI**, the program's folder is the installed package,
`materia_core`, and the `model` folder goes inside it. Run `materia-large
--identify` before you download: it prints the exact folder to use.

The `model` folder is an ordinary folder, so you can open it and see every file
you downloaded. (Set `MATERIA_MODEL_ROOT` to use another folder in its place; it
must hold `MaterIA-Large/` and `MaterIA-Lite/` in the same way.)

If you would rather keep the model where you already have it, say so once per shell:

```bash
export MATERIA_LARGE_DIR=/path/to/the/model
```

(On Windows PowerShell: `$env:MATERIA_LARGE_DIR="C:\path\to\the\model"`.)

Or per run, with `--model-dir`. MaterIA looks in exactly that order — `--model-dir`,
then the environment variable, then the `model` folder — and if none of the three
holds a model it tells you all three.

---

## 2. Your first run

There are example files in `examples/`. Try one:

```bash
materia-lite examples/example_sentences.csv -o scored.csv --batch-size 32
```

You will see a progress bar, then a summary like this:

```
MaterIA -- MaterIA-Lite
  input        /home/you/examples/example_sentences.csv
  text column  'text'
  lookup       none (industries come from your own 'sics' column)
  weights      MaterIA-Lite v1.0.0 (c817d3ad34dc)  = published MaterIA-Lite v1.0.0, DOI 10.5281/zenodo.22005195
  output       /home/you/scored_MaterIA-Lite-v1.0.0
  rows         6  (6 distinct sentences)

----------------------------------------------------------------------
RUN SUMMARY
----------------------------------------------------------------------
  weights              MaterIA-Lite v1.0.0 (c817d3ad34dc)  = published MaterIA-Lite v1.0.0, DOI 10.5281/zenodo.22005195
  materiality mapping  sics-sasb-2026-08-10
  launcher             1.0.0
  device               cuda
  batches              --batch-size: up to 8,192 tokens, 32 sentences
  to repeat exactly    same model version, --batch-size 32, on a graphics card

  rows in              6
  rows scored          6
  distinct sentences   6  (each scored once)

  industry code came from
    your own column    6
    the lookup table   0
    nowhere            0

  materiality_status
    ok                   6

  output folder        /home/you/scored_MaterIA-Lite-v1.0.0
    results            scored_MaterIA-Lite-v1.0.0.csv
    run details        scored_MaterIA-Lite-v1.0.0.manifest.json
  Keep the whole folder: the run details record the weights, the
  materiality mapping and the settings that produced these results.
----------------------------------------------------------------------
```

Open `scored_MaterIA-Lite-v1.0.0/scored_MaterIA-Lite-v1.0.0.csv` in Excel. **Always
read the run summary.** It is the only place that tells you how many rows actually
got a materiality answer.

`-o scored.csv` writes a folder with two files in it, all three named after your
`-o` name and the model version: your results, and a manifest, which records
exactly which model, which materiality mapping and which settings produced them.
`-o results/run1.parquet` with MaterIA-Large writes
`results/run1_MaterIA-Large-v1.0.0/run1_MaterIA-Large-v1.0.0.parquet` and its
`.manifest.json`. A copy of the file that has lost its folder still names its
version, and so does every row (section 3). Weights that are not a published
release are named `unpublished` with their weights ID, for example
`scored_MaterIA-Lite-unpublished-3f9a1c2b7d4e`, so a test copy cannot pass for a
release.

**Keep the whole folder, and archive it as one unit.** The manifest is what makes
the run reproducible a year from now, and the results alone cannot be traced to the
model or the SASB mapping that produced them. Running the same command again
replaces the files in the folder; give each run its own `-o` name to keep both.

**One output folder holds one run.** If the folder already holds any other file
(for example `scored.csv` from an earlier `-o scored.csv`, when you now ask for
`-o scored.xlsx`), MaterIA stops before scoring and names the file. The results
and the manifest are replaced together, in one step, only after both are
completely written: if the disk fills up or the run is stopped while it writes
them, the folder still holds the previous results with their own manifest, and the
same command finishes the job without scoring again. The manifest also records the
size and SHA-256 checksum of its results file, so anyone can check that the two
belong together.

**MaterIA never writes over your input.** If `-o` would lead back to your input
file or your lookup table by any route (a link, or a folder reached under two
names, as on many clusters), it stops and says so. Do not edit the input file while
a run is working on it: MaterIA checks every row against what it scored and stops
if the file changed.

---

## 3. What the output file contains

This section describes the results file, `scored_MaterIA-Lite-v1.0.0.csv` in the
example above.
The manifest beside it is described in section 8.

Your own columns come first, unchanged. Then MaterIA always adds **the same 55
columns**, in the same order, no matter what your input looked like:

| how many | columns | what they are |
|---|---|---|
| 26 | `score_GHG`, `score_AQ`, … `score_BMR` | how strongly the sentence speaks to that category, between 0 and 1. **Always filled in.** |
| 26 | `material_GHG`, `material_AQ`, … `material_BMR` | 1 if that category is material for this company's industry, 0 if not |
| 1 | `overall_materiality` | the categories that matter for this industry, combined into one number |
| 1 | `materiality_status` | `ok`, `missing_sics`, or `invalid_sics:<what you wrote>` |
| 1 | `model` | the model, its version and its weights ID, e.g. `MaterIA-Large v1.0.0 (d40ccc383cdf)` (section 8). It stays with the row when you merge the results into another dataset. |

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
`--split-sentences` (section 5). **Without `--split-sentences`, MaterIA does not
split anything**: each row is scored as it is. For more than about a million rows,
see section 9.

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

**Excel files**: only the first worksheet is read. If the workbook has other
sheets, the run names them, and the manifest lists them.

**Text encoding.** Save CSV files as UTF-8 ("CSV UTF-8" in Excel's Save As). A
file that is UTF-8 apart from a few stray bytes (a line pasted from an old Windows
file) is still read as UTF-8; each stray byte is read as the character it most
likely is, and the run names the lines concerned so that you can check them.

---

## 5. One sentence per row — the thing most likely to go wrong

MaterIA scores **one sentence at a time**. That is what it was trained on.

> **By default, MaterIA does not split your text into sentences.** It scores each
> row of your file as one unit. Splitting happens only when you add
> `--split-sentences` to the scoring command, or when you run `materia-split`
> first. The TL;DR at the top shows both commands.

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

**MaterIA-Large is the model to use.** It gives the most accurate scores, and it
runs on a graphics card or on the processor. Choose MaterIA-Lite in the two cases
at the bottom of this table:

| your study | model | command |
|---|---|---|
| any size, on a computer with a graphics card of 4 GB or more | MaterIA-Large | `materia-large` |
| up to about 500,000 sentences, on the processor | MaterIA-Large | `materia-large --use-cpu` |
| more than about 500,000 sentences, with no graphics card (more than a day on a processor with MaterIA-Large) | MaterIA-Lite | `materia-lite` |
| fast answers on a small computer: an older laptop, or less than 8 GB of memory | MaterIA-Lite | `materia-lite` |

For a study of more than about 500,000 sentences, look for a graphics card before
you choose MaterIA-Lite: a university computing cluster (section 9) or the Google
Colab notebook in `colab/` runs MaterIA-Large on a graphics card.

| | `materia-lite` | `materia-large` |
|---|---|---|
| what it is | one model, 26 categories | one model, 26 categories |
| download | ~376 MB | ~1.7 GB |
| graphics card | not needed | 4 GB or more, or `--use-cpu` |
| speed on a processor (8-core desktop) | about 80,000 sentences an hour | about 20,000 sentences an hour |
| memory on a processor | about 3.5 GB | about 5 GB |
| published | v1.0.0, [10.5281/zenodo.22005195](https://doi.org/10.5281/zenodo.22005195) | v1.0.0, [10.5281/zenodo.22005141](https://doi.org/10.5281/zenodo.22005141) |

The speeds were measured on an Intel Core i7-10700 with `--batch-size 32`; a
laptop processor is usually slower. At those speeds MaterIA-Large scores a study
of 10,000 sentences in about half an hour on the processor.

They take exactly the same arguments and produce exactly the same columns. Where an
example in this README says `materia-lite`, `materia-large` works the same way.

**You cannot silently run the wrong one**: every output row is stamped with the
model name and weights ID in the `model` column, so a mix-up is visible in the file
itself and not only in your shell history.

**`--use-cpu`** makes a run score on the processor, on any computer.
`materia-lite` uses the processor by itself on a computer without a graphics card.
`materia-large` asks for `--use-cpu` there, so that a corpus of a million
sentences (about two days on a processor) never starts on the processor by
surprise. Without the option it stops at once and says what to do:

```
MaterIA-Large runs on a GPU with at least 4 GB of memory, and this machine has no usable GPU.

It also runs on the processor: add --use-cpu. An 8-core desktop processor scores about 20,000 sentences an hour; a laptop is usually slower.

Or use the small model -- same 26 categories, same output file, about three times faster on a processor:
    materia-lite <your file> -o <output file>
```

---

## 8. Which weights produced my file?

Every row's `model` column names the model, its version and a **weights ID**, for
example `MaterIA-Large v1.0.0 (d40ccc383cdf)`, and the output folder and file names
carry the same version. The ID is computed by MaterIA, at the start of every
run, from the model files themselves: the weights, the tokenizer, and the settings
that turn the model's output into scores. Two copies of the same model always
have the same ID, wherever they came from; a model that differs in any way that
can change a score has a different one. Nobody assigns it, so it cannot be wrong.

**Version numbers are on the release pages.** Each page (Zenodo, Hugging Face)
lists every published version with its weights ID:

| version | weights ID | DOI |
|---|---|---|
| MaterIA-Large v1.0.0 | `d40ccc383cdf9e643a3843c17ccbadd5b58952e245fae5a8288ef421beadbd94` | [10.5281/zenodo.22005141](https://doi.org/10.5281/zenodo.22005141) |
| MaterIA-Lite v1.0.0 | `c817d3ad34dc5cb5e5e1c8b9cf1d229c41c35b7eb9d23463aaad77d79388987a` | [10.5281/zenodo.22005195](https://doi.org/10.5281/zenodo.22005195) |

The `model` column of every row carries the version and the first 12 characters
of the ID: `MaterIA-Large v1.0.0 (d40ccc383cdf)` or `MaterIA-Lite v1.0.0 (c817d3ad34dc)`.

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

### The manifest: keep it with your results

The results file records the model version in every row and in its name.
Everything else that decided your numbers is in the manifest, `<name>.manifest.json`,
which every run writes into the output folder beside the results. Three versions:

| what | pins | example |
|---|---|---|
| weights | the model, by its full weights ID and published version | `MaterIA-Large d40ccc383cdf…`, `v1.0.0` |
| mapping | the SASB materiality matrix, which SASB itself revises | `sics-sasb-2026-08-10` |
| launcher | this program | `1.0.0` |

and the settings of the run: the maximum sentence length, the device and hardware,
the batch sizes, the versions of Python, PyTorch, CUDA and Transformers, whether
`--split-sentences` was used, where the industry codes came from, the counts in the
run summary, and what a repeat of the run needs (below).

**Include the whole output folder in your research records and in any replication
package**, not the results file alone. A later reader who has the folder can see
which published model and which SASB mapping produced the scores, download the same
model by its DOI, and repeat the run with the same settings.

### Repeating a run

**The same model version with the same settings gives the same scores, digit for
digit.** The settings that decide the last digits are the batch size and the kind
of processor that does the arithmetic: a graphics card (GPU) or the computer's
main processor (CPU). So:

1. For any run you will report, choose the batch size yourself:
   `--batch-size 32`. Without it, MaterIA measures a batch size on each machine for
   speed, and two machines can choose differently.
2. **Use the same batch size throughout your research**: for every file, every
   rerun and every robustness check. Scores from runs with one batch size can then
   be compared and pooled without any question about the batches.
3. Repeat the run with the same model version and the same `--batch-size` on the
   same kind of processor. (If you changed `--chunk-rows`, give that too.)

The run summary says what a repeat needs, in the line `to repeat exactly`, and the
manifest says the same under `repeat`, with `"exact": true` when every score of the
run can be reproduced that way.

**Between a graphics card and a processor, the scores agree to the second decimal.**
A graphics card computes in half precision for speed, and a processor in full
precision, so their last digits differ. We measured how much, scoring SEC filing
sentences on all 26 categories on an NVIDIA RTX 3070 graphics card and an Intel
Core i7-10700 processor:

| comparison | MaterIA-Lite (2,000 sentences) | MaterIA-Large (1,000 sentences) |
|---|---|---|
| same settings, run again, on either | identical | identical |
| graphics card vs processor, same batch size | at most 0.0051; on average 0.0002 | at most 0.0026; on average 0.0002 |
| on a graphics card, batch size 32 vs 64 | at most 0.0037 | at most 0.0027 |
| on a processor, batch size 32 vs 64 | at most 0.0000003 | at most 0.0000003 |

These are the largest differences measured over all 26 scores of every sentence.
Scores run from 0 to 1, so the largest difference between a graphics card and a
processor is about half of one hundredth. We measured one model of graphics card;
on another model, expect differences of the same small size. The manifest records
the graphics card or processor and the software versions of every run.

**If you really need to change the batch size, score on the processor.** On a
processor the batch size makes almost no difference (the last row of the table):
at most 0.0000003, which can change only the sixth and last decimal written in the
results file, and only for fewer than one score in a hundred. For a small study
this is practical with either model: on a desktop processor (an Intel Core
i7-10700), MaterIA-Large scores about 20,000 sentences an hour and MaterIA-Lite
about 80,000. Add `--use-cpu`, which makes the run use the processor even on a
computer with a graphics card:

```bash
materia-large mysentences.csv -o scored.csv --batch-size 32 --use-cpu
```

Score every file of the study the same way, so that all its scores come from the
processor.

**A run that resumes on another device.** If a run is stopped and the same command
resumes it on another device, for example started with `--use-cpu` and resumed on
the graphics card, MaterIA keeps the scores it already has and scores the rest on
the new device. It says so when it starts, and the manifest records how many
sentences each device scored (`repeat` → `devices`) and marks the run as not an
exact repeat. The manifest's `device` names where the scores came from (`cuda`,
`cpu`, or `mixed`); `device_this_attempt` names the device of the last attempt. To score every sentence on one device, delete the work folder and
start again.

---

## 9. Large files and clusters

MaterIA never holds your file in memory whole, so it scores millions of rows on
an ordinary machine: a file of 16.7 million sentences needed about 2 GB of RAM
plus the model. What would otherwise fill memory goes to the work folder on disk
instead (below); for that file it took about 5 GB, freed when the run ends.

**Use Parquet for big files.** It reads and writes in a fraction of the time CSV
takes, and your own columns keep their types (dates stay dates):

```bash
pip install "MaterIA-SASB[parquet]"
materia-large calls.parquet -o calls_scored.parquet --text-column sentence
```

**Each distinct sentence is scored once.** Repeated sentences ("Thank you.",
"Next question, please.") get the score of their first occurrence, so a file
with many repeats runs faster, and a repeated sentence always has the same score.
The run summary reports how many distinct sentences there were.

**An interrupted run resumes.** While it works, MaterIA saves its progress in a
work folder every 100,000 sentences. The work folder sits beside the output folder,
not inside it, so the output folder holds only what belongs in your records:
`-o calls_scored.parquet` with MaterIA-Large writes its results to
`calls_scored_MaterIA-Large-v1.0.0/` and uses `calls_scored_MaterIA-Large-v1.0.0.work`.
Run the same command again and it continues from the last save. The work folder is
deleted after the results and the manifest are written; `--keep-work` keeps it.
Put it elsewhere with `--work-dir` (on a cluster, use scratch space), and change
the save interval with `--chunk-rows`.

**Scores are kept by sentence, so you may edit your input between attempts.** The
work folder holds the scores of every sentence scored so far, whatever row it was
on. If a run stops and you then delete rows, correct a typo or add rows, the same
command scores only the sentences that are new and reuses the rest. A run with a
different model or model version does not reuse them: it stops and says so. Scores
kept from an attempt on an earlier version of the input were computed in other
batches, so on a graphics card they can differ from a fresh run in the third
decimal (section 8). For a run you will report, score the final version of your
input from a new work folder; the run summary says when this applies. Do not edit the
input *while* a run is working: MaterIA stops when it sees that, and the same
command then continues.

**Do not open or edit the files in the work folder.** They are MaterIA's working
files, with names ending in `.materia...` that no other program opens, and the
folder holds a `README - do not edit.txt` that says so. They are not meant to be
read: to see the sentences, run `materia-split` on your input, which writes a
normal spreadsheet. If a file in the work folder is changed anyway, nothing goes
wrong: MaterIA checks every file against a checksum, makes a changed file again
from your input, and scores again only the sentences whose scores were in a
changed file. You can always delete the whole work folder when no run is using
it; the next run then starts from the beginning.

**`--work-dir` must name a folder of MaterIA's own**: a new folder, an empty one, or
the work folder of an earlier attempt at the same run. MaterIA refuses a folder
that holds any other file, and one that is, holds, or sits inside the output
folder, because it deletes the work folder at the end. Even then it deletes only
the files it wrote itself, and it keeps an empty folder that you created.
`--work-dir "$TMPDIR"` is refused as soon as `$TMPDIR` holds any file;
`--work-dir "$TMPDIR/materia_work"` always works.

**One run at a time per output folder and per work folder.** A run marks both as
in use. A second run on either, such as the same job submitted twice, stops with a
message before it changes anything, and leaves the first run alone. A run that is
only paused (Ctrl-Z) keeps both. If a run was killed, the next run takes over and
resumes:
- on the same computer, at once;
- in a Slurm job that the scheduler requeued, at once, on whatever node it lands;
- on another computer otherwise (a requeued PBS, LSF or SGE job included), after a
  wait of at most 90 seconds, in which MaterIA checks that the killed run has
  stopped giving signs of life.

Run MaterIA as one task per job (`#SBATCH --ntasks=1`, the default). A job with
several tasks (`--nodes=2`, `srun -n 2`) starts MaterIA more than once at the same
time; the extra copies stop with a message that says so. If MaterIA ever refuses
a folder that no run is using, the message names the lock file; delete that file
and run again.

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
    --work-dir "${SCRATCH:?SCRATCH is not set}/materia_work_calls" \
    --batch-size 32
```

`${SCRATCH:?...}` stops the job when `$SCRATCH` is not set, before the path turns
into `/materia_work_calls`. Give each job its own work folder name.

**The batch size is measured, once per machine.** How many sentences fit on the
GPU at once, and how many it takes before the GPU is as fast as it gets, depends
on the card. The first time MaterIA scores a large file (10,000 distinct
sentences or more) on a GPU, it spends a few seconds measuring this and writes
the answer to `calibration.json` in the launcher's own folder. Later runs read it.
Each answer is tied to a fingerprint of the hardware and software it was
measured on -- GPU model and memory, PyTorch and CUDA versions, the model's
architecture -- and is used only where that fingerprint matches, so a copy of the
folder on another computer measures again rather than borrowing a wrong answer.

MaterIA writes nothing outside its own folder, your output folder and the work folder.
It reads the models from its own `model` folder unless you point it elsewhere.
After `pip install`, its own folder is `materia_core` inside Python's
site-packages. If that folder is read-only, MaterIA does not keep the log and
measures on each large run; set `MATERIA_CALIBRATION_LOG=/some/file.json` to
keep it elsewhere. MaterIA never replaces a `calibration.json` that it did not
write. If its own log is damaged (for example empty after a crash), MaterIA
keeps the damaged file as `calibration.json.damaged-<date>` and starts a new log.
Give `MATERIA_CALIBRATION_LOG` a `.json` file that only MaterIA uses: if the file
holds anything else, such as your own settings or the run's screen output,
MaterIA leaves the file alone and does not keep the log.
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
| `MaterIA-Large runs on a GPU with at least 4 GB of memory` | add `--use-cpu` to run it on the processor, or run `materia-lite` — section 7 |
| `The GPU ran out of memory` | MaterIA already halved its batches to one sentence: close other programs using the GPU and run again, add `--use-cpu`, or (with `materia-large`) use `materia-lite` |
| `Reading Excel files needs one extra package` | `pip install openpyxl`, or save as CSV |
| `The output folder ... already holds other files` | give this run its own `-o` name, or move those files out — section 2 |
| `... is inside the output folder` | your input would be replaced by the results: choose another `-o` name |
| `The work folder ... holds the scores of another model` | the work folder belongs to a run with another model version: give this run its own `-o` or `--work-dir` |
| `The work folder ... already holds files that MaterIA did not write` | give `--work-dir` a new folder, e.g. `<that folder>/materia_work` — section 9 |
| `Another MaterIA run is using the work folder` or `... is writing its results to` | the same job is already running: wait, or give this run its own `-o` or `--work-dir` |
| `I cannot write in the folder` | the `-o` or `--work-dir` folder is not yours to write to, or the disk or quota is full; the message says which |
| `... was changed while it was being scored` | leave the input file alone during a run, and run the same command again; the sentences already scored are kept |
| `Writing the results failed` | free disk space and run the same command again; nothing is scored twice |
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
  workfolder.py    the work folder: ownership, the lock, deleting only its own files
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

## 12. Citation

If you use MaterIA in your research, please cite the paper:

> Ma, Lin and Schiehll, Eduardo, MaterIA: A Fine-tuned Language Model for Measuring
> Sentence-level Relevance to SASB Categories (November 16, 2026). Available at
> SSRN: https://ssrn.com/abstract=7714298 or http://dx.doi.org/10.2139/ssrn.7714298

```bibtex
@misc{ma2026materia,
  author       = {Ma, Lin and Schiehll, Eduardo},
  title        = {{MaterIA}: A Fine-tuned Language Model for Measuring Sentence-level
                  Relevance to {SASB} Categories},
  year         = {2026},
  month        = nov,
  note         = {Available at SSRN: https://ssrn.com/abstract=7714298},
  doi          = {10.2139/ssrn.7714298},
  url          = {https://ssrn.com/abstract=7714298}
}
```

Please also cite the DOI of the model version you used (section 8), so readers
know which weights produced your scores.
