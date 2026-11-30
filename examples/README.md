# Example input files

| file | shows |
|---|---|
| `example_sentences.csv` | the ordinary case: one sentence per row, with a `sics` column, and the file the README's first run uses |
| `example_paragraphs.csv` | multi-sentence rows, to be scored with `--split-sentences` or run through `materia-split` first |
| `example_mixed_status.csv` | the three materiality paths: `ok`, `missing_sics`, `invalid_sics` |
| `example_no_industry.csv` | no industry at all — the run stops loudly instead of writing zeros |
| `example_cik.csv` | rows keyed by CIK, resolved through a lookup table you supply |
| `example_lookup.csv` | **the four-row shape of a lookup table**, not a usable mapping |

`example_cik.csv` needs a lookup table, because MaterIA ships none:

```bash
materia-lite examples/example_cik.csv -o out.csv --lookup examples/example_lookup.csv
```

The results go into a folder named after the output and the model version, e.g.
`out_MaterIA-Lite-v1.0.0/`, as `out_MaterIA-Lite-v1.0.0.csv` and its `.manifest.json`.
Keep the two files together.

`example_paragraphs.csv` holds several sentences per row. MaterIA splits rows into
sentences only when you ask:

```bash
materia-lite examples/example_paragraphs.csv -o paragraphs.csv --split-sentences
```

`example_lookup.csv` exists to show the file *format* — `identifier_type`,
`identifier`, `sics_code`, and an optional `company_name`, one row per identifier, so
a company with both a ticker and a CIK gets two rows. It covers two companies and is
not a mapping to run real work against.

MaterIA does not ship a company → industry table on purpose. The industry →
material-category mapping it does ship is published by the IFRS Foundation and holds
no company-level data; company → SICS is a licensed asset. To find one company's
industry, search it by name, ticker or ISIN in the SASB Standards Navigator's
Materiality Finder, <https://navigator.sasb.ifrs.org>. For a whole universe you need
the licensed mapping.
