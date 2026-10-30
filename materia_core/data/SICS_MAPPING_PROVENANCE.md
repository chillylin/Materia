# SICS® industries → 26 SASB General Issue Categories

Authoritative mapping of the 77 SICS industries (11 sectors) to the 26 SASB
General Issue Categories (GICs), extracted from the IFRS Foundation's own data,
not inferred.

## Provenance

| Piece | Source |
|---|---|
| 77 industries / 11 sectors | `https://www.ifrs.org/content/dam/ifrs/sasb/general/sics-industry-list-10102025.pdf` (10 Oct 2025) |
| Sector→industry list + descriptions | `GET https://owaeaasu09.execute-api.us-west-2.amazonaws.com/prod/navigator-data/sectorIndustry` |
| 5 dimensions × 26 GICs + definitions | `.../navigator-data/sustainability-dimensions` |
| Industry → GIC → disclosure topics | `.../navigator-data/industryTopics?industries=<77 codes>&locale=en-us` |

Those three endpoints are the backend of the **SASB Standards Navigator
Materiality Finder** (<https://navigator.sasb.ifrs.org/materiality-finder>);
they are served unauthenticated. Retrieved 2026-08-10.

The mapping is therefore exactly "the GIC is material for this industry iff the
industry's SASB Standard contains at least one disclosure topic classified under
that GIC" — which is the rule the Materiality Finder itself displays.

Content check: the extract reflects the current (post-2023) standards, e.g.
`FN-CB-410b Financed Emissions` is present for Commercial Banks.

## Files

- `sics_industry_gic_topics_long.csv` — 448 rows, one per (industry, GIC,
  disclosure topic). Columns: sector, industry_code, industry_name, gic_code,
  category_code, category_index, category_name, dimension, topic_code, topic_name.
- `sics_gic_matrix_77x26.csv` — 77 × 26 binary matrix; columns are the project's
  category codes in `SASB_CATEGORIES.txt` index order (GHG … BMR).
- `sics_to_sasb_categories.json` — `{industry_code: {sector, industry_name, categories[]}}`.
- `sasb_category_to_sics.json` — reverse index, `{category_code: [industry_code, …]}`.

## Code alignment with `SASB_CATEGORIES.txt`

GIC numeric code → project code (all 26 match one-to-one; only spelling differs,
IFRS uses "Labour Practices" / "Competitive Behaviour"):

```
110 GHG   120 AQ    130 EM    140 WWM   150 WHMM  160 EI
210 HR    220 CP    230 DS    240 AA    250 PQ    260 CW    270 SP
310 LP    320 EHS   330 EDI
410 PDLM  420 BMR   430 SCM   440 MSE   450 PICC
510 BE    520 CB    530 LRE   540 CIRM  550 SRM
```

Category 26 ("Irrelevant") is a project-local class with no SASB counterpart.

## Summary statistics

421 industry–category pairs. Categories per industry: min 2, max 11, mean 5.5.

Industries per category (of 77):

```
PDLM 37   EM 33   EHS 27   PQ 26   GHG 25   WWM 25   WHMM 19   SCM 19
MSE  19   BE 18   AQ 17    CIRM 16 DS 15    SP 15    EI 14     CW 14
LP   12   EDI 12  CB 11    AA 8    PICC 8   BMR 7    SRM 7     HR 6
CP    6   LRE 5
```
