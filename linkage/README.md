# Linkage: VRscores employers to Compustat firms (GVKEY), triangulated and audited

Turns the VRscores-to-Compustat name match into a documented linkage with a measured error rate, following
Akcigit & Goldschlag (2025): a link is trusted when independent sources agree (Compustat names, the patent route
through PatentsView and DISCERN 2.0, and the size trajectory), every link is labelled by how it was confirmed,
selection into the linked sample is shown, and precision is measured by a blind two-coder audit.
No political variable is read while links are built.

| File | What it is |
|---|---|
| `polisy_triangulate.py` | the code; put it in your POLISY folder in Google Drive |
| `POLISY_linkage.ipynb` | the Colab notebook that runs the steps in order |
| `Linkage_instructions.pdf` (`.tex`) | step-by-step instructions, including what goes in the paper |
| `linkage_sensitivity.do` | Stata template: the thesis model once per link set |
| `name_embed.py` | optional test of an embedding name matcher (the supervisor's `company_name_matcher`, or LinkTransformer) against the current name check; changes no link |
| `tests/test_name_embed.py` | code-path test for `name_embed.py` with a stand-in model: `python tests/test_name_embed.py .` |
| `cnm_match_run.py` | the Paper-1 name match with the Company Name Matcher, steps 0-7, ending in `cnm_run_report_v1.xlsx` |
| `tests/test_cnm_match_run.py` | code-path test for `cnm_match_run.py` with a stand-in model: `python tests/test_cnm_match_run.py .` |
| `cnm_trace_report.py` | the traceability workbook: every firm, link, weight and rule traced to its evidence (SEC, Compustat, VRscores, code lines) |
| `tests/test_name_years.py` | code-path test for the multi-year name match: `python tests/test_name_years.py .` |
| `tests/test_triangulate.py` | code-path test on small made-up files: `python tests/test_triangulate.py . --with-core <POLISY_DA folder>` |

It reads the outputs of the POLISY pipeline and lab (module 04's name match, the VRscores Parquet, the lab's patent
layer and DISCERN tables) and writes everything to POLISY/linkage in Google Drive.

## Testing an embedding name matcher (`name_embed.py`)

In Colab, after `tri.build_links()`:

```python
!pip install -q company-name-matcher            # brings sentence-transformers
import name_embed as ne
res = ne.match_names()                           # easonanalytica/cnm-multilingual-small-v2
# res = ne.match_names(settings={"backend": "linktransformer"})   # LinkTransformer's company-name model
# fill 'correct' in POLISY/linkage/name_embed/cnm/audit_new_matches.xlsx, then:
ne.audit_result()
```

It reports how many name-check pairs the model also finds, how many new pairs it proposes, and whether DISCERN or the
size check agrees with them. The threshold (0.85) and margin (0.03) are starting values to calibrate with
`threshold_sweep.csv` and the hand check, not established standards.

## Step 1 on its own: the name match (`tri.name_match()`)

Matches VRscores employers to Compustat companies by name only, on every year 2012-2022, with no patents, DISCERN or
two-source rule. Writes `POLISY/linkage/name_match/vr_compustat_name_match.xlsx`: every pair with its tier and a status
(clear, or one of three reasons to check by hand). Needs only the VRscores employer file and Compustat.

## Name match years (version 1.3)

The name check (E1) now uses every Compustat year from 2012 to 2022, not module 04's single year (2015): a firm listed
after 2015 or delisted before it, and an employer that was small in 2015, can now be name-matched. Uniqueness is tested
against every firm in those years. Module 04's file is still read, for comparison and for the baseline set.

```python
tri.build_links()                                         # every year 2012-2022 (default)
tri.build_links(settings={"name_years": (2012, 2024)})    # another window
tri.build_links(settings={"name_source": "module04"})     # the old 2015-only match, for comparison
```
`pip install rapidfuzz` for fuzzy names (otherwise exact names only).
