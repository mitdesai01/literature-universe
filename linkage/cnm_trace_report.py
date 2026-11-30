# -*- coding: utf-8 -*-
"""cnm_trace_report: one Excel workbook that traces every number of the Paper-1 name match back to its evidence.

What it writes (POLISY/polisy_da/data/keys/cnm/cnm_trace_report_<tag>.xlsx)
  Title, Walkthrough       what was done, step by step, with the count at every step and a worked example per case
  Firm summary             one row per Paper-1 firm: identifiers, names, industry, Compustat figures, match status,
                           main VRscores employer, number of subsidiary employers, links to SEC EDGAR and the website
  Employer links           one row per firm-employer link (accepted, pending review or blocked): which name matched,
                           the cleaned forms that were compared, the rule that decided, scores, years, worker counts,
                           and links to the Exhibit 21 filings that list the subsidiary
  Exhibit 21 filings       every 10-K Exhibit 21 that lists a linked subsidiary, with a direct SEC link per filing
  Weights by year          every employer of every firm in every sample year, its VRscores workers and its weight
  Firm-year panel          the final numbers per firm and year (workers, coverage, subsidiary share) as formulas
                           over the weights, next to the Compustat figures for the same year
  Review lists             firms not matched and why, with their top candidates; links waiting for a person
  Rules and assumptions    every rule, threshold and adjustment, why it was chosen, and the code line that applies it
  Sources                  every input file with its SHA-256, version and a link to its origin
  Data dictionary          every column of every sheet

It reads only names, identifiers, years, worker counts and Compustat figures. It never reads a party, donation or
ideology variable: the Paper-1 sample is read for gvkey, fyear, permno_adj, name_permno_adj and GICS codes only.

How to run (Colab, after cnm_match_run has finished, in the same session)
  %pip install -q xlsxwriter duckdb
  import cnm_trace_report as ctr            # load it like cnm_match_run (see the README)
  ctr.build(cmr.CONFIG)                     # the same settings as the run
"""
from __future__ import annotations

import glob
import json
import tempfile
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

__version__ = "1.0 (2026-11-30)"

REPO = "https://github.com/mitdesai01/literature-universe"
# the commit that holds cnm_match_run 1.3: code links point to the exact lines that produced the run
MATCH_COMMIT = "19ff14759e6cfa0b53317e864a5789b970e76110"
MATCH_FILE = "linkage/cnm_match_run.py"
TRACE_FILE = "linkage/cnm_trace_report.py"
BRANCH = "claude/dipi-cbsa-reference-lookup-bx46cx"
SAMPLE_YEARS = (2012, 2021)
EDGAR_COMPANY = "https://www.sec.gov/cgi-bin/browse-edgar?action=getcompany&CIK={cik}&type=10-K&dateb=&owner=include&count=40"
EDGAR_INDEX = "https://www.sec.gov/Archives/edgar/data/{cik}/{acc}/"
SOURCES = {
    "VRscores": ("Kagan, Frake and Hurst (2025), VRscores: A New Measure and Dataset of Workforce Politics Using Voter "
                 "Registrations, SSRN 5104795", "https://ssrn.com/abstract=5104795"),
    "Compustat": ("S&P Compustat North America, Fundamentals Annual, via WRDS (licensed; records are not public, so "
                  "they are cited by gvkey and fiscal year)", "https://wrds-www.wharton.upenn.edu/"),
    "DIPI": ("Mannor and Busenbark (2025), Organizational Leadership File (DIPI); codebook shared by the authors",
             "https://drive.google.com/file/d/1EMFdCg4jjVLqoQ9p5RccHDEEiKePedys/view"),
    "DISCERN": ("Arora, Belenzon, Sheer et al., DISCERN 2.0 (Zenodo, version 2.0.1)", "https://zenodo.org/record/3594642"),
    "Exhibit 21": ("WRDS Company Subsidiary Data: subsidiaries listed in SEC Exhibit 21 of 10-K filings",
                   "https://wrds-www.wharton.upenn.edu/pages/data-announcements/wrds-company-subsidiary-data"),
    "SEC EDGAR": ("U.S. Securities and Exchange Commission, EDGAR filings (the original 10-Ks and Exhibit 21s)",
                  "https://www.sec.gov/edgar/search/"),
    "Model": ("LinkTransformer company-name model dell-research-harvard/lt-wikidata-comp-en (Arora and Dell 2023, "
              "arXiv 2309.00789)", "https://huggingface.co/dell-research-harvard/lt-wikidata-comp-en"),
    "Code": ("This project's code: cnm_match_run.py (the match) and cnm_trace_report.py (this workbook)",
             f"{REPO}/blob/{MATCH_COMMIT}/{MATCH_FILE}"),
}
# every rule of the match: (rule, setting key or value, why, pattern that finds the line of code that applies it)
RULES = [
    ("Firms matched", "Paper-1 analytical sample, firms with a fiscal year in 2012-2021",
     "VRscores starts in 2012 and the Paper-1 panel ends in 2021, so only these firm-years can receive VRscores data.",
     'gv = set(p.gvkey)'),
    ("Political columns of the sample are not read", "only gvkey, fyear, name_permno_adj",
     "Links must be built without political information, so the match cannot be tuned to the results.",
     'want = {"gvkey", "fyear", "year", "name_permno_adj"}'),
    ("Firm names used", "Compustat conm, DIPI companyName, DISCERN name_permno_adj",
     "Compustat holds today's name; DIPI and DISCERN often hold the name used during the sample years "
     "(e.g. MicroStrategy, now Strategy Inc).", 'names.append(pnames.rename('),
    ("Compustat labels removed", "-CL A, -OLD, -REDH, (OLD), (THE) ...",
     "Labels Compustat adds to names are not part of the company name; 29% of tagged names were missed by the first "
     "pattern, so the pattern allows no space before the hyphen.", 'TAGS = re.compile('),
    ("Compustat abbreviations written out", "BLDG, INTL, HLDG, INS, MGMT ... (ABBREV list)",
     "Compustat abbreviates; VRscores writes names in full. True matches such as Installed BLDG Products scored "
     "below the cutoff before.", 'def expand_abbrev(name):'),
    ("Name cleaning for exact matching", "module 04's norm_name (polisy_core), copied",
     "The same cleaning as the earlier POLISY name match keeps the two procedures comparable.", 'def _norm_name_copy(s):'),
    ("Exact match accepted", "identical cleaned names; not short, not generic, not another firm's",
     "Identical names are the strongest evidence a name match can give.", 'cand["auto_accept_exact"] = ('),
    ("Several employers with the same name", "accept only one holding 90%+ of their workers; else review",
     "One firm name can belong to several VRscores employers (local units, duplicates); without a dominant one a "
     "person decides.", 'exact_share >= 0.90'),
    ("Model", "dell-research-harvard/lt-wikidata-comp-en (LinkTransformer)",
     "The suggested easonanalytica model gave every name nearly the same embedding (accuracy 0.52 on its own test "
     "pairs); this model scored 0.83 and has a citable paper.", '"MODEL": "dell-research-harvard/lt-wikidata-comp-en"'),
    ("Model sanity check", "identical names must score at least 0.10 above unrelated ones",
     "Stops a run before it starts if the model cannot tell names apart (the failure of the first run).",
     'def sanity_check(enc):'),
    ("Candidates kept per firm", "K = 10", "Keeps true matches that score low for a person to find.", '"K": 10,'),
    ("Automatic accept by the model", "top candidate, score >= 0.85, second candidate 0.02 lower, name not flagged",
     "Fixed before any results (pre-registration logic); the hand review decides whether 0.85 stays.",
     'cand["auto_accept_model"] = ('),
    ("Short and generic firm names", "3 characters or fewer; one common word", "Too little information to be sure.",
     'df["short_flag"] = df.name_norm.str.len() <= 3'),
    ("Subsidiary names", "US subsidiaries in the parent's 10-K Exhibit 21, fiscal years 2011-2023",
     "Exhibit 21 is the firm's own legal list of subsidiaries; S-4 and other forms describe deals, not ownership.",
     '"SUB_FORMS": ('),
    ("Filers without a gvkey", "linked through their SEC CIK in Compustat", "Recovers filings WRDS left unlinked.",
     'ckey = ('),
    ("Subsidiary key", "only legal endings removed; Holdings, Group kept",
     "With module 04's cleaning 'Logistics Holdings' became 'logistics' and matched unrelated employers.",
     'def strict_key(s):'),
    ("Common one-word subsidiary names", "wordfreq Zipf frequency >= 3.0 -> review",
     "Words like Henry or Gateway match unrelated employers; famous brands (Google) are also common words, so the "
     "review list is sorted by size.", '"SUB_COMMON_ZIPF": 3.0,'),
    ("Subsidiary named like another firm, or employer of another firm", "blocked",
     "An employer cannot belong to two firms; e.g. 'Apple Inc' listed by another company.",
     'm["other_firm_conflict"] ='),
    ("Model matches of subsidiary names", "never used",
     "About 4 in 20 were right in v3; reviewing 13,000 of them would not pay off.", 'm["model_only"] = ~m.exact_flag'),
    ("Fiscal year of a filing", "year of the report date, minus 1 if the year ends January to May",
     "Compustat's fiscal-year convention, so Exhibit 21 years line up with Compustat fyear.",
     's["fyear"] = d.dt.year - (d.dt.month <= 5).astype(int)'),
    ("Years a subsidiary counts", "years its parent listed it, plus one year either side (this workbook)",
     "Exhibit 21 is filed once a year and acquisitions happen during the year.",
     "trace:inside = W.fyear.between(W.sub_first_year - 1, W.sub_last_year + 1)"),
    ("VRscores year vs fiscal year", "VRscores calendar year = Compustat fiscal year (this workbook)",
     "The simplest alignment; a firm whose fiscal year ends early in the year is off by a few months.",
     'trace:W = W.merge(vr.rename(columns={"year": "fyear"}), on=["vrid", "fyear"])'),
    ("Weights", "employer's VRscores workers / all accepted employers' workers, per firm and year (this workbook)",
     "The supervisors' decision: a firm's workforce composition is the worker-weighted average of its employers.",
     'trace:W["weight"] = W.employee_count / W.firm_year_total'),
    ("Status of every link", "provisional until the hand review",
     "Automatic accepts are checked by blind hand coding before the crosswalk is final.",
     'trace:f["status"] = np.where(f.auto_accept, "accepted (provisional)", "pending review")'),
]


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _cmr():
    import sys
    m = sys.modules.get("cnm_match_run")
    if m is None:
        raise SystemExit("load cnm_match_run first (the same loading cell as for the run)")
    return m


def _code_lines(cmr):
    """Line numbers of the rules in the cnm_match_run that is loaded; links point to the pinned commit only when the
    loaded file is version 1.3 (otherwise to the branch, with a note)."""
    src = Path(cmr.__file__).read_text().splitlines()
    own = Path(__file__).read_text().splitlines()
    pinned = cmr.__version__.startswith("1.3")
    ref = MATCH_COMMIT if pinned else BRANCH
    out = {}
    for _, _, _, pat in RULES:
        if not pat:
            continue
        if pat.startswith("trace:"):          # a rule applied in this workbook's own code
            p = pat[len("trace:"):]
            hit = next((i + 1 for i, line in enumerate(own) if p in line and "trace:" not in line), None)
            out[pat] = (hit, f"{REPO}/blob/{BRANCH}/{TRACE_FILE}#L{hit}" if hit else None)
        else:
            hit = next((i + 1 for i, line in enumerate(src) if pat in line), None)
            out[pat] = (hit, f"{REPO}/blob/{ref}/{MATCH_FILE}#L{hit}" if hit else None)
    return out, pinned


# ----------------------------------------------------------------------------------------------- inputs
def _panel(C):
    want = {"gvkey", "fyear", "permno_adj", "name_permno_adj", "gics2", "gics4"}   # never the political columns
    p = pd.read_csv(C["PANEL"], usecols=lambda c: c.lower() in want, low_memory=False)
    p.columns = [c.lower() for c in p.columns]
    p["gvkey"] = p.gvkey.astype(str).str.replace(r"\.0+$", "", regex=True).str.zfill(6)
    return p[p.fyear.between(*SAMPLE_YEARS)]


def _compustat(C, gvkeys):
    want = {"gvkey", "fyear", "conm", "tic", "cik", "cusip", "state", "city", "naics", "sic", "weburl", "emp", "sale",
            "at", "indfmt", "fyr", "datadate"}
    c = pd.read_csv(C["COMP"], dtype=str, usecols=lambda x: x.lower() in want, low_memory=False)
    c.columns = [x.lower() for x in c.columns]
    if "indfmt" in c.columns:
        c = c[c.indfmt.eq("INDL")]
    c["gvkey"] = c.gvkey.str.zfill(6)
    c["fyear"] = pd.to_numeric(c.fyear, errors="coerce")
    for k in ("emp", "sale", "at"):
        c[k] = pd.to_numeric(c[k], errors="coerce") if k in c.columns else np.nan
    c = c[c.gvkey.isin(gvkeys) & c.fyear.between(2010, 2023)]
    return c.sort_values(["gvkey", "fyear"]).drop_duplicates(["gvkey", "fyear"], keep="last")


def _dipi(C, gvkeys):
    d = pd.read_csv(C["DIPI"], usecols=lambda x: x in ("gvkey", "companyName", "stockTicker"), dtype=str)
    d["gvkey"] = d.gvkey.str.zfill(6)
    return d[d.gvkey.isin(gvkeys)].drop_duplicates("gvkey").set_index("gvkey")


def _vr_counts(C, vrids):
    import pyarrow.parquet as pq
    t = pq.read_table(C["VR"], columns=["vrid", "year", "employee_count"],        # worker counts only
                      filters=[("vrid", "in", sorted(vrids))])
    v = t.to_pandas()
    return v.groupby(["vrid", "year"], as_index=False).employee_count.max()


def _exhibit21_rows(C, gvkeys, comp_cik):
    """Every 10-K Exhibit 21 row of a US subsidiary of the firms, with its SEC links (the same filter as the match)."""
    import duckdb
    files = sorted(glob.glob(str(C["SUBS"])))
    if not files:
        return None
    tmp = Path(tempfile.mkdtemp(prefix="trace_ex21_"))
    csvs = []
    for f in files:
        if f.lower().endswith(".zip"):
            with zipfile.ZipFile(f) as z:
                for m in z.namelist():
                    if m.lower().endswith(".csv"):
                        z.extract(m, tmp / Path(f).stem)
                        csvs.append(str(tmp / Path(f).stem / m))
        else:
            csvs.append(f)
    forms = ", ".join("'" + x + "'" for x in C["SUB_FORMS"])
    src = "[" + ", ".join("'" + p.replace("'", "''") + "'" for p in csvs) + "]"
    con = duckdb.connect()
    r = con.execute(f"""
        SELECT lpad(gvkey, 6, '0') AS gvkey, cik, accession, coname, form, fdate, rdate,
               coalesce(nullif(clean_company, ''), subsidiary_name) AS sub_name, subsidiary_name AS name_as_filed,
               location, subdiv_code, ex21url, formurl
        FROM read_csv({src}, header=true, all_varchar=true, union_by_name=true)
        WHERE form IN ({forms}) AND country_code = 'US'""").df()
    con.close()
    miss = r.gvkey.isna() | r.gvkey.eq("000000")
    if comp_cik is not None and len(comp_cik):
        r.loc[miss, "gvkey"] = r.loc[miss, "cik"].astype(str).str.zfill(10).map(comp_cik)
    r = r[r.gvkey.isin(gvkeys)].dropna(subset=["sub_name"])
    d = pd.to_datetime(r.rdate, errors="coerce").fillna(pd.to_datetime(r.fdate, errors="coerce"))
    r["fyear"] = d.dt.year - (d.dt.month <= 5).astype(int)
    r = r.dropna(subset=["fyear"]).astype({"fyear": int})
    r = r[r.fyear.between(*C["SUB_YEARS"])]
    r["filing_index"] = [EDGAR_INDEX.format(cik=int(c), acc=str(a).replace("-", "")) if str(c).isdigit() and a else None
                         for c, a in zip(r.cik, r.accession)]
    return r


# ----------------------------------------------------------------------------------------------- the links
def _reason(row):
    if row.get("short_flag"):
        return "name too short to be sure (3 characters or fewer after cleaning)"
    if row.get("generic_flag"):
        return "name is one common word"
    if row.get("exact_conflict"):
        return "the same cleaned name belongs to another Paper-1 firm"
    if row.get("exact_multi_vrid"):
        return "several VRscores employers carry this name and none holds 90% of their workers"
    return "no automatic rule applies"


def build_links(cmr, C, out, tag):
    cand = pd.read_parquet(out / f"cnm_candidates_{tag}.parquet")
    Q = pd.read_parquet(out / f"cnm_query_names_{tag}.parquet")
    R = pd.read_parquet(out / f"cnm_ref_names_{tag}.parquet", columns=["vrid", "company_name", "name_norm", "name_embed"])
    sp = out / f"cnm_sub_candidates_{tag}.parquet"
    subs = pd.read_parquet(sp) if sp.exists() else None

    # firm-name links: accepted, and exact matches waiting for a person
    exact_pending = cand.exact_flag & ~cand.auto_accept
    f = cand[cand.auto_accept | exact_pending].copy()
    f["relation"] = "same firm"
    f["route"] = np.where(f.auto_accept_exact, "exact firm name", np.where(f.auto_accept_model, "model, firm name",
                                                                          "exact firm name"))
    f["status"] = np.where(f.auto_accept, "accepted (provisional)", "pending review")
    f["rule"] = np.where(f.auto_accept_exact,
                         "Exact: the cleaned firm name equals the cleaned employer name; name not short or generic; "
                         "no other Paper-1 firm has it; the only employer with it, or one holding 90%+ of their workers",
                         np.where(f.auto_accept_model,
                                  "Model: top candidate with cosine score >= 0.85 and the next candidate at least 0.02 "
                                  "lower; name not short or generic",
                                  [f"Not accepted automatically: {_reason(r)}" for r in f.to_dict("records")]))
    # which of the firm's names produced an exact match, and the cleaned forms compared
    qn = Q[["gvkey", "name_raw", "name_source", "name_norm"]].rename(columns={"name_raw": "matched_firm_name",
                                                                              "name_source": "matched_name_source",
                                                                              "name_norm": "firm_name_cleaned"})
    rn = R[["vrid", "name_norm"]].rename(columns={"name_norm": "employer_name_cleaned"})
    ex = qn.merge(rn, left_on="firm_name_cleaned", right_on="employer_name_cleaned")
    ex = ex.drop_duplicates(["gvkey", "vrid"])
    f = f.merge(ex, on=["gvkey", "vrid"], how="left")
    model_rows = f.matched_firm_name.isna()
    f.loc[model_rows, "matched_firm_name"] = f.loc[model_rows, "name_raw"]
    f.loc[model_rows, "matched_name_source"] = f.loc[model_rows, "name_source"]
    f = f.merge(rn, on="vrid", how="left", suffixes=("", "_r"))
    f["employer_name_cleaned"] = f.employer_name_cleaned.fillna(f.get("employer_name_cleaned_r"))
    f = f.merge(qn.drop_duplicates(["gvkey", "matched_firm_name"])[["gvkey", "matched_firm_name", "firm_name_cleaned"]]
                .rename(columns={"firm_name_cleaned": "fc2"}), on=["gvkey", "matched_firm_name"], how="left")
    f["firm_name_cleaned"] = f.firm_name_cleaned.fillna(f.fc2)
    f = f.rename(columns={"company_name": "employer_name"})
    keep_f = ["gvkey", "gvkey_name", "vrid", "employer_name", "relation", "route", "status", "rule",
              "matched_firm_name", "matched_name_source", "firm_name_cleaned", "employer_name_cleaned", "cosine_score",
              "rank", "gap_to_next", "exact_flag", "m04_flag", "m04_tier", "short_flag", "generic_flag",
              "exact_conflict", "exact_multi_vrid", "exact_share", "near_tie_flag", "size_ratio", "size_flag",
              "years_gap_flag", "vr_year_first", "vr_year_last", "vr_emp_median", "vr_emp_max"]
    f = f[[c for c in keep_f if c in f.columns]]

    links = [f]
    if subs is not None and len(subs):
        s = subs[subs.auto_accept_sub | subs.review_sub | (subs.exact_flag & (subs.other_firm_conflict
                                                                              | subs.sub_conflict))].copy()
        s["relation"] = "subsidiary"
        s["route"] = "exact subsidiary name (Exhibit 21)"
        s["status"] = np.where(s.auto_accept_sub, "accepted (provisional)",
                               np.where(s.review_sub, "pending review", "blocked"))
        s["rule"] = np.where(
            s.auto_accept_sub,
            "Subsidiary: a US subsidiary the firm listed in its 10-K Exhibit 21 has exactly the employer's name "
            "(only legal endings removed); not short, a place, a common word, another firm's name or another firm's "
            "employer",
            np.where(s.review_sub, "Pending: the subsidiary name is one common English word (wordfreq >= 3.0), e.g. "
                                   "Henry, Gateway or Google; a person decides",
                     "Blocked: the employer is already another firm's, or the subsidiary carries another firm's name"))
        s["matched_firm_name"] = s.subsidiary_name
        s["matched_name_source"] = "exhibit21_subsidiary_name"
        s["firm_name_cleaned"] = s.subsidiary_name.map(cmr.strict_key)
        s["employer_name_cleaned"] = s.vr_name.map(cmr.strict_key)
        s = s.rename(columns={"vr_name": "employer_name", "sub_score": "cosine_score"})
        keep_s = keep_f + ["subsidiary_name", "sub_first_year", "sub_last_year", "sub_n_years", "sub_state",
                           "common_word_flag", "other_firm_conflict", "sub_conflict"]
        links.append(s[[c for c in keep_s if c in s.columns]])
    L = pd.concat(links, ignore_index=True)
    names = cand.drop_duplicates("gvkey").set_index("gvkey").gvkey_name
    L["gvkey_name"] = L.gvkey.map(names)
    order = {"accepted (provisional)": 0, "pending review": 1, "blocked": 2}
    L = L.assign(_o=L.status.map(order), _r=L.relation.ne("same firm")).sort_values(
        ["gvkey", "_r", "_o", "vr_emp_max"], ascending=[True, True, True, False]).drop(columns=["_o", "_r"])
    L = L.drop_duplicates(["gvkey", "vrid", "relation"]).reset_index(drop=True)
    L.insert(0, "link_id", [f"L{i + 1:05d}" for i in range(len(L))])
    return L, cand, subs


# ----------------------------------------------------------------------------------------------- the build
def build(config=None, out_name=None):
    t0 = time.time()
    cmr = _cmr()
    C = dict(cmr.CONFIG)
    C.update(config or {})
    out = Path(C["OUT"])
    tag = C["TAG"]
    man = json.loads((out / f"cnm_run_manifest_{tag}.json").read_text())
    code, pinned = _code_lines(cmr)

    log("trace: building the links")
    L, cand, subs = build_links(cmr, C, out, tag)
    firms = sorted(cand.gvkey.unique())
    panel = _panel(C)
    panel = panel[panel.gvkey.isin(firms)]
    comp = _compustat(C, set(firms))
    comp_cik = None
    if "cik" in comp.columns:
        comp_cik = (comp.dropna(subset=["cik"]).assign(cik=lambda d: d.cik.str.zfill(10)).drop_duplicates("cik")
                    .set_index("cik").gvkey)
    dipi = _dipi(C, set(firms))

    log("trace: reading the Exhibit 21 filings for the linked subsidiaries")
    ex21 = _exhibit21_rows(C, set(firms), comp_cik)
    if ex21 is not None and "subsidiary_name" in L.columns:
        sl = L[L.relation.eq("subsidiary")][["link_id", "gvkey", "subsidiary_name"]]
        F = ex21.merge(sl, left_on=["gvkey", "sub_name"], right_on=["gvkey", "subsidiary_name"])
        F = F.sort_values(["link_id", "fyear", "fdate"]).drop_duplicates(["link_id", "accession"])
        firstlast = F.groupby("link_id").agg(first_filing_date=("fdate", "first"), first_ex21=("ex21url", "first"),
                                             first_index=("filing_index", "first"), last_filing_date=("fdate", "last"),
                                             last_ex21=("ex21url", "last"), last_index=("filing_index", "last"),
                                             filings_listing_it=("accession", "nunique"),
                                             fiscal_years_listed=("fyear", lambda s: ", ".join(map(str, sorted(set(s))))))
        L = L.merge(firstlast, left_on="link_id", right_index=True, how="left")
    else:
        F = pd.DataFrame(columns=["link_id", "fyear", "fdate", "form", "accession", "name_as_filed", "location",
                                  "ex21url", "filing_index"])

    log("trace: worker counts and weights by year")
    acc = L[L.status.eq("accepted (provisional)")]
    vr = _vr_counts(C, set(acc.vrid))
    fy = panel[["gvkey", "fyear"]].drop_duplicates()
    W = acc[["link_id", "gvkey", "vrid", "relation", "sub_first_year", "sub_last_year"]
            if "sub_first_year" in acc.columns else ["link_id", "gvkey", "vrid", "relation"]].merge(fy, on="gvkey")
    if "sub_first_year" in W.columns:
        sub = W.relation.eq("subsidiary")
        inside = W.fyear.between(W.sub_first_year - 1, W.sub_last_year + 1)
        W = W[~sub | inside]
    W = W.merge(vr.rename(columns={"year": "fyear"}), on=["vrid", "fyear"])
    W = W[W.employee_count > 0].sort_values(["gvkey", "fyear", "relation", "employee_count"],
                                              ascending=[True, True, True, False]).reset_index(drop=True)
    W["key"] = W.gvkey + "|" + W.fyear.astype(int).astype(str)
    tot = W.groupby("key").employee_count.sum()
    W["firm_year_total"] = W.key.map(tot)
    W["weight"] = W.employee_count / W.firm_year_total

    P = fy.copy()
    P["key"] = P.gvkey + "|" + P.fyear.astype(int).astype(str)
    P = P.merge(comp[[c for c in ("gvkey", "fyear", "emp", "sale", "at") if c in comp.columns]], on=["gvkey", "fyear"],
                how="left")
    P["vr_workers"] = P.key.map(tot).fillna(0)
    P["n_employers"] = P.key.map(W.groupby("key").size()).fillna(0).astype(int)
    P["n_subsidiary_employers"] = P.key.map(W[W.relation.eq("subsidiary")].groupby("key").size()).fillna(0).astype(int)
    P["sub_workers"] = P.key.map(W[W.relation.eq("subsidiary")].groupby("key").employee_count.sum()).fillna(0)
    P["coverage"] = np.where(P.emp > 0, P.vr_workers / (P.emp * 1000), np.nan)
    P["sub_share"] = np.where(P.vr_workers > 0, P.sub_workers / P.vr_workers, np.nan)
    P = P.sort_values(["gvkey", "fyear"]).reset_index(drop=True)

    log("trace: firm summary")
    S = _firm_summary(firms, cand, L, P, panel, comp, dipi, subs)
    path = out / (out_name or f"cnm_trace_report_{tag}.xlsx")
    _write(path, C, man, code, pinned, S, L, F, W, P, cand, panel, subs)
    log(f"trace report written in {time.time() - t0:.0f}s: {path}")
    return path


def _firm_summary(firms, cand, L, P, panel, comp, dipi, subs):
    first = cand.drop_duplicates("gvkey").set_index("gvkey")
    last_c = comp.sort_values("fyear").groupby("gvkey").last()
    S = pd.DataFrame(index=pd.Index(firms, name="gvkey"))
    S["compustat_name"] = last_c.conm.reindex(S.index) if "conm" in last_c else first.gvkey_name.reindex(S.index)
    S["dipi_name"] = dipi.companyName.reindex(S.index) if "companyName" in dipi.columns else None
    pn = panel.dropna(subset=["name_permno_adj"]).drop_duplicates("gvkey").set_index("gvkey") \
        if "name_permno_adj" in panel.columns else pd.DataFrame()
    S["discern_name"] = pn.name_permno_adj.reindex(S.index) if len(pn) else None
    S["permno_adj"] = pn.permno_adj.reindex(S.index) if len(pn) and "permno_adj" in pn else None
    for c in ("tic", "cik", "cusip", "state", "city", "naics", "sic", "weburl", "fyr"):
        S[c] = last_c[c].reindex(S.index) if c in last_c.columns else None
    S["ticker_dipi"] = dipi.stockTicker.reindex(S.index) if "stockTicker" in dipi.columns else None
    for c in ("gics2", "gics4"):
        S[c] = panel.drop_duplicates("gvkey").set_index("gvkey")[c].reindex(S.index) if c in panel.columns else None
    yrs = panel.groupby("gvkey").fyear
    S["sample_years"] = (yrs.min().astype(int).astype(str) + "-" + yrs.max().astype(int).astype(str)).reindex(S.index)
    S["sample_firm_years"] = yrs.nunique().reindex(S.index)
    cm = comp[comp.fyear.between(*SAMPLE_YEARS)].groupby("gvkey")
    S["compustat_emp_median_thousands"] = cm.emp.median().reindex(S.index)
    S["compustat_sales_median_musd"] = cm.sale.median().reindex(S.index)
    S["compustat_assets_median_musd"] = cm["at"].median().reindex(S.index)
    S["compustat_last_fyear"] = first.comp_last_fyear_any.reindex(S.index) if "comp_last_fyear_any" in first else None
    acc = L[L.status.eq("accepted (provisional)")]
    own = acc[acc.relation.eq("same firm")]
    sub = acc[acc.relation.eq("subsidiary")]
    pend = L[L.status.eq("pending review")]
    own_route = own.groupby("gvkey").route.first()
    S["match_status"] = np.select(
        [S.index.isin(own[own.route.eq("exact firm name")].gvkey), S.index.isin(own.gvkey), S.index.isin(sub.gvkey),
         S.index.isin(pend.gvkey)],
        ["matched by own name (exact)", "matched by own name (model)", "matched only through subsidiaries",
         "not matched yet: pending review"], "not matched")
    S["own_name_route"] = own_route.reindex(S.index)
    main = own.sort_values("vr_emp_max", ascending=False).drop_duplicates("gvkey").set_index("gvkey")
    S["main_vrid"] = main.vrid.reindex(S.index)
    S["main_employer"] = main.employer_name.reindex(S.index)
    S["main_score"] = main.cosine_score.reindex(S.index)
    S["own_name_employers"] = own.groupby("gvkey").vrid.nunique().reindex(S.index).fillna(0).astype(int)
    S["subsidiary_employers"] = sub.groupby("gvkey").vrid.nunique().reindex(S.index).fillna(0).astype(int)
    S["pending_links"] = pend.groupby("gvkey").vrid.nunique().reindex(S.index).fillna(0).astype(int)
    S["vr_workers_mean_per_year"] = P.groupby("gvkey").vr_workers.mean().reindex(S.index)
    S["coverage_mean"] = P.groupby("gvkey").coverage.mean().reindex(S.index)
    S["subsidiary_share_mean"] = P.groupby("gvkey").sub_share.mean().reindex(S.index)
    gap = set(own[own.years_gap_flag.eq(True)].gvkey) if "years_gap_flag" in own.columns else set()
    words = {"short_flag": "short name", "generic_flag": "generic name", "trunc_flag": "name possibly cut off"}
    flags = []
    for g in S.index:
        r = first.loc[g] if g in first.index else {}
        f = [words[k] for k in words if bool(r.get(k, False))]
        if g in gap:
            f.append("left Compustat before the employer's last VRscores year")
        flags.append("; ".join(f))
    S["flags"] = flags
    top = cand[cand["rank"].eq(1)].set_index("gvkey")
    S["top_candidate_if_unmatched"] = np.where(S.match_status.isin(["not matched", "not matched yet: pending review"]),
                                               top.company_name.reindex(S.index), None)
    S["top_score_if_unmatched"] = np.where(S.match_status.isin(["not matched", "not matched yet: pending review"]),
                                           top.cosine_score.reindex(S.index), np.nan)
    return S.reset_index()


# ----------------------------------------------------------------------------------------------- writing
DICT = {
    "Firm summary": {
        "gvkey": "Compustat firm identifier (six digits, kept as text)",
        "compustat_name": "Compustat company name (conm), latest fiscal year in the file: the current name",
        "dipi_name": "Company name in the DIPI file", "discern_name": "DISCERN/CRSP name (name_permno_adj)",
        "permno_adj": "DISCERN firm identifier used in the Paper-1 sample", "tic": "Ticker (Compustat)",
        "cik": "SEC Central Index Key (Compustat): the link to SEC EDGAR", "cusip": "CUSIP (Compustat)",
        "state": "Headquarters state (Compustat)", "city": "Headquarters city (Compustat)",
        "naics": "NAICS industry code (Compustat)", "sic": "SIC industry code (Compustat)",
        "weburl": "Company website (Compustat)", "fyr": "Fiscal year-end month (Compustat)",
        "ticker_dipi": "Ticker in the DIPI file", "gics2": "GICS sector (Paper-1 sample)",
        "gics4": "GICS industry group (Paper-1 sample)",
        "sample_years": "First and last fiscal year of the firm in the Paper-1 sample within 2012-2021",
        "sample_firm_years": "Number of the firm's fiscal years in the Paper-1 sample within 2012-2021",
        "compustat_emp_median_thousands": "Median Compustat employees (thousands, worldwide), fiscal years 2012-2021",
        "compustat_sales_median_musd": "Median Compustat sales (millions of US$), fiscal years 2012-2021",
        "compustat_assets_median_musd": "Median Compustat total assets (millions of US$), fiscal years 2012-2021",
        "compustat_last_fyear": "Last fiscal year of the firm anywhere in the Compustat file",
        "match_status": "How the firm got its VRscores employers (provisional until the hand review)",
        "own_name_route": "Route of the firm's own-name match: exact name or model",
        "main_vrid": "VRscores identifier of the firm's largest own-name employer",
        "main_employer": "VRscores name of that employer", "main_score": "Model cosine score of that employer (0-1)",
        "own_name_employers": "Accepted VRscores employers matched by the firm's own name",
        "subsidiary_employers": "Accepted VRscores employers matched through Exhibit 21 subsidiaries",
        "pending_links": "Links waiting for a person (see Employer links, status 'pending review')",
        "vr_workers_mean_per_year": "Mean over the sample years of the firm's VRscores workers (Firm-year panel)",
        "coverage_mean": "Mean VRscores workers / Compustat employees (Firm-year panel); about 0.1 is typical",
        "subsidiary_share_mean": "Mean share of the firm's VRscores workers who are at subsidiaries",
        "flags": "Warnings: short, generic or possibly cut-off name; firm left Compustat early",
        "top_candidate_if_unmatched": "For unmatched firms: the model's most similar VRscores employer",
        "top_score_if_unmatched": "Its cosine score",
        "SEC EDGAR": "Link: the firm's 10-K filings on SEC EDGAR (by CIK)", "Website": "Link: the company website",
        "Links": "Link: the firm's first row in Employer links",
    },
    "Employer links": {
        "link_id": "Identifier of the link, used in Weights by year and Exhibit 21 filings",
        "gvkey": "Compustat firm", "gvkey_name": "Firm name", "vrid": "VRscores employer identifier",
        "employer_name": "VRscores employer name", "relation": "same firm, or subsidiary of the firm",
        "route": "How the link was found", "status": "accepted (provisional), pending review, or blocked",
        "rule": "The rule that decided, in words", "matched_firm_name": "The firm or subsidiary name that matched",
        "matched_name_source": "Where that name comes from (Compustat, DIPI, DISCERN, Exhibit 21)",
        "firm_name_cleaned": "That name after cleaning (what was compared)",
        "employer_name_cleaned": "The employer name after the same cleaning",
        "cosine_score": "Model similarity of the two names (0-1; exact matches are compared on cleaned names)",
        "rank": "Rank of the employer among the firm's 10 model candidates", "gap_to_next": "Score minus next score",
        "exact_flag": "Cleaned names identical", "m04_flag": "Pair also found by POLISY module 04 (2015 match)",
        "m04_tier": "Module 04 tier", "short_flag": "Firm name 3 characters or fewer",
        "generic_flag": "Name is one common word or a place", "exact_conflict": "Name shared by two Paper-1 firms",
        "exact_multi_vrid": "Several employers carry the firm's exact name",
        "exact_share": "This employer's share of the workers of all same-name employers",
        "near_tie_flag": "Second candidate within 0.02 of the first",
        "size_ratio": "VRscores workers / Compustat employees (information only)",
        "size_flag": "Ratio outside 0.002-1.5 (information only)",
        "years_gap_flag": "Firm left Compustat more than a year before the employer's last VRscores year",
        "vr_year_first": "First VRscores year of the employer", "vr_year_last": "Last VRscores year",
        "vr_emp_median": "Median VRscores workers per year", "vr_emp_max": "Largest VRscores workers in a year",
        "subsidiary_name": "Subsidiary name as listed in Exhibit 21 (WRDS clean_company)",
        "sub_first_year": "First fiscal year the parent listed the subsidiary",
        "sub_last_year": "Last fiscal year the parent listed it", "sub_n_years": "Fiscal years listed",
        "sub_state": "State of the subsidiary in Exhibit 21", "common_word_flag": "One common English word",
        "other_firm_conflict": "Employer or name belongs to another Paper-1 firm",
        "sub_conflict": "Name listed by two firms' Exhibit 21s",
        "first_filing_date": "Filing date of the first 10-K listing the subsidiary",
        "first_ex21": "Link: Exhibit 21 of that filing", "first_index": "Link: SEC filing index of that filing",
        "last_filing_date": "Filing date of the last 10-K listing it", "last_ex21": "Link: its Exhibit 21",
        "last_index": "Link: its SEC filing index", "filings_listing_it": "Number of 10-Ks listing it",
        "fiscal_years_listed": "Fiscal years in which it was listed",
    },
    "Exhibit 21 filings": {
        "link_id": "The link in Employer links", "gvkey": "Firm", "coname": "Filer name",
        "fyear": "Fiscal year of the 10-K", "fdate": "Filing date", "form": "Form type",
        "accession": "SEC accession number", "name_as_filed": "Subsidiary name as written in the exhibit",
        "location": "Jurisdiction in the exhibit", "Exhibit 21": "Link: the exhibit on SEC EDGAR",
        "Filing index": "Link: the filing's index page on SEC EDGAR",
    },
    "Weights by year": {
        "weight_id": "Row identifier", "gvkey": "Firm", "fyear": "Fiscal year (= VRscores year)",
        "link_id": "The link in Employer links", "vrid": "VRscores employer", "relation": "same firm / subsidiary",
        "employee_count": "VRscores matched workers of the employer in that year (vr_employer.parquet)",
        "key": "gvkey|fyear, the key into Firm-year panel",
        "firm_year_total": "Formula: the firm's VRscores workers that year (from Firm-year panel)",
        "weight": "Formula: employee_count / firm_year_total; the weight of the employer in the firm's composition",
    },
    "Firm-year panel": {
        "gvkey": "Firm", "fyear": "Fiscal year in the Paper-1 sample", "key": "gvkey|fyear",
        "emp": "Compustat employees (thousands, worldwide)", "sale": "Compustat sales (millions of US$)",
        "at": "Compustat total assets (millions of US$)",
        "vr_workers": "Formula: sum of employee_count in Weights by year for this key",
        "n_employers": "Formula: number of employers in Weights by year for this key",
        "n_subsidiary_employers": "Formula: of which subsidiaries",
        "sub_workers": "Formula: workers at subsidiaries", "coverage": "Formula: vr_workers / (emp x 1000)",
        "sub_share": "Formula: sub_workers / vr_workers",
    },
}


def _write(path, C, man, code, pinned, S, L, F, W, P, cand, panel, subs):
    import xlsxwriter
    wb = xlsxwriter.Workbook(str(path), {"strings_to_urls": False, "nan_inf_to_errors": True})
    base = {"font_name": "Arial", "font_size": 10}
    fm = {k: wb.add_format({**base, **v}) for k, v in {
        "txt": {}, "wrap": {"text_wrap": True, "valign": "top"}, "bold": {"bold": True},
        "title": {"bold": True, "font_size": 16}, "sub": {"italic": True, "font_color": "#555555"},
        "head": {"bold": True, "bg_color": "#CC0000", "font_color": "#FFFFFF", "text_wrap": True, "valign": "top",
                 "border": 1},
        "h2": {"bold": True, "font_size": 12, "font_color": "#CC0000"},
        "link": {"font_color": "#0645AD", "underline": 1}, "int": {"num_format": "#,##0"},
        "dec": {"num_format": "0.000"}, "pct": {"num_format": "0.0%"}, "num": {"num_format": "#,##0.0"},
        "id": {"num_format": "@"}}.items()}

    def url(ws, r, c, u, label):
        if isinstance(u, str) and u.startswith(("http://", "https://", "internal:")):
            ws.write_url(r, c, u, fm["link"], label)
        elif isinstance(u, str) and u and "." in u:          # a bare website such as www.apple.com
            ws.write_url(r, c, "http://" + u.strip(), fm["link"], label)
        else:
            ws.write_blank(r, c, None)

    def table(ws, df, widths=None, idcols=(), numfmt=None, start=0):
        for j, col in enumerate(df.columns):
            ws.write(start, j, col, fm["head"])
            ws.set_column(j, j, (widths or {}).get(col, 16))
        for i, row in enumerate(df.itertuples(index=False), start=start + 1):
            for j, v in enumerate(row):
                col = df.columns[j]
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    ws.write_blank(i, j, None)
                elif col in idcols:
                    ws.write_string(i, j, str(v), fm["id"])
                elif isinstance(v, (bool, np.bool_)):
                    ws.write_string(i, j, "yes" if v else "", fm["txt"])
                elif isinstance(v, (int, float, np.integer, np.floating)):
                    ws.write_number(i, j, float(v), fm[(numfmt or {}).get(col, "txt")])
                else:
                    ws.write_string(i, j, str(v), fm["txt"])
        ws.freeze_panes(start + 1, 2)
        ws.autofilter(start, 0, start + len(df), len(df.columns) - 1)

    sheets = ["Title", "Walkthrough", "Firm summary", "Employer links", "Exhibit 21 filings", "Weights by year",
              "Firm-year panel", "Review lists", "Rules and assumptions", "Sources", "Data dictionary"]
    ws = {n: wb.add_worksheet(n) for n in sheets}

    # ---------------- Title
    t = ws["Title"]
    t.set_column(0, 0, 4)
    t.set_column(1, 1, 120)
    t.write(1, 1, "Paper-1 name match: VRscores employers to Compustat firms. Traceability report", fm["title"])
    t.write(2, 1, "Prepared for the Research Team", fm["bold"])
    t.write(3, 1, f"Run {C['TAG']} of {man.get('run_at', '?')}; cnm_match_run {man.get('script', '?')}; "
                  f"this workbook cnm_trace_report {__version__}, written {time.strftime('%Y-%m-%d %H:%M')}", fm["sub"])
    lines = [
        "Every link in this workbook is PROVISIONAL: the automatic accepts are checked by a blind hand review before "
        "the crosswalk is final.",
        "No party, donation or ideology variable was read to make this workbook or the match it reports.",
        "", "How to read it, in order:"]
    for i, s_ in enumerate(lines, start=5):
        t.write(i, 1, s_, fm["wrap"])
    r = 5 + len(lines)
    for n, what in [("Walkthrough", "what was done, step by step, with the count at each step and worked examples"),
                    ("Firm summary", "one row per firm: identifiers, names, figures, status; links to SEC and website"),
                    ("Employer links", "every firm-employer link: the names compared, the rule, the evidence links"),
                    ("Exhibit 21 filings", "every 10-K Exhibit 21 that lists a linked subsidiary, with SEC links"),
                    ("Weights by year", "every employer of every firm-year, its workers and weight (formulas)"),
                    ("Firm-year panel", "the final numbers per firm and year (formulas over the weights)"),
                    ("Review lists", "firms not matched and links waiting for a person"),
                    ("Rules and assumptions", "every rule and adjustment, why, and the line of code that applies it"),
                    ("Sources", "every input file, its fingerprint and where it comes from"),
                    ("Data dictionary", "every column explained")]:
        t.write_url(r, 1, f"internal:'{n}'!A1", fm["link"], f"{n}: {what}")
        r += 1

    # ---------------- Walkthrough
    w = ws["Walkthrough"]
    w.set_column(0, 0, 6)
    w.set_column(1, 1, 95)
    w.set_column(2, 2, 16)
    w.set_column(3, 3, 30)
    w.write(0, 1, "Walkthrough: from the Paper-1 sample to a weighted workforce per firm and year", fm["title"])
    w.write(1, 1, "Prepared for the Research Team", fm["bold"])
    w.write_row(3, 0, ["Step", "What was done", "Count", "Where to see it"], fm["head"])
    acc = L[L.status.eq("accepted (provisional)")]
    nf = S.gvkey.nunique()
    steps = [
        ("1", "Firms to match: the Paper-1 analytical sample, firms with a fiscal year in 2012-2021 (VRscores starts "
              "in 2012).", nf, "Firm summary"),
        ("2", "Firm names collected: Compustat (today's name), DIPI and DISCERN (often the name used during the "
              "sample), labels such as -OLD removed, Compustat abbreviations written out.",
         int(pd.read_parquet(Path(C["OUT"]) / f"cnm_query_names_{C['TAG']}.parquet").shape[0]), "Employer links"),
        ("3", "VRscores employers with any year in 2012-2022, each compared with every firm name (the 10 most "
              "similar kept per firm).", int(pd.read_parquet(Path(C["OUT"]) / f"cnm_ref_names_{C['TAG']}.parquet",
                                                             columns=["vrid"]).vrid.nunique()),
         "Employer links (rank)"),
        ("4", "Exact stage: firms whose cleaned name equals a VRscores employer's cleaned name, accepted when the "
              "name is not short, generic or another firm's, and one employer holds 90%+ of the same-name workers.",
         int(S.match_status.eq("matched by own name (exact)").sum()), "Firm summary (match_status)"),
        ("5", "Model stage: for the rest, the top candidate is accepted at a cosine score of 0.85 or more with no "
              "close second.", int(S.match_status.eq("matched by own name (model)").sum()), "Employer links (route)"),
        ("6", "Subsidiaries: US subsidiaries in each firm's 10-K Exhibit 21 matched to VRscores employers by exact "
              "name; they join the firm as subsidiaries.", int(acc.relation.eq("subsidiary").sum()),
         "Employer links (relation = subsidiary)"),
        ("6a", "Firms covered only through subsidiaries", int(S.match_status.eq("matched only through subsidiaries")
                                                               .sum()), "Firm summary"),
        ("7", "Links waiting for a person (common one-word names, duplicate employers, short names)",
         int(L.status.eq("pending review").sum()), "Review lists"),
        ("8", "Weights: each accepted employer's share of the firm's VRscores workers in each year; subsidiaries "
              "count in the years their parent listed them, plus one year either side.", len(W), "Weights by year"),
        ("9", "Firm-year panel: VRscores workers, coverage and subsidiary share per firm and year, as formulas over "
              "the weights.", len(P), "Firm-year panel"),
        ("10", "Firms with no VRscores employer yet", int(S.match_status.eq("not matched").sum()), "Review lists"),
    ]
    for i, (n, what, cnt, where) in enumerate(steps, start=4):
        w.write(i, 0, n, fm["bold"])
        w.write(i, 1, what, fm["wrap"])
        w.write_number(i, 2, cnt, fm["int"])
        w.write_url(i, 3, f"internal:'{where.split(' (')[0]}'!A1", fm["link"], where)
    r = 4 + len(steps) + 2
    w.write(r, 1, "Worked examples: follow one firm from start to finish", fm["h2"])
    r += 1
    examples = []
    sub_rich = S[S.match_status.eq("matched by own name (exact)") & (S.subsidiary_employers > 0)]
    if len(sub_rich):
        examples.append(("A firm matched by its own name, with subsidiaries",
                         sub_rich.sort_values("subsidiary_employers", ascending=False).gvkey.iloc[0]))
    for status, label in [("matched only through subsidiaries", "A firm covered only through a subsidiary"),
                          ("matched by own name (model)", "A firm matched by the model"),
                          ("not matched yet: pending review", "A firm waiting for a person"),
                          ("not matched", "A firm with no VRscores employer")]:
        x = S[S.match_status.eq(status)]
        if len(x):
            examples.append((label, x.gvkey.iloc[0]))
    lrow = {g: i for i, g in reversed(list(enumerate(L.gvkey, start=1)))}
    srow = {g: i for i, g in enumerate(S.gvkey, start=1)}
    prow = {g: i for i, g in reversed(list(enumerate(P.gvkey, start=1)))}
    for label, g in examples:
        s_ = S[S.gvkey.eq(g)].iloc[0]
        w.write(r, 1, f"{label}: {s_.compustat_name} (gvkey {g})", fm["bold"])
        r += 1
        ls = L[L.gvkey.eq(g)]
        acc_g = ls[ls.status.eq("accepted (provisional)")]
        txt = [f"Status: {s_.match_status}. Own-name employers {s_.own_name_employers}, subsidiary employers "
               f"{s_.subsidiary_employers}, pending {s_.pending_links}."]
        for x in acc_g.head(3).itertuples():
            txt.append(f"Link {x.link_id}: '{x.matched_firm_name}' ({x.matched_name_source}) -> VRscores "
                       f"'{x.employer_name}' ({x.vrid}); {x.rule.split(':')[0]}; cleaned names "
                       f"'{x.firm_name_cleaned}' = '{x.employer_name_cleaned}'.")
        if len(acc_g) > 3:
            txt.append(f"... and {len(acc_g) - 3} more accepted links.")
        pg = P[P.gvkey.eq(g)]
        if len(pg):
            y = pg.iloc[len(pg) // 2]
            txt.append(f"Fiscal {int(y.fyear)}: VRscores workers {y.vr_workers:,.0f} across {y.n_employers} employers "
                       f"(sum of employee_count in Weights by year); Compustat employees "
                       f"{(y.emp or 0) * 1000:,.0f}; coverage {y.coverage if pd.notna(y.coverage) else float('nan'):.3f}.")
        for line in txt:
            w.write(r, 1, line, fm["wrap"])
            r += 1
        if g in srow:
            w.write_url(r, 1, f"internal:'Firm summary'!A{srow[g] + 1}", fm["link"], "-> its row in Firm summary")
            r += 1
        if g in lrow:
            w.write_url(r, 1, f"internal:'Employer links'!A{lrow[g] + 1}", fm["link"], "-> its links in Employer links")
            r += 1
        if g in prow:
            w.write_url(r, 1, f"internal:'Firm-year panel'!A{prow[g] + 1}", fm["link"], "-> its years in Firm-year panel")
            r += 1
        r += 1

    # ---------------- Firm summary
    fs = ws["Firm summary"]
    first_link = {g: i for i, g in reversed(list(enumerate(L.gvkey, start=1)))}
    cols = list(S.columns)
    fs.write_row(0, 0, cols + ["SEC EDGAR", "Website", "Links"], fm["head"])
    widths = {"compustat_name": 30, "dipi_name": 26, "discern_name": 26, "main_employer": 32, "match_status": 30,
              "flags": 34, "top_candidate_if_unmatched": 30}
    for j, c in enumerate(cols + ["SEC EDGAR", "Website", "Links"]):
        fs.set_column(j, j, widths.get(c, 14))
    num = {"compustat_emp_median_thousands": "num", "compustat_sales_median_musd": "num",
           "compustat_assets_median_musd": "num", "vr_workers_mean_per_year": "int", "coverage_mean": "dec",
           "subsidiary_share_mean": "pct", "main_score": "dec", "top_score_if_unmatched": "dec"}
    nP = len(P)
    for i, row in enumerate(S.itertuples(index=False), start=1):
        d = row._asdict()
        for j, c in enumerate(cols):
            v = d[c]
            if c == "vr_workers_mean_per_year":
                fs.write_formula(i, j, f"=IFERROR(AVERAGEIFS('Firm-year panel'!$G$2:$G${nP + 1},"
                                       f"'Firm-year panel'!$A$2:$A${nP + 1},$A{i + 1}),\"\")", fm["int"],
                                 "" if pd.isna(v) else float(v))
            elif c == "coverage_mean":
                fs.write_formula(i, j, f"=IFERROR(AVERAGEIFS('Firm-year panel'!$K$2:$K${nP + 1},"
                                       f"'Firm-year panel'!$A$2:$A${nP + 1},$A{i + 1}),\"\")", fm["dec"],
                                 "" if pd.isna(v) else float(v))
            elif v is None or (isinstance(v, float) and np.isnan(v)):
                fs.write_blank(i, j, None)
            elif c in ("gvkey", "cik", "cusip", "naics", "sic", "permno_adj", "gics2", "gics4"):
                fs.write_string(i, j, str(v).replace(".0", "") if c != "gvkey" else str(v), fm["id"])
            elif isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool):
                fs.write_number(i, j, float(v), fm[num.get(c, "txt")])
            else:
                fs.write_string(i, j, str(v), fm["txt"])
        cik = str(d.get("cik") or "").replace(".0", "")
        url(fs, i, len(cols), EDGAR_COMPANY.format(cik=cik.zfill(10)) if cik.isdigit() else None, "10-K filings")
        url(fs, i, len(cols) + 1, d.get("weburl"), "website")
        if d["gvkey"] in first_link:
            fs.write_url(i, len(cols) + 2, f"internal:'Employer links'!A{first_link[d['gvkey']] + 1}", fm["link"],
                         "links")
    fs.freeze_panes(1, 2)
    fs.autofilter(0, 0, len(S), len(cols) + 2)

    # ---------------- Employer links
    el = ws["Employer links"]
    lcols = [c for c in L.columns if c not in ("first_ex21", "first_index", "last_ex21", "last_index")]
    hdr = lcols + (["first Exhibit 21", "first filing index", "last Exhibit 21", "last filing index"]
                   if "first_ex21" in L.columns else []) + ["SEC EDGAR (firm)"]
    el.write_row(0, 0, hdr, fm["head"])
    widths = {"gvkey_name": 28, "employer_name": 32, "rule": 60, "matched_firm_name": 30, "firm_name_cleaned": 26,
              "employer_name_cleaned": 26, "route": 22, "status": 20, "subsidiary_name": 30}
    for j, c in enumerate(hdr):
        el.set_column(j, j, widths.get(c, 13))
    cikmap = S.set_index("gvkey").cik.to_dict()
    nums = {"cosine_score": "dec", "gap_to_next": "dec", "exact_share": "pct", "size_ratio": "dec",
            "vr_emp_median": "int", "vr_emp_max": "int"}
    for i, row in enumerate(L.itertuples(index=False), start=1):
        d = row._asdict()
        for j, c in enumerate(lcols):
            v = d[c]
            if v is None or (isinstance(v, float) and np.isnan(v)):
                el.write_blank(i, j, None)
            elif c in ("gvkey", "vrid", "link_id"):
                el.write_string(i, j, str(v), fm["id"])
            elif isinstance(v, (bool, np.bool_)):
                el.write_string(i, j, "yes" if v else "", fm["txt"])
            elif isinstance(v, (int, float, np.integer, np.floating)):
                el.write_number(i, j, float(v), fm[nums.get(c, "txt")])
            else:
                el.write_string(i, j, str(v), fm["wrap" if c == "rule" else "txt"])
        k = len(lcols)
        if "first_ex21" in L.columns:
            url(el, i, k, d.get("first_ex21"), "Exhibit 21")
            url(el, i, k + 1, d.get("first_index"), "filing")
            url(el, i, k + 2, d.get("last_ex21"), "Exhibit 21")
            url(el, i, k + 3, d.get("last_index"), "filing")
            k += 4
        cik = str(cikmap.get(d["gvkey"]) or "").replace(".0", "")
        url(el, i, k, EDGAR_COMPANY.format(cik=cik.zfill(10)) if cik.isdigit() else None, "10-Ks")
    el.freeze_panes(1, 3)
    el.autofilter(0, 0, len(L), len(hdr) - 1)

    # ---------------- Exhibit 21 filings
    ef = ws["Exhibit 21 filings"]
    fcols = ["link_id", "gvkey", "coname", "fyear", "fdate", "form", "accession", "name_as_filed", "location"]
    fcols = [c for c in fcols if c in F.columns]
    ef.write_row(0, 0, fcols + ["Exhibit 21", "Filing index"], fm["head"])
    for j, c in enumerate(fcols + ["Exhibit 21", "Filing index"]):
        ef.set_column(j, j, {"coname": 28, "name_as_filed": 34}.get(c, 13))
    Fx = F.head(32000)        # Excel allows about 65,000 links per sheet; two links per row
    for i, row in enumerate(Fx.itertuples(index=False), start=1):
        d = row._asdict()
        for j, c in enumerate(fcols):
            v = d.get(c)
            if v is None or (isinstance(v, float) and np.isnan(v)):
                ef.write_blank(i, j, None)
            elif c == "fyear":
                ef.write_number(i, j, float(v), fm["txt"])
            else:
                ef.write_string(i, j, str(v), fm["id"] if c in ("gvkey", "link_id", "accession") else fm["txt"])
        url(ef, i, len(fcols), d.get("ex21url"), "Exhibit 21")
        url(ef, i, len(fcols) + 1, d.get("filing_index"), "filing index")
    ef.freeze_panes(1, 2)
    ef.autofilter(0, 0, max(len(Fx), 1), len(fcols) + 1)
    if len(F) > len(Fx):
        ef.write(len(Fx) + 2, 0, f"{len(F) - len(Fx):,} more filings are in cnm_trace_filings_{C['TAG']}.csv",
                 fm["sub"])
        F.to_csv(Path(C["OUT"]) / f"cnm_trace_filings_{C['TAG']}.csv", index=False)

    # ---------------- Firm-year panel (written before Weights so the row numbers are known)
    pp = ws["Firm-year panel"]
    pcols = ["gvkey", "fyear", "key", "emp", "sale", "at", "vr_workers", "n_employers", "n_subsidiary_employers",
             "sub_workers", "coverage", "sub_share"]
    pp.write_row(0, 0, pcols, fm["head"])
    for j, c in enumerate(pcols):
        pp.set_column(j, j, 13)
    nW = len(W)
    Wr = f"'Weights by year'!$H$2:$H${nW + 1}"     # key column of the weights
    for i, row in enumerate(P.itertuples(index=False), start=1):
        d = row._asdict()
        e = i + 1
        pp.write_string(i, 0, d["gvkey"], fm["id"])
        pp.write_number(i, 1, int(d["fyear"]), fm["txt"])
        pp.write_string(i, 2, d["key"], fm["id"])
        for j, c in ((3, "emp"), (4, "sale"), (5, "at")):
            v = d.get(c)
            if v is None or pd.isna(v):
                pp.write_blank(i, j, None)
            else:
                pp.write_number(i, j, float(v), fm["num"])
        pp.write_formula(i, 6, f"=SUMIFS('Weights by year'!$G$2:$G${nW + 1},{Wr},$C{e})", fm["int"],
                         float(d["vr_workers"]))
        pp.write_formula(i, 7, f"=COUNTIFS({Wr},$C{e})", fm["int"], int(d["n_employers"]))
        pp.write_formula(i, 8, f"=COUNTIFS({Wr},$C{e},'Weights by year'!$F$2:$F${nW + 1},\"subsidiary\")", fm["int"],
                         int(d["n_subsidiary_employers"]))
        pp.write_formula(i, 9, f"=SUMIFS('Weights by year'!$G$2:$G${nW + 1},{Wr},$C{e},"
                               f"'Weights by year'!$F$2:$F${nW + 1},\"subsidiary\")", fm["int"], float(d["sub_workers"]))
        pp.write_formula(i, 10, f"=IF(AND(ISNUMBER($D{e}),$D{e}>0),$G{e}/($D{e}*1000),\"\")", fm["dec"],
                         "" if pd.isna(d["coverage"]) else float(d["coverage"]))
        pp.write_formula(i, 11, f"=IF($G{e}>0,$J{e}/$G{e},\"\")", fm["pct"],
                         "" if pd.isna(d["sub_share"]) else float(d["sub_share"]))
    pp.freeze_panes(1, 2)
    pp.autofilter(0, 0, max(len(P), 1), len(pcols) - 1)
    prow_key = {k: i + 1 for i, k in enumerate(P.key, start=1)}

    # ---------------- Weights by year
    wy = ws["Weights by year"]
    wcols = ["weight_id", "gvkey", "fyear", "link_id", "vrid", "relation", "employee_count", "key",
             "firm_year_total", "weight"]
    wy.write_row(0, 0, wcols, fm["head"])
    for j, c in enumerate(wcols):
        wy.set_column(j, j, 13)
    for i, row in enumerate(W.itertuples(index=False), start=1):
        d = row._asdict()
        e = i + 1
        wy.write_string(i, 0, f"W{i:06d}", fm["id"])
        wy.write_string(i, 1, d["gvkey"], fm["id"])
        wy.write_number(i, 2, int(d["fyear"]), fm["txt"])
        wy.write_string(i, 3, d["link_id"], fm["id"])
        wy.write_string(i, 4, d["vrid"], fm["id"])
        wy.write_string(i, 5, d["relation"], fm["txt"])
        wy.write_number(i, 6, float(d["employee_count"]), fm["int"])
        wy.write_string(i, 7, d["key"], fm["id"])
        pr = prow_key.get(d["key"])
        if pr:
            wy.write_formula(i, 8, f"='Firm-year panel'!$G${pr}", fm["int"], float(d["firm_year_total"]))
            wy.write_formula(i, 9, f"=IF($I{e}>0,$G{e}/$I{e},\"\")", fm["pct"], float(d["weight"]))
    wy.freeze_panes(1, 2)
    wy.autofilter(0, 0, max(len(W), 1), len(wcols) - 1)

    # ---------------- Review lists
    rv = ws["Review lists"]
    rv.set_column(0, 12, 18)
    rv.write(0, 0, "Firms with no VRscores employer yet, and why", fm["h2"])
    nm = S[S.match_status.isin(["not matched", "not matched yet: pending review"])]
    top3 = cand[cand["rank"].le(3)].sort_values(["gvkey", "rank"])
    rows = []
    for g in nm.gvkey:
        r0 = cand[cand.gvkey.eq(g)].iloc[0].to_dict()
        rr = {"gvkey": g, "firm": S.set_index("gvkey").compustat_name.get(g), "status": S.set_index("gvkey").match_status
              .get(g), "reason": _reason(r0) if (cand.gvkey.eq(g) & cand.exact_flag).any()
              else "no exact name; top model score below 0.85 or a close second"}
        for k, x in enumerate(top3[top3.gvkey.eq(g)].itertuples(), start=1):
            rr[f"candidate_{k}"] = x.company_name
            rr[f"score_{k}"] = x.cosine_score
            rr[f"vrid_{k}"] = x.vrid
        rows.append(rr)
    nmdf = pd.DataFrame(rows)
    if len(nmdf):
        table(rv, nmdf, start=1, idcols=("gvkey", "vrid_1", "vrid_2", "vrid_3"),
              numfmt={"score_1": "dec", "score_2": "dec", "score_3": "dec"})
    r = len(nmdf) + 4
    rv.write(r, 0, "Links waiting for a person (also in Employer links, status = pending review), largest first",
             fm["h2"])
    pend = L[L.status.eq("pending review")].sort_values("vr_emp_max", ascending=False)[
        ["link_id", "gvkey", "gvkey_name", "matched_firm_name", "employer_name", "vrid", "relation", "rule",
         "vr_emp_max"]]
    if len(pend):
        table(rv, pend, start=r + 1, idcols=("gvkey", "vrid", "link_id"), numfmt={"vr_emp_max": "int"})
    rv.freeze_panes(0, 0)

    # ---------------- Rules and assumptions
    ra = ws["Rules and assumptions"]
    ra.write_row(0, 0, ["Rule or assumption", "Setting", "Why", "Code line", "Link to the code"], fm["head"])
    for j, wdt in enumerate([34, 40, 70, 24, 12]):
        ra.set_column(j, j, wdt)
    for i, (rule, setting, why, pat) in enumerate(RULES, start=1):
        ra.write(i, 0, rule, fm["wrap"])
        ra.write(i, 1, setting, fm["wrap"])
        ra.write(i, 2, why, fm["wrap"])
        line, link = code.get(pat, (None, None)) if pat else (None, None)
        where = TRACE_FILE if (pat or "").startswith("trace:") else MATCH_FILE
        if line:
            ra.write(i, 3, f"{Path(where).name}:{line}", fm["txt"])
            ra.write_url(i, 4, link, fm["link"], "GitHub")
        else:
            ra.write(i, 3, Path(where).name, fm["txt"])
    ra.write(len(RULES) + 2, 0, ("Code links point to commit " + MATCH_COMMIT[:7] + " (cnm_match_run 1.3)."
                                 if pinned else "The loaded cnm_match_run is not version 1.3: code links point to "
                                                "the branch, whose line numbers may differ."), fm["sub"])

    # ---------------- Sources
    so = ws["Sources"]
    so.write_row(0, 0, ["Source", "What it is", "Link", "File used", "Bytes", "SHA-256"], fm["head"])
    for j, wdt in enumerate([14, 80, 12, 60, 14, 66]):
        so.set_column(j, j, wdt)
    files = man.get("inputs", {})
    fmap = {"VRscores": "VR", "Compustat": "COMP", "DIPI": "DIPI", "DISCERN": "PANEL"}
    for i, (k, (what, link)) in enumerate(SOURCES.items(), start=1):
        so.write(i, 0, k, fm["bold"])
        so.write(i, 1, what, fm["wrap"])
        so.write_url(i, 2, link, fm["link"], "open")
        fi = files.get(fmap.get(k, ""), {})
        if fi:
            so.write(i, 3, fi.get("path", ""), fm["txt"])
            if fi.get("bytes"):
                so.write_number(i, 4, fi["bytes"], fm["int"])
            so.write(i, 5, fi.get("sha256") or "", fm["id"])
    r = len(SOURCES) + 2
    so.write(r, 0, "Model", fm["bold"])
    mi = man.get("model", {})
    so.write(r, 1, f"{mi.get('model')} revision {mi.get('model_revision')} on {mi.get('device')}", fm["txt"])
    so.write(r + 1, 0, "Settings", fm["bold"])
    so.write(r + 1, 1, json.dumps(man.get("settings", {}), default=str), fm["wrap"])
    so.write(r + 2, 0, "Subsidiary files", fm["bold"])
    so.write(r + 2, 1, ", ".join(Path(f).name for f in sorted(glob.glob(str(C["SUBS"])))) or "none", fm["wrap"])

    # ---------------- Data dictionary
    dd = ws["Data dictionary"]
    dd.write_row(0, 0, ["Sheet", "Column", "Meaning"], fm["head"])
    dd.set_column(0, 0, 18)
    dd.set_column(1, 1, 30)
    dd.set_column(2, 2, 100)
    i = 1
    for sheet, cols_ in DICT.items():
        for c, m in cols_.items():
            dd.write(i, 0, sheet, fm["txt"])
            dd.write(i, 1, c, fm["txt"])
            dd.write(i, 2, m, fm["wrap"])
            i += 1
    wb.close()
