# -*- coding: utf-8 -*-
"""Code-path test for cnm_match_run on small made-up files (fixtures only, never results).

Usage: python test_cnm_match_run.py <folder with cnm_match_run.py and polisy_triangulate.py>
Uses a character-trigram stand-in for the model, so nothing is downloaded."""
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
import cnm_match_run as cmr  # noqa: E402

tmp = Path(tempfile.mkdtemp(prefix="cnm_run_test_"))
FIRMS = [("001690", "APPLE INC", 110), ("012141", "MICROSOFT CORP", 118), ("024800", "STRATEGY INC", 2.0),
         ("009999", "BANKAMERICA CORP-OLD", 50), ("055555", "ZETA BIOTECH INC", 2.5),
         ("066666", "AMERICAN", 3.0), ("077777", "AIR EXPRESS INTERNATIONAL CP", 5.0),
         ("088888", "INSTALLED BLDG PRODUCTS INC", 9.0), ("099999", "OLDCO INDUSTRIES", 4.0)]
comp = pd.DataFrame([{"gvkey": g, "fyear": y, "conm": n, "emp": e, "indfmt": "INDL", "state": "CA", "naics": "5112",
                      "tic": n[:4], "weburl": f"www.{n.split()[0].lower()}.com", "sale": 100.0, "at": 200.0,
                      "cik": {"001690": "0000320193", "012141": "0000789019"}.get(g)}
                     for g, n, e in FIRMS for y in range(2010, 2023)])
comp.loc[(comp.gvkey == "009999") & (comp.fyear > 2014), "indfmt"] = "FS"      # leaves the INDL file after 2014
comp.to_csv(tmp / "comp.csv", index=False)
dipi = pd.DataFrame([{"gvkey": g, "companyName": ("MICROSTRATEGY INC" if g == "024800" else n), "year": y}
                     for g, n, _ in FIRMS for y in range(2012, 2022)])
dipi.to_csv(tmp / "dipi.csv", index=False)
EMP = [("v_apple", "Apple Inc.", 30000), ("v_msft", "Microsoft Corp.", 40000), ("v_mstr", "MicroStrategy", 900),
       ("v_boa", "BankAmerica Corporation", 800), ("v_zeta", "Zeta Biotech", 300), ("v_amer", "American", 400),
       ("v_air", "Air Express International", 200), ("v_bakery", "Sunrise Bakery LLC", 50),
       ("v_apple_small", "Apple", 20), ("v_zeta2", "Zeta Biotech Inc", 300),   # second employers with the same name
       ("v_beats", "Beats Electronics", 700), ("v_linkedin", "LinkedIn Corporation", 9000),
       ("v_delaware", "Delaware", 60), ("v_ibp", "Installed Building Products, Inc.", 1500),
       ("v_logistics", "LOGISTICS", 80), ("v_henry", "The Henry", 40), ("v_teavana", "Teavana Corporation", 600),
       ("v_oldco", "Oldco Industries", 300)]
pd.DataFrame([{"vrid": v, "year": y, "company_name": n, "employee_count": w, "dem_workers_raw": 1}
              for v, n, w in EMP for y in range(2012, 2025)]).to_parquet(tmp / "vr.parquet", index=False)
# WRDS Company Subsidiary Data, as downloaded (zip with one csv)
import zipfile  # noqa: E402
cols = ["cik", "gvkey", "accession", "coname", "fdate", "rdate", "secpdate", "subsidiary_name", "clean_company",
        "location", "country_code", "subdiv_code", "form", "extype", "ex21url", "formurl"]
sub_rows = [
    ["0000320193", "001690", "a1", "APPLE INC", "2016-10-26", "2016-09-24", "", "Beats Electronics, LLC",
     "Beats Electronics LLC", "California", "US", "CA", "10-K", "EX-21.1",
     "https://www.sec.gov/Archives/edgar/data/320193/000032019316000070/a10-kexhibit2112016.htm", ""],
    ["0000320193", "001690", "a1", "APPLE INC", "2016-10-26", "2016-09-24", "", "Apple Operations Europe",
     "Apple Operations Europe", "Ireland", "IE", "None", "10-K", "EX-21.1", "", ""],              # not US: dropped
    ["0000789019", "000000", "m1", "MICROSOFT CORP", "2017-08-02", "2017-06-30", "", "LinkedIn Corporation",
     "LinkedIn Corporation", "Delaware", "US", "DE", "10-K", "EX-21", "", ""],                    # gvkey via CIK
    ["0000789019", "012141", "m2", "MICROSOFT CORP", "2017-08-02", "2017-06-30", "", "Delaware",
     "Delaware", "Delaware", "US", "DE", "10-K", "EX-21", "", ""],                                 # a place name
    ["0000789019", "012141", "m3", "MICROSOFT CORP", "2016-05-01", "", "", "Zeta Biotech",
     "Zeta Biotech", "Delaware", "US", "DE", "S-4", "EX-21", "", ""],                              # S-4: dropped
    ["0000789019", "012141", "m4", "MICROSOFT CORP", "2017-08-02", "2017-06-30", "", "Apple Inc",
     "Apple Inc", "California", "US", "CA", "10-K", "EX-21", "", ""],                             # another firm's
    ["0000320193", "001690", "a2", "APPLE INC", "2018-10-26", "2018-09-24", "", "Logistics Holdings Inc",
     "Logistics Holdings Inc", "California", "US", "CA", "10-K", "EX-21", "", ""],                # not 'LOGISTICS'
    ["0000320193", "001690", "a2", "APPLE INC", "2018-10-26", "2018-09-24", "", "Henry Co LLC",
     "Henry Co LLC", "California", "US", "CA", "10-K", "EX-21", "", ""],                          # common one word
    ["0000789019", "012141", "m5", "MICROSOFT CORP", "2018-08-02", "2018-06-30", "", "Teavana Corp",
     "Teavana Corp", "Washington", "US", "WA", "10-K", "EX-21",
     "https://www.sec.gov/Archives/edgar/data/789019/000156459018019062/msft-ex21_8.htm", ""],                          # rare one word
]
csvp = tmp / "subs.csv"
pd.DataFrame(sub_rows, columns=cols).to_csv(csvp, index=False)
with zipfile.ZipFile(tmp / "Subs_a_2012-12-31.zip", "w") as z:
    z.write(csvp, "abc123.csv")
csvp.unlink()
# the Paper-1 sample: political columns present, but never read; OLDCO only before 2012 (left out)
panel = [{"permno_adj": i, "gvkey": int(g), "fyear": y, "name_permno_adj": ("APPLE COMPUTER INC" if g == "001690" else n),
          "ceo_lib": 0.4, "emp_lib": 0.6,
          "incongruence": 0.2} for i, (g, n, _) in enumerate(FIRMS) for y in (range(2005, 2011) if g == "099999"
                                                                              else range(2005, 2022))]
pd.DataFrame(panel).to_csv(tmp / "panel.csv", index=False)
pd.DataFrame([{"gvkey": "1690", "vrid": "v_apple", "tier": "high"},
              {"gvkey": "55555", "vrid": "v_zeta", "tier": "medium"}]).to_csv(tmp / "m04.csv", index=False)


def trigram(names):
    out = np.zeros((len(names), 512), dtype=np.float32)
    for i, n in enumerate(names):
        s = " " + " ".join(w for w in n.lower().replace(".", "").split() if w not in {"inc", "corp", "corporation"}) + " "
        for j in range(len(s) - 2):
            out[i, hash(s[j:j + 3]) % 512] += 1
    return out


checks = []


def check(label, ok):
    checks.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + label)


check("tags are removed with or without a space", cmr.strip_tags("BANKAMERICA CORP-OLD") == "BANKAMERICA CORP"
      and cmr.strip_tags("ALPHARMA INC  -CL A") == "ALPHARMA INC" and cmr.strip_tags("MARZETTI CO (THE)") == "MARZETTI CO")
check("hyphenated names are kept", cmr.strip_tags("COCA-COLA CO") == "COCA-COLA CO")
check("d/b/a names are split", cmr.split_dba("Acme Holdings d/b/a Widget World") == ["Acme Holdings", "Widget World"])

check("Compustat abbreviations are written out", cmr.expand_abbrev("INSTALLED BLDG PRODUCTS INC")
      == "INSTALLED building PRODUCTS INC")
check("the subsidiary key keeps 'holdings'", cmr.strict_key("Logistics Holdings Inc") == "logistics holdings"
      and cmr.strict_key("LOGISTICS") == "logistics")
res = cmr.run({"COMP": tmp / "comp.csv", "DIPI": tmp / "dipi.csv", "VR": tmp / "vr.parquet", "PANEL": tmp / "panel.csv",
               "M04": tmp / "m04.csv", "OUT": tmp / "out", "K": 3, "RECALL_FIRMS": 3, "TAG": "v2",
               "SUBS": tmp / "Subs_*.zip",
               "SAMPLE": {"exact": 2, ">=0.95": 2, "0.90-0.95": 2, "0.85-0.90": 2, "0.80-0.85": 2, "0.75-0.80": 2,
                          "<0.75": 2}},
              encoder=(trigram, {"model": "trigram stand-in"}))
cand, firms = res["candidates"], res["firms"]
acc = cand[cand.auto_accept]
check("Apple accepted: one of its two same-name employers holds 90%+ of the workers",
      acc[(acc.gvkey == "001690")].vrid.tolist() == ["v_apple"])
check("Zeta not accepted: its name fits two employers of equal size", not acc.gvkey.eq("055555").any())
check("MicroStrategy found through the old DIPI name",
      cand[(cand.gvkey == "024800") & cand.exact_flag].vrid.tolist() == ["v_mstr"])
check("BankAmerica -OLD matched after the label is removed",
      cand[(cand.gvkey == "009999") & cand["rank"].eq(1)].vrid.tolist() == ["v_boa"])
check("a generic name is never accepted automatically", not acc.gvkey.eq("066666").any())
check("a cut-off name is flagged", bool(cand.loc[cand.gvkey == "077777", "trunc_flag"].all()))
check("every firm has exactly one group", firms.group.notna().all() and len(firms) == len(FIRMS) - 1)
check("module 04 pairs are marked", bool(cand.loc[(cand.gvkey == "001690") & (cand.vrid == "v_apple"), "m04_flag"].all()))
out = tmp / "out"
for f in ("cnm_run_report_v2.xlsx", "cnm_review_sample_v2.xlsx", "cnm_review_key_v2.csv", "cnm_candidates_v2.parquet",
          "cnm_run_manifest_v2.json", "cnm_query_names_v2.parquet", "cnm_ref_names_v2.parquet"):
    check(f"{f} written", (out / f).exists())
book = pd.ExcelFile(out / "cnm_run_report_v2.xlsx")
check("report has its sheets", {"Funnel", "Bands", "Top candidate per firm", "Module 04 comparison"} <= set(book.sheet_names))
pairs = pd.read_excel(out / "cnm_review_sample_v2.xlsx", sheet_name="Pairs")
check("review sheet is blind (no score, rank or group)", not {"cosine_score", "rank", "stratum"} & set(pairs.columns))
check("no political column anywhere in the candidates", not any("dem" in c or "rep_" in c for c in cand.columns))
try:
    cmr.sanity_check(lambda names: np.ones((len(names), 8), dtype=np.float32))   # a model that cannot tell names apart
    check("a collapsed model stops the run", False)
except RuntimeError:
    check("a collapsed model stops the run", True)
check("report written under the new tag", (out / "cnm_run_report_v2.xlsx").exists())
subs = res["subsidiaries"]
acc_s = subs[subs.auto_accept_sub]
check("Beats enters Apple as a subsidiary (exact subsidiary name)",
      set(acc_s[acc_s.gvkey == "001690"].vrid) == {"v_beats"})
check("LinkedIn reaches Microsoft through the CIK link (no gvkey in the file); a common word, so to review",
      bool(subs.loc[(subs.gvkey == "012141") & (subs.vrid == "v_linkedin"), "review_sub"].all()))
check("a place name ('Delaware') is never accepted", not acc_s.vrid.eq("v_delaware").any())
check("S-4 and non-US rows are ignored", not subs.subsidiary_name.isin(["Zeta Biotech", "Apple Operations Europe"]).any())
check("a subsidiary named like another firm ('Apple Inc' under Microsoft) is blocked",
      not acc_s[acc_s.gvkey == "012141"].vrid.isin(["v_apple", "v_apple_small"]).any())
check("an employer that belongs to another firm is blocked",
      bool(subs.loc[(subs.gvkey == "012141") & (subs.vrid == "v_apple"), "other_firm_conflict"].all())
      and not acc_s[(acc_s.gvkey == "012141")].vrid.eq("v_apple").any())
check("firms only before 2012 are left out (Paper-1 sample, 2012-2021)", not firms.index.isin(["099999"]).any())
check("political columns of the sample are never read", not any(c in cand.columns for c in ("ceo_lib", "emp_lib")))
check("DISCERN names from the sample are used", bool((pd.read_parquet(out / "cnm_query_names_v2.parquet")
                                                     .name_source == "discern_name_permno_adj").any()))
check("an abbreviated Compustat name matches exactly ('BLDG' -> 'Building')",
      cand[(cand.gvkey == "088888") & cand.exact_flag].vrid.tolist() == ["v_ibp"])
check("'Logistics Holdings' is not matched to 'LOGISTICS'", not subs.vrid.eq("v_logistics").any())
check("a common one-word subsidiary ('Henry') goes to review, not accepted",
      bool(subs.loc[subs.vrid == "v_henry", "review_sub"].all()) and not acc_s.vrid.eq("v_henry").any())
check("a rare one-word subsidiary ('Teavana') is accepted", acc_s.vrid.eq("v_teavana").any())
check("model-only subsidiary matches are never accepted or reviewed",
      not (subs.model_only & (subs.auto_accept_sub | subs.review_sub)).any())
check("subsidiary check sheet written", (out / "cnm_review_subsidiaries_v2.xlsx").exists())
check("report has the subsidiary sheets", {"Subsidiary matches", "Firms with most subsidiaries"}
      <= set(pd.ExcelFile(out / "cnm_run_report_v2.xlsx").sheet_names))
# ---------------- the traceability workbook (cnm_trace_report)
import cnm_trace_report as ctr  # noqa: E402
from openpyxl import load_workbook  # noqa: E402
cfg = {"COMP": tmp / "comp.csv", "DIPI": tmp / "dipi.csv", "VR": tmp / "vr.parquet", "PANEL": tmp / "panel.csv",
       "OUT": tmp / "out", "TAG": "v2", "SUBS": tmp / "Subs_*.zip"}
tp = ctr.build(cfg)
check("trace workbook written", tp.exists())
wbk = load_workbook(tp)
check("trace workbook has all its sheets", wbk.sheetnames == ["Title", "Walkthrough", "Firm summary", "Employer links",
                                                              "Exhibit 21 filings", "Weights by year", "Firm-year panel",
                                                              "Review lists", "Rules and assumptions", "Sources",
                                                              "Data dictionary"])
check("title page names the research team", "Prepared for the Research Team" in
      [c.value for c in wbk["Title"]["B"] if c.value])
fsum = pd.read_excel(tp, sheet_name="Firm summary", dtype={"gvkey": str})
check("one row per Paper-1 firm in Firm summary", len(fsum) == len(firms) and fsum.gvkey.str.len().eq(6).all())
check("Apple is matched by its own name", fsum.set_index("gvkey").match_status["001690"] == "matched by own name (exact)")
links = pd.read_excel(tp, sheet_name="Employer links", dtype={"gvkey": str, "vrid": str, "fiscal_years_listed": str})
check("Beats is an accepted subsidiary link of Apple with its Exhibit 21 year",
      ((links.gvkey == "001690") & (links.vrid == "v_beats") & links.relation.eq("subsidiary")
       & links.status.eq("accepted (provisional)") & links.fiscal_years_listed.astype(str).eq("2016")).any())
check("Henry is listed as pending review", ((links.vrid == "v_henry") & links.status.eq("pending review")).any())
ws_l = wbk["Employer links"]
urls = [c.hyperlink.target for row in ws_l.iter_rows() for c in row if c.hyperlink is not None]
check("Exhibit 21 links point to SEC EDGAR", any("sec.gov/Archives/edgar/data/320193" in u for u in urls))
ws_f = wbk["Firm summary"]
furls = [c.hyperlink.target for row in ws_f.iter_rows() for c in row if c.hyperlink is not None]
check("firm rows link to SEC EDGAR by CIK and to the website",
      any("CIK=0000320193" in u for u in furls) and any("www.apple.com" in u for u in furls))
rules = pd.read_excel(tp, sheet_name="Rules and assumptions")
rurls = [c.hyperlink.target + ("#" + c.hyperlink.location if c.hyperlink.location else "")
         for row in wbk["Rules and assumptions"].iter_rows() for c in row if c.hyperlink is not None]
check("every rule links to a line of code on GitHub", len(rurls) == len(rules.dropna(subset=["Why"]))
      and all("github.com/mitdesai01/literature-universe/blob/" in u and "#L" in u for u in rurls))
check("no political column in any sheet", not any(c in pd.read_excel(tp, sheet_name=s).columns for s in wbk.sheetnames
                                                   for c in ("ceo_lib", "emp_lib", "incongruence", "dem_workers_raw")))
pan = pd.read_excel(tp, sheet_name="Firm-year panel", dtype={"gvkey": str})
wts = pd.read_excel(tp, sheet_name="Weights by year", dtype={"gvkey": str, "vrid": str})
check("weights sum to 1 in every firm-year", wts.groupby("key").weight.sum().round(6).eq(1).all())
check("panel workers equal the sum of the weights rows", (pan.set_index("key").vr_workers.reindex(
      wts.groupby("key").employee_count.sum().index) == wts.groupby("key").employee_count.sum()).all())
check("Beats counts for Apple only around the year it was listed (2015-2017)",
      set(wts[(wts.vrid == "v_beats")].fyear) == {2015, 2016, 2017})
import glob as _g, subprocess as _sp, json as _js  # noqa: E401,E402
rc = _g.glob("/root/.claude/skills/synced/*/xlsx/scripts/recalc.py")
if rc:
    out_ = _sp.run([sys.executable, rc[0], str(tp), "120"], capture_output=True, text=True).stdout
    res_ = _js.loads(out_[out_.index("{"):])
    check(f"every formula evaluates without an error ({res_.get('total_formulas')} formulas)",
          res_.get("status") == "success")
    pan2 = pd.read_excel(tp, sheet_name="Firm-year panel", dtype={"gvkey": str})
    check("recalculated formulas give the same numbers", (pan2.vr_workers.fillna(0) == pan.vr_workers.fillna(0)).all())

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(checks)}/{len(checks)} checks passed")
sys.exit(0 if all(checks) else 1)
