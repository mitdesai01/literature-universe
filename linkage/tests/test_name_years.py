# -*- coding: utf-8 -*-
"""Code-path test for the multi-year name match of polisy_triangulate 1.3 (fixtures only, never results).

Usage: python test_name_years.py <folder with polisy_triangulate.py>
Checks that a firm listed only after 2015, and an employer that was small in 2015, are name-matched with every year
2012-2022, are missed with module 04's one-year (2015) file, and that the old behaviour is still available."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(sys.argv[1]).resolve()))
tmp = Path(tempfile.mkdtemp(prefix="years_test_"))
BASE = tmp / "POLISY"
os.environ["POLISY_BASE"] = str(BASE)
os.environ["POLISY_ROOT"] = str(tmp / "no_session_copy")
os.environ["POLISY_LAB_ROOT"] = str(BASE / "lab")
for d in ("polisy_da/data/canonical", "polisy_da/data/keys", "data", "linkage"):
    (BASE / d).mkdir(parents=True, exist_ok=True)
import polisy_triangulate as tri  # noqa: E402

# vrid, name, workers per year (function of year)
EMP = [("v_acme", "Acme Widgets Inc", lambda y: 500),
       ("v_kappa", "Kappa Robotics Inc", lambda y: 600),                 # firm listed in 2018
       ("v_lambda", "Lambda Analytics Corp", lambda y: 10 if y <= 2016 else 400),   # small in 2015, large later
       ("v_mu", "Mu Retail Inc", lambda y: 300)]                         # firm delisted in 2013
# gvkey, name, employees (thousands), years in Compustat
FIRMS = [("011111", "ACME WIDGETS INC", 2.0, range(2010, 2023)),
         ("022222", "KAPPA ROBOTICS INC", 2.5, range(2018, 2023)),
         ("033333", "LAMBDA ANALYTICS CORP", 1.6, range(2010, 2023)),
         ("044444", "MU RETAIL INC", 1.2, range(2005, 2014))]
pd.DataFrame([{"vrid": v, "year": y, "company_name": n, "employee_count": f(y)} for v, n, f in EMP
              for y in range(2012, 2025)]).to_parquet(BASE / "polisy_da/data/canonical/vr_employer.parquet", index=False)
pd.DataFrame([{"gvkey": g, "fyear": y, "conm": n, "state": "NY", "emp": e, "sale": 1, "at": 1, "sich": 1000}
              for g, n, e, ys in FIRMS for y in ys]).to_csv(BASE / "data/compustat.csv", index=False)
# module 04's file as it would look: 2015 only, so only Acme (Lambda had 10 workers in 2015, Kappa and Mu no 2015 row)
pd.DataFrame([{"gvkey": "011111", "vrid": "v_acme", "tier": "high", "method": "exact", "score": 100.0,
               "accept": np.nan}]).to_csv(BASE / "polisy_da/data/keys/cw_vrid_gvkey.csv", index=False)

checks = []


def check(label, ok):
    checks.append(bool(ok))
    print(("PASS " if ok else "FAIL ") + label)


def firm_of(links, vrid):
    x = links[(links.vrid == vrid) & links.e1]
    return set(x.gvkey)


links = tri.build_links()
check("Acme name-matched with every year", firm_of(links, "v_acme") == {"011111"})
check("Kappa (listed in 2018) name-matched with every year", firm_of(links, "v_kappa") == {"022222"})
check("Lambda (10 workers in 2015, 400 later) name-matched with every year", firm_of(links, "v_lambda") == {"033333"})
check("Mu (delisted 2013) name-matched with every year", firm_of(links, "v_mu") == {"044444"})
check("module 04's pair is marked", links.loc[links.vrid == "v_acme", "m04"].all()
      and not links.loc[links.vrid == "v_kappa", "m04"].any())
check("baseline still follows module 04's file only", set(links.loc[links.set_baseline, "vrid"]) == {"v_acme"})
check("the name years are recorded in the protocol",
      "name_years" in (BASE / "linkage/protocol.json").read_text())

old = tri.build_links(settings={"name_source": "module04"})
check("module 04 mode: only Acme is name-matched", set(old.loc[old.e1, "vrid"]) == {"v_acme"})
check("module 04 mode: Kappa is not name-matched", firm_of(old, "v_kappa") == set())

narrow = tri.build_links(settings={"name_years": (2015, 2015)})
check("window 2015-2015 behaves like one year: Kappa and Lambda missed",
      firm_of(narrow, "v_kappa") == set() and firm_of(narrow, "v_lambda") == set())

# step 1 on its own: the name match without patents, DISCERN or the two-source rule
nm = tri.name_match()
st = nm.set_index("vrid").status
check("name_match: all four employers are clear matches", (st == "clear").all() and len(st) == 4)
check("name_match: Kappa is marked new (not in module 04)", not nm.loc[nm.vrid == "v_kappa", "in_module04"].any())
check("name_match: workbook written", (BASE / "linkage/name_match/vr_compustat_name_match.xlsx").exists())
book = pd.ExcelFile(BASE / "linkage/name_match/vr_compustat_name_match.xlsx")
check("name_match: workbook has its three sheets", book.sheet_names == ["How to read", "Summary", "Matches"])
gv = pd.read_excel(BASE / "linkage/name_match/vr_compustat_name_match.xlsx", sheet_name="Matches", dtype=str).gvkey
check("name_match: gvkey keeps its leading zeros", gv.str.len().eq(6).all())

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(checks)}/{len(checks)} checks passed")
sys.exit(0 if all(checks) else 1)
