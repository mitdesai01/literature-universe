# -*- coding: utf-8 -*-
"""Code-path test for name_embed on small made-up files (fixtures only, never results).

Usage: python test_name_embed.py <folder with name_embed.py and polisy_triangulate.py>
Uses a character-trigram stand-in for the embedding model, so it runs without downloading anything."""
import os
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

code = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(code))
tmp = Path(tempfile.mkdtemp(prefix="embed_test_"))
BASE = tmp / "POLISY"
os.environ["POLISY_BASE"] = str(BASE)
os.environ["POLISY_ROOT"] = str(tmp / "no_session_copy")
os.environ["POLISY_LAB_ROOT"] = str(BASE / "lab")
for d in ("polisy_da/data/canonical", "polisy_da/data/keys", "data", "linkage"):
    (BASE / d).mkdir(parents=True, exist_ok=True)

import name_embed as ne  # noqa: E402
import polisy_triangulate as tri  # noqa: E402

# VRscores employers: vrid, name, workers in 2012; Compustat: gvkey, name, employees (thousands)
EMP = [("v_apple", "Apple Inc.", 30000), ("v_acme", "Acme Widgets Inc", 500), ("v_beta", "Beta Systems Corp", 800),
       ("v_gama", "Gama Holdings Inc", 400), ("v_bakery", "Sunrise Bakery LLC", 300), ("v_zeta", "Zeta Biotech", 700),
       ("v_small", "Apple", 8)]
FIRMS = [("001690", "APPLE INC", 110), ("011111", "ACME WIDGETS INC", 2.0), ("022222", "BETA SYSTEMS CORP", 3.0),
         ("033333", "GAMMA HOLDINGS INC", 4.0), ("055555", "ZETA BIOTECH INC", 2.5), ("044444", "EPSILON ENERGY", 1.0)]
vr = pd.DataFrame([{"vrid": v, "year": y, "company_name": n, "employee_count": round(w * 1.03 ** i)}
                   for v, n, w in EMP for i, y in enumerate(range(2012, 2025))])
vr.to_parquet(BASE / "polisy_da/data/canonical/vr_employer.parquet", index=False)
pd.DataFrame([{"gvkey": g, "fyear": y, "conm": n, "state": "NY", "emp": e * 1.03 ** (y - 2012), "sale": 1, "at": 1,
               "sich": 1000} for g, n, e in FIRMS for y in range(2010, 2023)]).to_csv(BASE / "data/compustat.csv", index=False)
pd.DataFrame([{"gvkey": g, "vrid": v, "tier": "high", "method": "exact", "score": 100.0, "accept": np.nan}
              for v, g in [("v_apple", "001690"), ("v_acme", "011111"), ("v_beta", "022222"), ("v_zeta", "055555")]]
             ).to_csv(BASE / "polisy_da/data/keys/cw_vrid_gvkey.csv", index=False)


def trigram_encoder(names):
    """Stand-in model: hashed character trigrams of the lower-cased name, legal endings dropped."""
    out = np.zeros((len(names), 512), dtype=np.float32)
    for i, n in enumerate(names):
        s = " " + " ".join(w for w in n.lower().replace(".", "").split() if w not in {"inc", "corp", "llc"}) + " "
        for j in range(len(s) - 2):
            out[i, hash(s[j:j + 3]) % 512] += 1
    return out


checks = []


def check(label, ok):
    checks.append(ok)
    print(("PASS " if ok else "FAIL ") + label)


tri.build_links()
res = ne.match_names(encoder=(trigram_encoder, {"backend": "test", "model": "trigram stand-in"}))
cand = res["candidates"]
ok = cand[cand.embed_ok].set_index("vrid")
check("Apple matches APPLE INC and is recognised as a name-check pair",
      ok.loc["v_apple", "gvkey"] == "001690" and ok.loc["v_apple", "category"] == "same as the name check (E1)")
check("a misspelt name the name check missed is found as new, with size agreeing",
      ok.loc["v_gama", "gvkey"] == "033333" and ok.loc["v_gama", "category"] == "new, and DISCERN or size agrees")
check("an unrelated employer gets no usable match", "v_bakery" not in ok.index)
check("employers below the worker floor are not scored", "v_small" not in set(cand.vrid))
check("every usable pair is the employer's best match", (cand.loc[cand.embed_ok, "rank"] == 1).all())
check("no political column is in the outputs", not any(c in cand.columns for c in ("dem", "rep", "party")))
out = BASE / "linkage/name_embed/test"
for f in ("candidates.csv", "summary.csv", "threshold_sweep.csv", "run.json", "audit_new_matches.xlsx"):
    check(f"{f} written", (out / f).exists())
sw = res["sweep"]
check("threshold sweep never rises with the threshold", (sw["pairs passing"].diff().dropna() <= 0).all())

# the hand check: mark the drawn rows correct and read the result back
from openpyxl import load_workbook  # noqa: E402
wb = load_workbook(out / "audit_new_matches.xlsx")
ws = wb["Check"]
col = [c.value for c in ws[1]].index("correct") + 1
for r in range(2, ws.max_row + 1):
    ws.cell(r, col, 1)
wb.save(out / "audit_new_matches.xlsx")
ar = ne.audit_result(settings={"backend": "test"})
row = ar[ar.category == "all new matches"].iloc[0]
check("audit result counts the checked rows", row["checked"] == len(res["audit"]) and row["share correct"] == 1.0)

shutil.rmtree(tmp, ignore_errors=True)
print(f"\n{sum(checks)}/{len(checks)} checks passed")
sys.exit(0 if all(checks) else 1)
